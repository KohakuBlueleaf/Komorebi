"""A matrix product split over K: each thread adds its share of the blocks, then the
shares are added up a tree of the threads. See README.md.

    python product.py --threads 1 12 118
"""

import argparse
import sys

import numpy as np

import komorebi as km
from komorebi import formats


class Split(km.Program):
    """Y = X W: one row of tiles of X, WIDTH columns of tiles of W."""

    K_TILES = km.constant(64)
    WIDTH = km.constant(7)
    BLOCK = km.constant(2)  # K tiles of a block
    y: km.Home[km.Tiles[WIDTH], 1]

    @km.tile_function(fidelity="HiFi4")
    def times(x, w):
        return x @ w

    @km.thread
    def product(self, j: km.u32, n: km.u32, x: km.Tensor, w: km.Tensor):
        first = j * self.K_TILES // n
        last = (j + 1) * self.K_TILES // n
        part = km.tile.zeros(km.fp32, self.WIDTH)
        for xb, wb in zip(
            km.Stream(x.tiles[0:1, first:last], block=self.BLOCK),
            km.Stream(
                w.tiles[first:last, 0 : self.WIDTH], block=self.BLOCK * self.WIDTH
            ),
        ):
            part += self.times(xb, wb)
        step = 1
        while step < n:
            if j & step:
                km.send(self.product[j - step], part)  # to the one that adds mine
                return
            if j + step < n:
                part += km.wait(self.product[j + step])
            step *= 2
        km.emit(self.y[0], part)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 12, 32])
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    inner, wide = Split.K_TILES.default * 32, Split.WIDTH.default * 32
    x, w = (
        formats.bf16_values(formats.bf16_bits(rng.uniform(-1, 1, shape)))
        for shape in ((32, inner), (inner, wide))
    )
    want, right = x.astype(np.float64) @ w.astype(np.float64), True
    with km.Session() as session:
        x, w = (session.tensor(each, "bfloat16", "tile") for each in (x, w))
        program = Split(session)
        for threads in args.threads:
            times = [
                program.run(Split.product, threads, threads, x, w).microseconds
                for _ in range(args.repeat)
            ]
            got = np.concatenate(list(program.y.read()[0]), axis=1)
            error = np.sqrt(((got - want) ** 2).mean() / (want**2).mean())
            right &= bool(error < 1e-3)
            print(f"{threads} threads: {np.median(times):.1f} us, error {error:.1e}")
        print(program.report())
    print("right" if right else "NOT right")
    sys.exit(0 if right else 1)


if __name__ == "__main__":
    main()
