"""product.py beside the same work as a class's handler with km.reduce(form="tree"): the
same tensors, shares and ranks, each program loaded apart, in one session. README.md.

    python tree.py --ranks 2 12 118 --inner 118
"""

import argparse
import sys

import numpy as np
from product import Split

import komorebi as km
from komorebi import formats


class Reduced(km.Program):
    """Y = X W: the shares of the group's cores, reduced along a tree to the first."""

    K_TILES = km.constant(64)
    WIDTH = km.constant(7)
    BLOCK = km.constant(2)
    RANKS = km.constant()
    W_BLOCK = BLOCK * WIDTH
    part: km.L1[km.fp32, 1, WIDTH, 32, 32]

    @km.tile_function(fidelity="HiFi4")
    def times(x, w):
        return x @ w

    @km.handler
    def product(self, x: km.Tensor, w: km.Tensor, y: km.Tensor):
        first = self.rank * self.K_TILES // self.RANKS
        last = (self.rank + 1) * self.K_TILES // self.RANKS
        for xb, wb in zip(
            km.Stream(x.tiles[0:1, first:last], block=self.BLOCK),
            km.Stream(w.tiles[first:last, 0 : self.WIDTH], block=self.W_BLOCK),
        ):
            self.part += self.times(xb, wb)
        whole = km.reduce(self.part, form="tree", group=self.RANKS)
        if self.rank == self.leader:
            y.tiles[0:1, 0 : self.WIDTH].write(whole)


def reduced(session, ranks, inner, x, w, repeat):
    """(the median us of `repeat` calls, y) of the class with km.reduce."""
    wide = Reduced.WIDTH.default * 32
    y = session.empty((32, wide), "float32", "tile")
    program = Reduced(
        session=session,
        RANKS=ranks,
        K_TILES=inner,
        x=x,
        w=w,
        y=y,
        log=lambda line: None,
    )
    run, times = session.load(program), []
    for _ in range(repeat):
        event = run.wait(
            run.submit(Reduced.product, (0, ranks), args=(x, w, y), exclusive=True)
        )
        times.append(event.microseconds)
    run.stop()
    return np.median(times), y.read()


def threads(session, ranks, inner, x, w, repeat):
    """The same of product.py's threads."""
    program = Split(session, ranks=ranks, K_TILES=inner)
    times = [
        program.run(Split.product, ranks, ranks, x, w).microseconds
        for _ in range(repeat)
    ]
    return np.median(times), np.concatenate(list(program.y.read()[0]), axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 12, 32])
    parser.add_argument("--inner", type=int, default=64, help="K in tiles")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    x, w = (
        formats.bf16_values(formats.bf16_bits(rng.uniform(-1, 1, shape)))
        for shape in (
            (32, args.inner * 32),
            (args.inner * 32, Split.WIDTH.default * 32),
        )
    )
    want, right = x.astype(np.float64) @ w.astype(np.float64), True
    print("| Ranks | the threads, us | km.reduce, us | errors (rms) |")
    print("|---:|---:|---:|---:|")
    with km.Session() as session:
        x, w = (session.tensor(each, "bfloat16", "tile") for each in (x, w))
        for ranks in args.ranks:
            given = (session, ranks, args.inner, x, w, args.repeat)
            ours, theirs = threads(*given), reduced(*given)
            errors = [
                np.sqrt(((got - want) ** 2).mean() / (want**2).mean())
                for _, got in (ours, theirs)
            ]
            right &= max(errors) < 1e-3
            print(
                f"| {ranks} | {ours[0]:.1f} | {theirs[0]:.1f} | {errors[0]:.1e}, "
                f"{errors[1]:.1e} |",
                flush=True,
            )
    print("right" if right else "NOT right")
    sys.exit(0 if right else 1)


if __name__ == "__main__":
    main()
