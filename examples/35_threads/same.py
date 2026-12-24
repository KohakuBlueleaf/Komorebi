"""One thread body: tile y[i, j] is the sum over k of A[i, k] w[k, j]. A product when
A is x; a convolution of 1, 2 or 3 dimensions when i counts pixels, k is (32 channels,
tap) and A's row is the pixel of x the tap reads. Only `source` and the sizes differ.
python same.py [conv512 --cores all --report]"""

import argparse
import math
import sys

import numpy as np

import komorebi as km
from komorebi import formats


def bf16(values):
    return formats.bf16_values(formats.bf16_bits(values))


class Product(km.Program):
    """y = x w."""

    K = km.constant()  # tiles: w's rows
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    def source(self, i, k):
        return i, k

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[self.source(i, k)] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total


class Convolution(Product):
    """y = x convolved with w, x and y [pixels, channels]; DIMS, a tuple a dimension:
    (output size, input size, taps, stride, padding, dilation)."""

    DIMS = ()

    def source(self, row: km.Row, k):
        channels, tap = divmod(k, math.prod(taps for _, _, taps, *_ in self.DIMS))
        pixel, pitch = 0, 1
        for out, size, taps, stride, pad, dilation in reversed(self.DIMS):
            row, place = divmod(row, out)
            tap, step = divmod(tap, taps)
            at = place * stride + step * dilation - pad
            if not 0 <= at < size:
                return km.outside
            pixel, pitch = pixel + at * pitch, pitch * size
        return pixel, channels


def dims_of(size, taps, stride, pad, dilation):
    """DIMS of a convolution from its sizes a dimension."""
    return tuple(
        ((n + 2 * p - (t - 1) * d - 1) // s + 1, n, t, s, p, d)
        for n, t, s, p, d in zip(size, taps, stride, pad, dilation, strict=True)
    )


def weight_rows(w, taps):
    """w [out, in, *taps] as the rows the thread's k counts: (32 channels, tap, channel)
    by out."""
    out, channels = w.shape[:2]
    tiles = math.ceil(channels / 32)
    rows = np.zeros((tiles, math.prod(taps), 32, out), w.dtype)
    flat = w.reshape(out, channels, -1)
    for c in range(channels):
        rows[c // 32, :, c % 32] = flat[:, c].T
    return rows.reshape(-1, out)


def convolved(x, w, dims):
    """The convolution in float64, tap by tap: x [*size, in], w [out, in, *taps]."""
    y = 0.0
    x, w = x.astype(np.float64), w.astype(np.float64)
    for tap in np.ndindex(*(d[2] for d in dims)):
        part, seen = x, 1.0
        for axis, (t, (out, size, _, stride, pad, dilation)) in enumerate(
            zip(tap, dims)
        ):
            at = np.arange(out) * stride + t * dilation - pad
            inside = ((at >= 0) & (at < size)).astype(np.float64)
            part = part.take(np.clip(at, 0, size - 1), axis)
            seen = np.multiply.outer(seen, inside)
        y = y + (part * seen[..., None]) @ w[(slice(None), slice(None), *tap)].T
    return y.reshape(-1, w.shape[0])


def convolution(
    size, channels, out, taps, stride=None, pad=None, dilation=None, seed=1
):
    """(the class, K, x, w's rows, y in float64) of a convolution of random values."""
    ones = (1,) * len(size)
    dims = dims_of(
        size, taps, stride or ones, pad or (0,) * len(size), dilation or ones
    )
    rng = np.random.default_rng(seed)
    x = bf16(rng.uniform(-1, 1, (*size, channels)))
    w = bf16(rng.uniform(-1, 1, (out, channels, *taps)) / 32)
    made = type(f"Conv{len(size)}d", (Convolution,), {"DIMS": dims})
    rows = weight_rows(w, taps)
    return made, len(rows) // 32, x.reshape(-1, channels), rows, convolved(x, w, dims)


def product(rows, inner, columns, seed=1):
    """The same of a matrix product."""
    rng = np.random.default_rng(seed)
    x = bf16(rng.uniform(-1, 1, (rows, inner)))
    w = bf16(rng.uniform(-1, 1, (inner, columns)) / 32)
    return Product, inner // 32, x, w, x.astype(np.float64) @ w.astype(np.float64)


CASES = {  # sizes; then channels in and out, taps, stride, padding, dilation
    "product": lambda: product(256, 128, 96),
    "product, 70 x 64 x 33": lambda: product(70, 64, 33),
    "conv1d": lambda: convolution((1000,), 64, 96, (3,), pad=(1,)),
    "conv1d, stride 2, dilation 5": lambda: convolution(
        (333,), 40, 33, (4,), (2,), (3,), (5,)
    ),
    "conv2d": lambda: convolution((50, 47), 96, 64, (3, 3), pad=(1, 1)),
    "conv2d, 1 x 1": lambda: convolution((8, 24), 64, 32, (1, 1)),
    "conv2d, strides 2, 3": lambda: convolution(
        (30, 17), 32, 32, (3, 2), (2, 3), (1, 0), (1, 2)
    ),
    "conv3d": lambda: convolution((5, 7, 9), 32, 64, (3, 1, 3), pad=(1, 0, 1)),
    "conv3d, stride 2": lambda: convolution(
        (8, 15, 16), 64, 64, (3, 3, 3), (1, 2, 1), (1, 1, 1)
    ),
}
LARGE = {
    "product1024": lambda: product(1024, 1024, 1024),
    "conv320": lambda: convolution((64, 64), 320, 320, (3, 3), pad=(1, 1)),
    "conv320, stride 2": lambda: convolution(
        (64, 64), 320, 320, (3, 3), (2, 2), (1, 1)
    ),
    "conv512": lambda: convolution((64, 64), 512, 512, (3, 3), pad=(1, 1)),
}
CORES = {"1": 1, "12": 12, "all": None}


def measured(session, name, cores, args):
    """Makes and runs one case; whether it is right."""
    made, k, x, w, y = {**CASES, **LARGE}[name]()
    tensors = {
        "x": session.tensor(x, "bfloat16", "tile"),
        "w": session.tensor(w, "bfloat16", "tile"),
        "y": session.empty(y.shape, "bfloat16", "tile"),
    }
    program = made(session, K=k, cores=cores, fidelity=args.fidelity, **tensors)
    if args.report:
        print(program.report())
    loaded, times = session.load(program.lowered, deadline=5.0), []
    for _ in range(args.repeat):
        event = loaded.wait(
            loaded.submit(program.handler, program.group, args=program.arguments)
        )
        if event.kind != "done":
            raise SystemExit(f"{name}: {event}")
        times.append(event.microseconds)
    loaded.stop()
    got = tensors["y"].read()[: y.shape[0], : y.shape[1]].astype(np.float64)
    error = np.sqrt(((got - y) ** 2).mean() / (y**2).mean())
    shape = program.plan.shape
    print(
        f"| {name} | {shape.cores[0]} x {shape.cores[1]} | {shape.block[0]} x "
        f"{shape.block[1]} | {shape.step} of {k} | {np.median(times):,.1f} | "
        f"{error:.1e} |",
        flush=True,
    )
    return error < 1e-2


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", help=f"of {', '.join({**CASES, **LARGE})}")
    parser.add_argument("--cores", nargs="+", choices=CORES, default=list(CORES))
    parser.add_argument("--fidelity", default="HiFi2")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    print("| Case | Cores | Tiles a core | Step | us | Error to float64 (rms) |")
    print("|---|---:|---:|---:|---:|---:|")
    right = True
    with km.Session() as session:
        for name in args.cases or CASES:
            for cores in args.cores:
                right &= measured(session, name, CORES[cores], args)
    print("right" if right else "NOT right")
    sys.exit(0 if right else 1)


if __name__ == "__main__":
    main()
