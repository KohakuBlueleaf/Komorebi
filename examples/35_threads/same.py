"""One thread body that is a matrix product and a convolution of 1, 2 or 3 dimensions:
only `source` and the sizes differ. y[i, j] is the sum over k of A[i, k] w[k, j], in
tiles of 32 x 32. A product's A is x itself. A convolution's rows are its output's
pixels, its k is (32 channels, tap), and A's row is the pixel of x the tap reads there.
"""

import math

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
