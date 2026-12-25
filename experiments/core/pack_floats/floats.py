"""What pack's CPU gives for each float operation, by its own instructions and by the
compiler's software float, bit for bit against numpy's fp32. See README.md."""

import argparse
import os
import secrets
import sys
from pathlib import Path

os.environ.setdefault("TT_METAL_SLOW_DISPATCH_MODE", "1")

import numpy as np

import komorebi as km
from komorebi.device import mock

KERNELS = Path(__file__).resolve().parent / "kernels"
COUNT, HEAD = 8192, 16  # layout.hpp's

# Magnitudes, as bits: 0, denormals, the least normal, around 1/2, 1, 2, 3, halves,
# around 2^23, 2^24, 2^31, 2^32, 2^126, 2^127, the largest, infinity, NaN.
EDGES = [0, 1, 0x200000, 0x400000, 0x7FFFFF, 0x800000, 0x800001, 0x1000000]
EDGES += [0x34000000, 0x3EFFFFFF, 0x3F000000, 0x3F000001, 0x3F7FFFFF, 0x3F800000]
EDGES += [0x3F800001, 0x3FC00000, 0x40000000, 0x40200000, 0x40400000, 0x40600000]
EDGES += [0x4AFFFFFF, 0x4B000000, 0x4B000001, 0x4B7FFFFF, 0x4B800000, 0x4B800001]
EDGES += [0x4EFFFFFF, 0x4F000000, 0x4F7FFFFF, 0x4F800000, 0x5F000000, 0x7E7FFFFF]
EDGES += [0x7E800000, 0x7E800001, 0x7EFFFFFF, 0x7F000000, 0x7F000001, 0x7F7FFFFF]
EDGES += [0x7F800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF]


LIBRARY = {"exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos}
OPERATIONS = 16 + len(LIBRARY)


def floats(words):
    return words.view(np.float32)


def flushed(words):
    """The words, a denormal's a zero of its sign."""
    denormal = (words & 0x7F800000 == 0) & (words & 0x7FFFFF != 0)
    return np.where(denormal, words & 0x80000000, words).astype(np.uint32)


def as_words(values):
    return np.asarray(values, np.float32).view(np.uint32)


def signed(words):
    return words.view(np.int32)


def truncated(words, low, high):
    """int(x) of each, its word; and which are in [low, high)."""
    x = floats(words).astype(np.float64)
    inside = (x > low - 1) & (x < high)
    return np.trunc(np.where(inside, x, 0)).astype(np.int64).astype(np.uint32), inside


def python(a, b, c):
    """{operation: (Python's words, where Python has one or None, whether a float)}."""
    x, y, z = floats(a), floats(b), floats(c)
    down, inside = truncated(a, -(2**31), 2**31)
    word, positive = truncated(a, 0, 2**32)
    near = np.rint(np.where(inside, x, 0).astype(np.float64)).astype(np.int64)
    near, wide = near.astype(np.uint32), x.astype(np.float64)
    return {
        "a + b": (as_words(x + y), None, True),
        "a - b": (as_words(x - y), None, True),
        "a * b": (as_words(x * y), None, True),
        "a * b + c, fmadd": (as_words((x * y) + z), None, True),
        "a == b": ((x == y).astype(np.uint32), None, False),
        "a < b": ((x < y).astype(np.uint32), None, False),
        "a <= b": ((x <= y).astype(np.uint32), None, False),
        "min, fmin": (as_words(np.where(y < x, y, x)), None, True),
        "max, fmax": (as_words(np.where(y > x, y, x)), None, True),
        "float(signed)": (as_words(signed(a).astype(np.float32)), None, True),
        "float(word)": (as_words(a.astype(np.float32)), None, True),
        "int(a) signed": (down, inside, False),
        "int(a) word": (word, positive, False),
        "int(a) signed, vector rtz": (down, inside, False),
        "int(a) word, vector rtz": (word, positive, False),
        "round(a) signed, vector": (near, inside, False),
        **{
            f"{name}(a), the C library's": (as_words(function(wide)), None, True)
            for name, function in LIBRARY.items()
        },
    }


def operands(rng, cores, kind):
    """Three operands of `cores` pages: every pair of edges, or random bit patterns,
    or (kind `near`) numbers of 2^-16 to 2^16."""
    shape = (cores, 3, COUNT)
    words = rng.integers(0, 1 << 32, shape, np.uint32)
    if kind == "near":
        exponents = rng.integers(111, 144, shape, np.uint32) << 23
        words = (words & 0x807FFFFF) | exponents
    if kind == "edges":
        every = np.array([*EDGES, *(e | 1 << 31 for e in EDGES)], np.uint32)
        pairs = np.stack(np.meshgrid(every, every), -1).reshape(-1, 2)
        words[0, :2, : len(pairs)] = pairs.T
        words = words[:1]
    return words


def ran(session, words, own_float):
    """One launch over a page of `words` a core: its results by operation."""
    cores = len(words)
    wide = session.grid[0]
    places = [(k % wide, k // wide) for k in range(cores)]
    where = [(x, y, x, y) for x, y in places]
    out_words = HEAD + OPERATIONS * COUNT
    nonce = secrets.randbits(32) | 1
    given = session.tensor(words.reshape(cores, -1), "uint32")
    taken = session.tensor(np.zeros((cores, out_words), np.uint32), "uint32")
    launch = session.launch()
    for index, count in ((0, 3 * COUNT), (16, out_words)):
        launch.cb(where, index, "float32", 4 * count, 4 * count)
    for name, cpu, tensor in (("reader", 1, given), ("writer", 0, taken)):
        launch.kernel(
            str(KERNELS / f"{name}.cpp"), where, cpu, tensor.accessor_args(), [], [],
            [(x, y, [tensor.address, k]) for k, (x, y) in enumerate(places)],
        )  # fmt: skip
    launch.kernel(
        str(KERNELS / "facts.cpp"), where, 2, [], [], [],
        [(x, y, [nonce]) for x, y in places],
        math_fidelity="HiFi4",
        flags=[("fp32_dest_acc_en", True), ("enable_trisc2_rvv", own_float)],
    )  # fmt: skip
    launch.run()
    session.device.finish()
    out = taken.read().reshape(cores, out_words)
    if not mock.active() and not (out[:, 0] == nonce).all():
        sys.exit("floats.py: a kernel did not end")
    return out[:, HEAD:].reshape(cores, OPERATIONS, COUNT).swapaxes(0, 1).copy()


def different(got, wanted, inside, real):
    """Where the words differ, one NaN as good as another."""
    off = got != wanted
    if real:
        off &= ~(np.isnan(floats(got)) & np.isnan(floats(wanted)))
    return off if inside is None else off & inside


def judged(way, kind, words, got):
    """Prints, for each operation, how many results are not Python's, and not Python's
    with denormals read and written as zeros."""
    a, b, c = (words[:, k].ravel() for k in range(3))
    exact = python(a, b, c)
    zeros = python(*(flushed(each) for each in (a, b, c)))
    print(f"\n{way}, {kind}: {a.size:,} operands")
    for name, block in zip(exact, got, strict=True):
        block = block.ravel()
        off = different(block, *exact[name])
        wanted, inside, real = zeros[name]
        near = different(block, flushed(wanted) if real else wanted, inside, real)
        line = f"  {name:28}{off.sum():>9,} differ,{near.sum():>9,} with denormals 0"
        where = np.flatnonzero(near if near.any() else off)[:2]
        for at in where:
            line += (
                f"; {a[at]:08x} {b[at]:08x} {c[at]:08x} -> {block[at]:08x}, "
                f"Python's {exact[name][0][at]:08x}"
            )
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    np.seterr(all="ignore")
    rng = np.random.default_rng(args.seed)
    with km.Session(log=lambda line: print(line, file=sys.stderr)) as session:
        cores = session.grid[0] * session.grid[1]
        for kind in ("edges", "any bits", "near"):
            words, results = operands(rng, cores, kind), []
            for own, way in ((True, "instructions"), (False, "software")):
                results.append(ran(session, words, own))
                judged(way, kind, words, results[-1])
            for name, one, other in zip(
                LIBRARY, *(r[16:] for r in results), strict=True
            ):
                off = different(one, other, None, True)
                print(f"  {name}: {off.sum():,} differ between the two builds")


if __name__ == "__main__":
    main()
