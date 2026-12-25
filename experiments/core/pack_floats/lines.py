"""A thread's lines of floats, each result bit for bit against numpy's fp32: on a card,
and with --host the same C++ on this machine. See README.md."""

import argparse
import math
import os
import sys

os.environ.setdefault("TT_METAL_SLOW_DISPATCH_MODE", "1")

import numpy as np
from floats import EDGES, different, floats

import komorebi as km


class Lines(km.Program):
    """A thread a pair of numbers: every float operation a line may have."""

    PAIRS = km.constant()
    given: km.Home[km.Floats[3], PAIRS]
    real: km.Home[km.Floats[16], PAIRS]
    word: km.Home[km.Words[9], PAIRS]
    sums: km.Home[km.fp32, PAIRS] = km.home(merge=km.add)
    tops: km.Home[km.fp32, PAIRS] = km.home(merge=km.max)

    @km.thread
    def pair(self, i: km.u32):
        km.go(self.given[i])
        a = self.given[i][0]
        b = self.given[i][1]
        c = self.given[i][2]
        carried = a / c
        far = self.PAIRS - 1 - i  # on another core
        km.go(self.real[far])
        self.real[far][0] = a + b
        self.real[far][1] = a - b
        self.real[far][2] = a * b
        self.real[far][3] = a * b + c
        self.real[far][4] = a / b
        self.real[far][5] = math.sqrt(a)
        self.real[far][6] = a // b
        self.real[far][7] = a % b
        self.real[far][8] = min(a, b)
        self.real[far][9] = max(a, b)
        self.real[far][10] = abs(a)
        self.real[far][11] = math.floor(a)
        self.real[far][12] = a / 3.0
        self.real[far][13] = a / c + b / c
        self.real[far][14] = a / 1024.0
        self.real[far][15] = carried
        km.go(self.word[i])
        self.word[i][0] = int(a)
        self.word[i][1] = a == b
        self.word[i][2] = a < b
        self.word[i][3] = a <= b
        self.word[i][4] = a != b
        self.word[i][5] = a > b
        self.word[i][6] = a >= b
        self.word[i][7] = not a < b
        self.word[i][8] = 1 if a else 0

    @km.thread
    def add(self, i: km.u32):
        km.go(self.given[i >> 1])
        value = self.given[i >> 1][i & 1]
        km.emit(self.sums[self.PAIRS - 1 - (i >> 1)], value)

    @km.thread
    def top(self, i: km.u32):
        km.go(self.given[i >> 1])
        value = self.given[i >> 1][i & 1]
        km.emit(self.tops[self.PAIRS - 1 - (i >> 1)], value)


REAL = ("a + b", "a - b", "a * b", "a * b + c", "a / b", "sqrt(a)", "a // b", "a % b")
REAL += ("min(a, b)", "max(a, b)", "abs(a)", "floor(a)", "a / 3.0", "a / c + b / c")
REAL += ("a / 1024.0", "a / c, carried", "emits, added", "emits, the most")
NEVER = np.False_
KINDS = ("bits", "near", "halfway", "small")
WORD = ("int(a)", "a == b", "a < b", "a <= b", "a != b", "a > b", "a >= b")
WORD += ("not a < b", "1 if a else 0")


def whole(x):
    """int(x) of each as its word mod 2^32, 0 where Python raises."""
    x = np.where(np.isfinite(x), x, 0).astype(np.float64)
    size, up = np.frexp(np.trunc(x))
    size, up = (size * 2.0**53).astype(np.int64), up.astype(np.int64) - 53
    down = size >> np.clip(-up, 0, 63)
    left = np.where(up < 32, down << np.clip(up, 0, 31), 0)
    return (left & 0xFFFFFFFF).astype(np.uint32)


def python(given):
    """The results as numpy's fp32 gives them, words; and for each line of floats
    whether a denormal is added, subtracted, multiplied or made so on its way."""
    a, b, c = np.ascontiguousarray(given.T)
    three = np.float32(3.0)
    down = np.floor(a)
    zero = np.float32(0)
    most = np.where(a > zero, a, zero)
    real = [
        a + b, a - b, a * b, a * b + c, a / b, np.sqrt(a), a // b, a % b,
        np.where(b < a, b, a), np.where(b > a, b, a), abs(a),
        np.where(down == 0, zero, down), a / three, a / c + b / c,
        a / np.float32(1024.0), a / c, zero + a + b, np.where(b > most, b, most),
    ]  # fmt: skip
    word = [whole(a), a == b, a < b, a <= b, a != b, a > b, a >= b, ~(a < b), a != 0]
    left = np.fmod(a, b)
    tiny = [denormal(a, b, a + b), denormal(a, b, a - b), denormal(a, b, a * b)]
    tiny += [denormal(a, b, c, a * b, real[3]), NEVER, NEVER]
    tiny += [denormal(a, b, left, a - left), denormal(b, left, real[7])]
    tiny += [NEVER] * 5 + [denormal(a / c, b / c, real[13])]
    tiny += [denormal(a, real[14]), NEVER, denormal(a, b, real[16]), NEVER]
    real = [each.view(np.uint32) for each in real]
    return real, [each.astype(np.uint32) for each in word], tiny


def denormal(*values):
    """Where one of them is a denormal."""
    return np.any([(x != 0) & (abs(x) < np.float32(2.0**-126)) for x in values], axis=0)


def pairs(rng, count, kind):
    """`count` rows of three numbers: bit patterns, or (near) of 2^-16 to 2^16, or
    (halfway) with a / b, then sqrt(a), as near the middle of two floats as they come,
    or (small) with a / b, a / c and a / 1024 under 2^-126; the edges' pairs first."""
    words = rng.integers(0, 1 << 32, (count, 3), np.uint32)
    if kind == "near":
        exponents = rng.integers(111, 144, words.shape, np.uint32) << 23
        words = (words & 0x807FFFFF) | exponents
    if kind == "small":
        low, high = ([1, 127, 127], [12, 151, 151])
        exponents = rng.integers(low, high, words.shape, np.uint32) << 23
        words = (words & 0x807FFFFF) | exponents
    if kind == "halfway":
        x = floats((words & 0x7FFFFF) | 0x3F800000).astype(np.float64)
        between = x[:, 0] + 2.0**-24
        root = np.arange(count) % 2 == 1
        a = np.where(
            root, between * between * 4.0 ** (words[:, 2] % 8), between * x[:, 1]
        )
        words[:, 0] = a.astype(np.float32).view(np.uint32)
        words[:, 1] = (words[:, 1] & 0x7FFFFF) | 0x3F800000
    every = np.array([*EDGES, *(e | 1 << 31 for e in EDGES)], np.uint32)
    edges = np.stack(np.meshgrid(every, every), -1).reshape(-1, 2)[:count]
    words[: len(edges), :2] = edges
    return words


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pairs", type=int, default=1 << 20, help="a run")
    parser.add_argument("--runs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--host", action="store_true")
    args = parser.parse_args()
    np.seterr(all="ignore")
    rng = np.random.default_rng(args.seed)
    found = {name: [0, 0, ""] for name in (*REAL, *WORD)}

    def judge(program):
        for run in range(args.runs):
            words = pairs(rng, args.pairs, KINDS[run % 4])
            given = floats(words)
            program.given.write(given)
            for state in (program.sums, program.tops):
                state.write(np.zeros(args.pairs, np.float32))
            program.run("pair", args.pairs)
            program.run("add", 2 * args.pairs)
            program.run("top", 2 * args.pairs)
            real, word, tiny = python(given)
            got = [
                *program.real.read()[::-1].T,
                program.sums.read()[::-1],
                program.tops.read()[::-1],
            ]
            got = [np.ascontiguousarray(each).view(np.uint32) for each in got]
            for name, one, wanted, small in zip(REAL, got, real, tiny, strict=True):
                off = different(one, wanted, None, True)
                note(found[name], off, off & ~small, words, one, wanted)
            for name, one, wanted in zip(
                WORD, program.word.read().T, word, strict=True
            ):
                off = one != wanted
                note(found[name], off, off, words, one, wanted)

    if args.host:
        judge(Lines.on_host(PAIRS=args.pairs, ranks=8, deadline=600.0))
    else:
        with km.Session(log=lambda line: print(line, file=sys.stderr)) as session:
            judge(Lines(session, PAIRS=args.pairs))
    print(f"{args.runs * args.pairs:,} pairs {'on the host' if args.host else ''}")
    for name, (off, left, first) in found.items():
        print(f"  {name:14}{off:>9,} differ,{left:>9,} without a denormal{first}")


def note(entry, off, left, words, got, wanted):
    entry[0] += int(off.sum())
    entry[1] += int(left.sum())
    where = np.flatnonzero(left if left.any() else off)
    if len(where) and (not entry[2] or left.any()):
        at = where[0]
        given = " ".join(f"{word:08x}" for word in words[at])
        entry[2] = f"; {given} -> {got[at]:08x}, Python's {wanted[at]:08x}"


if __name__ == "__main__":
    main()
