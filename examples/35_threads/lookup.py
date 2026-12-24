"""Threads that follow keys through a table spread over the cores: a key's slot gives a
value's number, the value gives the next key. See README.md."""

import argparse
import sys

import numpy as np

import komorebi as km

MULTIPLY, ADD = 7, 3  # the next key's number: value number x 7 + 3
KEY, VALUE = 0, 1  # a slot's words


def mix(x: km.u32) -> km.u32:
    """A key from its number: 32 bits, no two alike."""
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    x *= 0x846CA68B
    x ^= x >> 16
    return x


class Lookup(km.Program):
    """An open table: a key is in slot key % SLOTS or the first after it that has it."""

    KEYS = km.constant(6554)
    SLOTS = km.constant(16384)
    THREADS = km.constant(10000)
    table: km.Home[km.Words[2], SLOTS]
    values: km.Home[km.u32, KEYS]
    totals: km.Home[km.u32, THREADS]

    @km.thread
    def query(self, thread: km.u32, steps: km.u32):
        key = mix(thread % self.KEYS + 1)
        total = 0
        for _ in range(steps):
            slot = key % self.SLOTS
            km.go(self.table[slot])
            while self.table[slot][KEY] != key:
                slot = (slot + 1) % self.SLOTS
                km.go(self.table[slot])
            number: km.u32 = self.table[slot][VALUE]
            km.go(self.values[number])
            total += self.values[number]
            key = mix((number * MULTIPLY + ADD) % self.KEYS + 1)
        km.emit(self.totals[thread], total)


def filled(keys, slots):
    """The table of the first `keys` keys, each at the first free slot from its own."""
    table = np.zeros((slots, 2), np.uint32)
    for number, key in enumerate(mix(np.arange(1, keys + 1, dtype=np.uint32))):
        at = int(key) % slots
        while table[at, KEY]:
            at = (at + 1) % slots
        table[at] = key, number
    return table


def expected(values, threads, steps):
    """Every thread's total, followed in numpy."""
    number = np.arange(threads, dtype=np.uint32) % len(values)
    total = np.zeros(threads, np.uint32)
    for _ in range(steps):
        total += values[number]
        number = (number * MULTIPLY + ADD) % len(values)
    return total


def log(line):
    print(line, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--threads", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=43)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    print(Lookup.report())
    keys, slots = Lookup.KEYS.default, Lookup.SLOTS.default
    values = np.random.default_rng(1).integers(0, 1 << 32, keys, np.uint32)
    exact, times = True, []
    with km.Session(log=log) as session:
        program = Lookup(
            session,
            ranks=args.ranks,
            THREADS=args.threads,
            table=filled(keys, slots),
            values=values,
        )
        for _ in range(args.repeat):
            event = program.run(Lookup.query, args.threads, args.steps)
            same = program.totals.read() == expected(values, args.threads, args.steps)
            exact = exact and bool(same.all())
            times.append(event.microseconds)
        ranks = program.ranks
    print(
        f"{ranks} ranks, {args.threads:,} threads of {args.steps} steps: "
        f"{'exact' if exact else 'NOT exact'}, median {np.median(times):,.0f} us "
        f"({min(times):,.0f} to {max(times):,.0f}, {args.repeat} runs)"
    )
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
