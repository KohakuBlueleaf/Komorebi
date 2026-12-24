"""The threads of example 14 (three message handlers written by hand) as one thread
written straight, checked by that example's replay. See README.md."""

import argparse
import sys
from pathlib import Path

import numpy as np

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "14_message_handlers"))

import replay  # example 14's


def mix(x: km.u32) -> km.u32:
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    x *= 0x846CA68B
    x ^= x >> 16
    return x


class Handlers(km.Program):
    """A key is on its rank or, one time in four, asked for at the next one."""

    RANKS = km.constant(118)
    THREADS = km.constant(10000)
    lookups: km.Home[km.u32, RANKS]  # keys asked for at each rank
    values: km.Home[km.u32, RANKS]
    totals: km.Home[km.u32, THREADS]

    def holds(self, key: km.u32, rank: km.u32) -> km.u32:
        last = (key % self.RANKS + self.RANKS - 1) % self.RANKS
        return rank == last or mix(key ^ rank * 0x9E3779B1) & 3 != 0

    @km.thread
    def follow(self, thread: km.u32, steps: km.u32):
        key = mix(thread + 1)
        total = 0
        for _ in range(steps):
            rank = key % self.RANKS
            km.go(self.lookups[rank])
            self.lookups[rank] += 1
            while not self.holds(key, rank):
                rank = (rank + 1) % self.RANKS
                km.go(self.lookups[rank])
                self.lookups[rank] += 1
            value = mix(key + 0x632BE5AB)
            rank = value % self.RANKS
            km.go(self.values[rank])
            self.values[rank] += 1
            total += value
            key = mix(value ^ 0x85EBCA6B)
        km.emit(self.totals[thread], total)


def log(line):
    print(line, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--threads", type=int, default=10000)
    parser.add_argument("--steps", type=int, default=43)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    print(Handlers.report())
    exact, times = True, []
    with km.Session(log=log) as session:
        ranks = args.ranks or session.ranks - 2
        wanted = replay.replay(args.threads, args.steps, ranks)
        for _ in range(args.repeat):
            program = Handlers(
                session,
                ranks=ranks,
                RANKS=ranks,
                THREADS=args.threads,
                place={"totals": km.cyclic},
            )
            event = program.run(Handlers.follow, args.threads, args.steps)
            total = int(program.totals.read().astype(np.uint64).sum())
            exact = exact and (
                bool((program.lookups.read() == wanted["lookups"]).all())
                and bool((program.values.read() == wanted["values"]).all())
                and total == int(wanted["sum"].sum())
            )
            times.append(event.microseconds)
    print(
        f"{ranks} ranks, {args.threads:,} threads of {args.steps} steps: "
        f"{'exact' if exact else 'NOT exact'}, median {np.median(times):,.0f} us "
        f"({min(times):,.0f} to {max(times):,.0f}, {args.repeat} runs)"
    )
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
