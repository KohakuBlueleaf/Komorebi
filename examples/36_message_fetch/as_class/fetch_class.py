"""../message_fetch.py as a class: a thread asks for the page its state names and goes
on in `read` when it is in L1; the same table, threads and replay. See ../README.md."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import komorebi as km
from komorebi.bench import power

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import message_fetch as hand  # noqa: E402  (the hand program, its options, its check)
import replay  # noqa: E402

STARTED = time.monotonic()
# The words of a core's results, as the hand program's.
READS, REPORTS, SUM, STATE, WRONG = range(5)


class Thread(km.Message):
    """A thread: the rank that seeded it, the state that names its next page and word,
    the pages left to read, the sum of the words read (mod 2^32)."""

    origin: int
    state: int
    steps: int
    sum: int


class MessageFetch(km.Program):
    """walk where a thread lands, read with its page, report at its origin."""

    WORDS = km.constant(16)  # a core's results
    PAGE = km.constant(1024)  # the words of a page
    results: km.L1[km.u32, WORDS]

    @km.handler
    def walk(self, threads: int, steps: int, table: km.Tensor, pages: int, moves: int):
        for word in range(self.WORDS):
            self.results[word] = 0
        if self.seeding():
            for index in range(threads):
                state = self.rank * threads + index + 1  # fetch.h's mix()
                state ^= state >> 16
                state *= 0x7FEB352D
                state ^= state >> 15
                state *= 0x846CA68B
                state ^= state >> 16
                seed = Thread(origin=self.rank, state=state, steps=steps)
                self.send(self.rank, seed)
        for thread in self.arrive():
            self.fetch(
                table.pages(thread.state % pages, 1), thread, to=MessageFetch.read
            )

    @km.handler
    def read(self, table: km.Tensor, pages: int, moves: int):
        for thread, page in self.arrive():
            number = thread.state % pages
            whole = page[0] == number and page[self.PAGE - 1] + number == 0xFFFFFFFF
            self.results[WRONG] += 1 - whole
            word = page[1 + (thread.state >> 7) % (self.PAGE - 2)]
            thread.sum += word
            state = thread.state + word
            state ^= state >> 16
            state *= 0x7FEB352D
            state ^= state >> 15
            state *= 0x846CA68B
            state ^= state >> 16
            thread.state = state
            thread.steps -= 1
            self.results[READS] += 1
            if thread.steps == 0:
                self.forward(thread.origin, thread, to=MessageFetch.report)
            elif moves != 0 and thread.steps % moves == 0:
                self.forward(state % self.size, thread, to=MessageFetch.walk)
            else:
                self.fetch(table.pages(state % pages, 1), thread, to=MessageFetch.read)

    @km.handler
    def report(self):
        for thread in self.arrive():
            self.results[REPORTS] += 1
            self.results[SUM] += thread.sum
            self.results[STATE] += thread.state
            self.consume()


def log(message):
    """A progress line with seconds since start, flushed."""
    print(f"[{time.monotonic() - STARTED:7.2f}] {message}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    hand.options(parser)
    args = parser.parse_args()
    table = replay.table(args.pages, args.page_bytes)
    runs = []
    with km.Session(log=log) as session:
        grid = session.grid
        pages = session.tensor(table, "uint32")
        zeros = np.zeros((grid[0] * grid[1], MessageFetch.WORDS.default), np.uint32)
        results = session.tensor(zeros, "uint32", shard_grid=grid)
        program = MessageFetch(
            table=pages, results=results, PAGE=args.page_bytes // 4, log=log
        ).dynamic(
            "walk",
            "read",
            "report",
            max_live=1 << 13,
            queue_messages=1 << 13,
            fetch_pages=args.slots,
        )
        run = session.load(program, deadline=args.deadline, wait=args.wait)
        count = args.count or session.ranks
        ranks = count - program.messages.counters
        for threads in args.threads:
            expected = replay.replay(table, threads, args.steps, args.moves, ranks)
            for _ in range(args.repeat):
                event = run.wait(
                    run.submit(
                        MessageFetch.walk,
                        (0, count),
                        args=(threads, args.steps, pages, args.pages, args.moves),
                        exclusive=True,
                    )
                )
                (raw,) = session.read(results)  # the program stays loaded
                rows = raw.view(np.uint32)[:count]
                runs.append(hand.checked(args, threads, ranks, rows, expected, event))
                log(json.dumps(runs[-1]))
        run.stop()
    ok = all(one["exact"] for one in runs)
    report = {"ok": ok, "page_bytes": args.page_bytes, "runs": runs}
    print(json.dumps(power.clocked(report)), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
