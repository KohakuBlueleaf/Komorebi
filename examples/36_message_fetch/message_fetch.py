"""The message fetch example on a card: threads walk a table in DRAM, each page named by
the word before it. A thread's page is read inside the message loop while its core goes
on with the other threads; every read is checked against a numpy replay. See README.md.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [
    str(HERE),
    str(ROOT / "src"),
]

import replay  # noqa: E402

import komorebi as km  # noqa: E402
from komorebi.bench import power  # noqa: E402

WORDS = km.abi.constants(HERE / "kernels" / "fetch.h", known=km.abi.headers().constants)
RUNTIME = ROOT / "src" / "komorebi_native" / "kernels"
STARTED = time.monotonic()


def log(message):
    """A progress line with seconds since start, flushed."""
    print(f"[{time.monotonic() - STARTED:7.2f}] {message}", flush=True)


def options(parser):
    """The options this program and its class form share."""
    parser.add_argument(
        "--count", type=int, default=0, help="group: cores 0 to count - 1 (0: all)"
    )
    parser.add_argument(
        "--threads", type=int, nargs="+", default=[4], help="threads a rank"
    )
    parser.add_argument("--steps", type=int, default=100, help="pages a thread reads")
    parser.add_argument("--pages", type=int, default=1 << 15, help="the table's pages")
    parser.add_argument("--page-bytes", type=int, default=4096)
    parser.add_argument(
        "--slots", type=int, default=16, help="pages in L1 a core (fetch_pages)"
    )
    parser.add_argument(
        "--moves", type=int, default=0, help="a thread moves after so many pages"
    )
    parser.add_argument("--repeat", type=int, default=1, help="runs of each case")
    parser.add_argument("--deadline", type=float, default=5.0, help="a run, seconds")
    parser.add_argument("--wait", type=float, default=1.0, help="wait limit, seconds")


def checked(args, threads, ranks, rows, expected, event):
    """One run's record: exact against the replay, the reads and their rate."""
    names = {"reads": "Reads", "reports": "Reports", "sum": "Sum", "state": "State"}
    differ = [
        name
        for name, key in names.items()
        if not (rows[:ranks, WORDS[f"kRes{key}"]] == expected[name]).all()
    ]
    wrong = int(
        rows[:, WORDS["kResWrong"]].sum() + rows[:, WORDS["kResRejected"]].sum()
    )
    done = event is not None and event.kind == "done"
    record = {
        "threads": threads,
        "event": event.kind if event else None,
        "exact": done and not differ and not wrong,
        "differ": differ,
        "wrong": wrong,
        "reads": int(expected["reads"].sum()),
        "run_microseconds": round(event.microseconds, 1) if done else None,
    }
    if done:
        rate = record["reads"] / event.microseconds  # millions a second
        record["million_reads_a_second"] = round(rate, 1)
        record["gigabytes_a_second"] = round(rate * args.page_bytes / 1e3, 1)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options(parser)
    parser.add_argument(
        "--waits", action="store_true", help="the waiting form: fetch_now"
    )
    parser.add_argument(
        "--past-end", action="store_true", help="ask past the table: the give-up"
    )
    args = parser.parse_args()
    table = replay.table(args.pages, args.page_bytes)
    runs = []
    with km.Session(log=log) as session:
        grid = session.grid
        pages = session.tensor(table, "uint32")
        zeros = np.zeros((grid[0] * grid[1], WORDS["kResWords"]), np.uint32)
        results = session.tensor(zeros, "uint32", shard_grid=grid)
        program = km.Program(
            "message_fetch",
            kernels={
                "reader": RUNTIME / "messages/reader.cpp",
                "compute": HERE / "kernels" / "compute.cpp",
                "writer": RUNTIME / "messages/writer.cpp",
            },
            args=lambda core: ([], [], [results.address]),
            handlers=HERE / "kernels" / "fetch.h",
        ).dynamic(
            "walk",
            "read",
            "report",
            max_live=1 << 13,
            queue_messages=1 << 13,
            fetch_pages=args.slots,
            fetch_bytes=args.page_bytes,
        )
        run = session.load(program, deadline=args.deadline, wait=args.wait)
        count = args.count or session.ranks
        ranks = count - program.messages.counters
        gave = None
        for threads in args.threads:
            expected = replay.replay(table, threads, args.steps, args.moves, ranks)
            named = 2 * args.pages if args.past_end else args.pages
            words = [threads, args.steps, pages.address, named, args.page_bytes]
            words += [args.moves, int(args.waits)]
            for _ in range(args.repeat):
                handle = run.submit("walk", (0, count), words, exclusive=True)
                try:
                    event = run.wait(handle)
                except km.CommandTimeout as error:
                    gave = str(error).rsplit("; ", 1)[
                        -1
                    ]  # who gave the run up, and why
                    break
                (raw,) = session.read(results)  # the program stays loaded
                rows = raw.view(np.uint32)[:count]
                runs.append(checked(args, threads, ranks, rows, expected, event))
                log(json.dumps(runs[-1]))
            if gave:
                log(gave)
                break
        if not gave:
            run.stop()
    ok = "fetch (page" in (gave or "") if args.past_end else not gave
    ok = ok and all(one["exact"] for one in runs)
    report = {"ok": ok, "gave_up": gave, "page_bytes": args.page_bytes, "runs": runs}
    print(json.dumps(power.clocked(report)), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
