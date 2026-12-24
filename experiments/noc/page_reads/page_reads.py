"""The card's ceiling for random page reads: each core's reader reads random pages of a
DRAM tensor, a few in flight, and nothing looks at them. See README.md."""

import argparse
import json
import sys
from pathlib import Path

import komorebi as km
from komorebi.bench import power

HERE = Path(__file__).resolve().parent
TENSOR_BYTES = 1 << 27


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=118, help="cores")
    parser.add_argument("--reads", type=int, default=2000, help="a core")
    parser.add_argument("--window", type=int, nargs="+", default=[1, 4, 14])
    parser.add_argument("--page-bytes", type=int, nargs="+", default=[64, 1024, 4096])
    args = parser.parse_args()
    if not all(1 <= window <= 14 for window in args.window):
        parser.error("--window: 1 to 14 (a transaction id a read in flight)")
    rows = []
    with km.Session() as session:
        most = max(args.page_bytes)
        program = km.Program(
            "page_reads",
            kernels=HERE / "kernels",
            buffers=[km.Buffer(0, "uint32", most, 14)],
            handlers=HERE / "kernels" / "probe.h",
        )
        tensors = {
            size: session.empty((TENSOR_BYTES // size, size // 4), "uint32")
            for size in args.page_bytes
        }
        run = session.load(program, deadline=5.0, wait=1.0)
        for size, tensor in tensors.items():
            for window in args.window:
                words = [args.reads, window, tensor.address, tensor.pages, size]
                event = run.wait(
                    run.submit("read", (0, args.count), words, exclusive=True)
                )
                rate = args.reads * args.count / event.microseconds
                rows.append(
                    {
                        "page_bytes": size,
                        "window": window,
                        "microseconds": round(event.microseconds, 1),
                        "million_reads_a_second": round(rate, 1),
                        "gigabytes_a_second": round(rate * size / 1e3, 1),
                    }
                )
                print(json.dumps(rows[-1]), flush=True)
        run.stop()
    print(json.dumps(power.clocked({"ok": True, "rows": rows})), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
