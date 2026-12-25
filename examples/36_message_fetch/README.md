# 36 message fetch

A handler asks for a page of a tensor in DRAM and its core goes on with other messages.
Threads walk a table: a thread's state names a page and a word in it, and that word
makes the next state, so no page is known before the one before it is read.

| Handler | What it does |
|---|---|
| `walk` | a thread lands at a rank: it asks for the page its state names, to go on as `read` |
| `read` | the page is here: the thread takes its word, steps its state, and asks for the next page, moves to another rank (`--moves`), or goes home |
| `report` | at the rank that seeded the thread: counts it and its sums |

```c++
messages.fetch(km::FetchPages{table, bytes, state % pages}, message, kHandlerRead);
...
const km::Body page = packet.page(index);  // in handler read
```

The first and the last word of a page name it, so a page that is not the one asked for,
or not whole, is counted wrong. The host replays every thread in numpy and compares each
rank's pages read, its threads' ends, sums and last states.
[Dynamic handlers](../../docs/reference/dynamic.md#a-page-from-dram) has the calls and
why the exchange between the CPUs is safe.

`as_class/fetch_class.py` is the same program as a class
([the lines](../../docs/reference/classes.md#pages-asked-for-in-the-loop)).

## Running it

```
cd examples/36_message_fetch
python message_fetch.py                                      # 4 threads a rank, 100 pages each
python message_fetch.py --threads 1 4 16 34 --steps 1000 --repeat 3
python message_fetch.py --threads 1 --steps 1000 --waits --repeat 3    # fetch_now
python message_fetch.py --threads 1 4 16 --steps 1000 --page-bytes 64 --pages 1048576 --slots 32
python message_fetch.py --threads 16 --steps 400 --moves 4   # to another rank every 4 pages
python message_fetch.py --count 14 --past-end                # the give-up, by name
python as_class/fetch_class.py --threads 1 4 16 34 --steps 1000 --repeat 2
```

## Measured

2026-12-25, AICLK 1,350 MHz, 118 ranks (120 cores), a table of 128 MiB, 16 slots (32
for the pages under 4 KiB); the median of three runs, every run exact. A run is timed
from its submit to its completion. The last row is
[page_reads](../../experiments/noc/page_reads/README.md): the same random pages read by
readers that do nothing else, the best of 1, 4 and 14 in flight.

| Threads a rank | 4 KiB pages | 1 KiB | 64 B |
|---|---|---|---|
| 1 | 87.4 M a second, 358 GB/s | 95.9 M | 95.8 M |
| 4 | 101.3 M, 415 GB/s | 265.9 M | 265.2 M |
| 16 | 103.4 M, 424 GB/s | 358.4 M | 438.0 M |
| 34 | 104.0 M, 426 GB/s | | |
| 1, `fetch_now` | 95.2 M, 390 GB/s | | |
| readers alone | 104.3 M, 427 GB/s | 368.8 M | 513.9 M |

So the loop reads 4 KiB pages at 97 to 99 % of what the DRAM gives random reads with 4
threads a rank or more. The class form gives 87.4, 101.3, 103.5 and 103.9 M at 1, 4, 16 and
34 threads.

A core has at most four requests open at once. Without that limit 1 KiB pages at 16
threads come at 287 M a second: as many bytes move, but the first two rows of the grid get
a fifth less than the others, and the run waits for them. Four were the best limit, or as
good as any, from 64 B to 4 KiB, 4 to 34 threads and 1 to 118 ranks.

| Case | Result |
|---|---|
| 1 rank (`--count 3`), 200 pages a thread | 1 thread 260 µs, 1.3 µs a page; 16 threads 893 µs, 0.28 µs a page |
| 16 threads, a move every 4 pages (`--steps 400 --moves 4`) | exact; 101 M pages a second |
| 34 threads, a move after every page (`--steps 400 --moves 1`) | exact; 101 M pages a second |
| 16 threads, 1 slot (`--steps 400 --slots 1`) | exact; 83 M pages a second: one slot is about a thread alone |
| pages past the table's end (`--past-end`) | the run given up: `fetch (page 37056: past its tensor's last page)` |

A program that asks for no page builds the kernels it built before, byte for byte
(examples 05, 14, 20, 23 and 24, and the two-card forms of 05, 23 and 24). Their times
on one card before and after, two rounds in turn, every run exact:

| Example | Before | After |
|---|---|---|
| 05, 10^6 forwards, the median of 10 runs | 12.30, 12.28 ms | 12.29, 12.26 ms |
| 14, 1,013,360 messages, of 10 | 11.18, 11.14 ms | 11.14, 11.17 ms |
| 20, the same as parts, of 10 | 11.12, 11.10 ms | 11.07, 11.12 ms |
| 23, a hop of 12 cores without a body, of 3 | 2.08, 2.08 µs | 2.08, 2.08 µs |
| 23, a hop with 4 KiB changed, of 3 | 7.18, 7.19 µs | 7.18, 7.19 µs |
| 24, 12 cores and 4 X280 ranks, one run, on the host's clock | 14.7, 22.1 ms | 14.5, 15.4 ms |
