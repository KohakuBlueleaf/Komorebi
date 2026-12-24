# Page reads

How many random pages a second does the card's DRAM give the cores? Each core's reader
reads random pages of a 128 MiB tensor, a few in flight, and does nothing else: the
ceiling for programs whose data name the pages they read, such as
[36_message_fetch](../../../examples/36_message_fetch/README.md).

## Result

2026-12-25, one P150A, AICLK 1,350 MHz, 118 cores, 2,000 reads a core, millions of
pages a second (GB/s):

| Page | 1 in flight | 4 | 14 |
|---|---|---|---|
| 64 B | 284 (18) | 514 (33) | 382 (24) |
| 1 KiB | 257 (263) | 369 (378) | 336 (344) |
| 4 KiB | 102 (417) | 104 (427) | 103 (422) |

At 4 KiB one read in flight a core already fills the DRAM. Below, four are enough, and
more make it slower. Random pages of 4 KiB come at 86 % of the 495.6 GB/s of reads in
order.

## Running it

```
cd experiments/noc/page_reads
python page_reads.py
python page_reads.py --page-bytes 2048 --window 1 2 4 8 14
```

A read in flight has a transaction id of its own, so the reader sees each land.
