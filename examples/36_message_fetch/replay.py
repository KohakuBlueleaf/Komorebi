"""The table of the message fetch example and the numpy replay of its threads: what each
rank reads and what the threads that end there bring back."""

import numpy as np

U32 = np.uint32


def mix(value):
    """fetch.h's mixer on an array of uint32."""
    value = value ^ (value >> U32(16))
    value = value * U32(0x7FEB352D)
    value = value ^ (value >> U32(15))
    value = value * U32(0x846CA68B)
    return value ^ (value >> U32(16))


def table(pages, page_bytes, seed=1):
    """`pages` rows of random words, the first a row's number and the last its
    complement: a page that is not the one asked for, or not whole, is seen."""
    rows = np.random.default_rng(seed).integers(
        0, 1 << 32, (pages, page_bytes // 4), dtype=U32
    )
    rows[:, 0] = np.arange(pages)
    rows[:, -1] = ~rows[:, 0]
    return rows


def replay(rows, threads, steps, moves, ranks):
    """Per rank: {reads, reports, sum, state} (sums mod 2^32) of `threads` threads a
    rank, each reading `steps` pages and moving after every `moves`."""
    pages, words = rows.shape
    origin = np.repeat(np.arange(ranks), threads)
    state = mix(np.arange(1, ranks * threads + 1, dtype=U32))
    at, total = origin.copy(), np.zeros_like(state)
    reads = np.zeros(ranks, np.int64)
    for left in range(steps, 0, -1):
        reads += np.bincount(at, minlength=ranks)
        word = rows[state % U32(pages), 1 + (state >> U32(7)) % U32(words - 2)]
        total += word
        state = mix(state + word)
        if moves and left > 1 and (left - 1) % moves == 0:
            at = (state % U32(ranks)).astype(np.int64)
    ends = [np.zeros(ranks, U32), np.zeros(ranks, U32)]
    np.add.at(ends[0], origin, total)
    np.add.at(ends[1], origin, state)
    reports = np.full(ranks, threads)
    return {"reads": reads, "reports": reports, "sum": ends[0], "state": ends[1]}
