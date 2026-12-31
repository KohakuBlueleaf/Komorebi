"""What a regular thread's plan is checked with: a 12 x 10 grid in two panels, tensors
of a shape, and a core's words followed as km_turns.hpp follows them."""

from types import SimpleNamespace

import numpy as np

from komorebi import formats, layout
from komorebi.dsl.threads.regular import make, reader
from komorebi.dsl.threads.regular.plan import (
    CLEARED,
    FACE,
    HEAD,
    ROWS,
    STAGED,
    TENSOR,
    ZEROS,
    Plan,
)

COLUMNS_NOC0 = [1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16]
GRID = (12, 10)


def nocs():
    cores = [x | y + 2 << 16 for y in range(GRID[1]) for x in COLUMNS_NOC0]
    return layout.nocs(GRID, cores, cores)


def tensor(shape, dtype="bfloat16"):
    padded = formats.padded_shape(shape, "tile")
    return SimpleNamespace(
        shape=padded, logical=shape, dtype=dtype, page_bytes=2048, layout="tile"
    )


def plan_of(cls, k, shapes, room=1_300_000, **given):
    """The plan of `cls` with K = k for its tensors, in their order, of `shapes`."""
    thread = reader.read(cls, {"K": k})
    tensors = {
        name: tensor(shape)
        for name, shape in zip(reader.tensors_of(cls), shapes, strict=True)
    }
    return Plan(make.work(thread, tensors), GRID, nocs(), "HiFi2", room, **given)


def faces(array):
    """[.., rows, columns] as the tiles of a tensor, each its four faces' rows; past the
    array's edges they hold what must not be seen."""
    spare = [(0, 0)] * (array.ndim - 2) + [(0, -n % ROWS) for n in array.shape[-2:]]
    held = np.pad(array, spare, constant_values=1e6)
    return np.concatenate(
        [formats.tilize(each) for each in held.reshape(-1, *held.shape[-2:])]
    ).reshape(-1, 4 * FACE, FACE)


def block_made(words, job, data, made, staged):
    """Job `job` of a core, by its words: the block's tiles, from those of `data`, the
    tensors as the words number them."""
    plane = words[2] // (FACE * 2)  # in rows of a face, bfloat16
    first_read, reads, first_copy, copies, tiles, own = words[HEAD + 6 * job :][:6]
    tiles &= ~CLEARED
    assert tiles <= made or own  # its own tiles have a buffer of theirs
    made = max(made, tiles)
    copies = np.reshape(words[first_copy : first_copy + 2 * copies], (-1, 2))
    done = 0
    block = np.full((made * 4 * FACE, FACE), np.nan, np.float32)
    rows = np.full((max(staged, 1) * 4 * FACE, FACE), np.nan, np.float32)
    reads = np.reshape(words[first_read : first_read + 3 * reads], (-1, 3))
    for page, to, ready in reads:
        of, staged_ = data[(to & ~STAGED) >> TENSOR], to & STAGED
        to &= (1 << TENSOR) - 1
        if staged_:
            for face in range(4):
                at = (to >> 16) * plane + (to & 0xFFFF) * ROWS
                at += (face & 1) * plane + (face >> 1) * FACE
                rows[at : at + FACE] = of[page][face * FACE : (face + 1) * FACE]
            copied(block, rows, plane, copies[done:ready])
            done = max(done, ready)
        else:
            block[to * 4 * FACE : (to + 1) * 4 * FACE] = of[page]
    copied(block, rows, plane, copies[done:])
    return block.reshape(made, 4 * FACE, FACE)


def copied(block, rows, plane, copies):
    """The copies made with the rows that are there (NaN: not yet)."""
    for where, source in copies:
        to, count = where & 0xFFFF, where >> 16 & 31
        step = (source >> 20) - (4096 if source >> 31 else 0)
        for row in range(count):
            for half in range(2):
                at = (source & 0xFFFFF) + row * step + half * plane
                value = 0.0 if where & ZEROS else rows[at]
                block[to + row + half * FACE] = value
