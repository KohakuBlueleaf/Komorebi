"""A regular thread's plan: every core's words make the tiles its thread's index says,
for a product, convolutions of 1, 2 and 3 dimensions, and threads of several sums and
an end, in rounds (no card)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from regular_fixture import block_made, faces, plan_of

sys.path.insert(0, str(Path(__file__).parents[4] / "examples" / "35_threads"))
import same

import komorebi as km
from komorebi.dsl.threads.regular.plan import HEAD


class Part(same.Product):
    """The threads from tile row FIRST on."""

    FIRST = 1

    def source(self, i, k):
        return i + self.FIRST, k


def part_of_convolution():
    """The output's rows from 32 on, its class asked for each row."""
    made, k, x, w, y = same.convolution((13, 21), 64, 64, (3, 3), pad=(1, 1))

    class Rows(made):
        FIRST = 32

        def source(self, row: km.Row, k):
            return super().source(row + self.FIRST, k)

    return Rows, k, x, w, y[32:]


def part_of_product():
    _, k, x, w, y = same.product(256, 128, 96)
    return Part, k, x, w, y[32:]


CASES = {
    "product": lambda: same.product(256, 128, 96),
    "product, odd rows": lambda: same.product(70, 64, 33),
    "product, odd in the middle": lambda: same.product(70, 100, 33),
    "product, less than a tile": lambda: same.product(1, 9, 3),
    "conv1d": lambda: same.convolution((100,), 40, 33, (3,), pad=(1,)),
    "conv1d, dilated": lambda: same.convolution(
        (77,), 64, 32, (4,), (2,), (3,), dilation=(5,)
    ),
    "conv2d": lambda: same.convolution((13, 21), 64, 64, (3, 3), pad=(1, 1)),
    "conv2d, strided": lambda: same.convolution(
        (30, 17), 32, 32, (3, 2), (2, 3), (1, 0), (1, 2)
    ),
    "conv2d, 1 x 1": lambda: same.convolution((8, 24), 64, 32, (1, 1)),
    "conv3d": lambda: same.convolution((5, 7, 9), 32, 64, (3, 1, 3), pad=(1, 0, 1)),
    "product, a part of its rows": part_of_product,
    "conv2d, a part of its rows": part_of_convolution,
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("cores", [None, (1, 1)])
def test_the_blocks_are_the_operands(case, cores):
    made, k, x, w, y = CASES[case]()
    plan = plan_of(made, k, (x.shape, w.shape, y.shape), cores=cores)
    i_block, j_block = plan.shape.block
    step, columns = plan.shape.step, plan.threads[1]
    side, right = plan.sides["left"], plan.sides["right"]
    data = {"left": [faces(x)], "right": [faces(w)]}
    total = {}
    sums = np.zeros((plan.threads[0] * 32, columns * 32))
    for name, each in (("left", side), ("right", right)):
        for core, words in each.words.items():
            core_x, core_y = core % 12, core // 12
            own = core_x if each.along == "column" else core_y
            line = list(words[5:21])
            rank = line.index(core)
            # one line a row, over both panels: no other on the ring its casters use
            across = shape_of(plan, each)
            assert each.ranks == across and words[0] != words[1] or across == 1
            assert len(each.turns[core]) == len(range(rank, plan.blocks, each.ranks))
            for turn in range(len(each.turns[core])):
                block = rank + turn * each.ranks
                total[name, own, block] = block_made(
                    words, turn, data[name], each.made, each.staged
                )
    for own_i in range(-(-plan.threads[0] // i_block)):
        for own_j in range(-(-plan.threads[1] // j_block)):
            for n in range(plan.blocks):
                a = whole(total["left", own_i, n], i_block, step)
                b = whole(total["right", own_j, n], step, j_block)
                top, first = own_i * i_block * 32, own_j * j_block * 32
                part = sums[top : top + i_block * 32, first : first + j_block * 32]
                part += (a @ b)[: part.shape[0], : part.shape[1]]
    got = sums[: y.shape[0], : y.shape[1]]
    assert np.abs(got - y).max() < 1e-6 * np.abs(y).max()


class Gated(km.Program):
    """Two sums that share x, and an end of r, a thread's own, and g, one row."""

    K = km.constant()
    x: km.Tensor
    a: km.Tensor
    b: km.Tensor
    r: km.Tensor
    g: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            up += self.x.tiles[i, k] @ self.a.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.b.tiles[k, j]
        self.y.tiles[i, j] = self.r.tiles[i, j] + up * gate * self.g.tiles[0, j].row()


@pytest.mark.parametrize(
    "given", [{}, {"cores": (3, 2)}, {"cores": (2, 3), "room": 300_000}]
)
@pytest.mark.parametrize("shape", [(1, 288, 128, 416), (3, 77, 100, 401)])
def test_a_thread_of_two_sums_and_an_end(given, shape):
    draw = np.random.default_rng(1)
    batch, n, inner, m = shape
    sizes = (batch, n, inner), (inner, m), (inner, m), (batch, n, m), (1, m)
    x, a, b, r, g = (draw.normal(size=size).astype(np.float32) for size in sizes)
    plan = plan_of(Gated, 4, [v.shape for v in (x, a, b, r, g, r)], **given)
    assert (plan.rounds > 1) == ("room" in given)
    left, right = plan.sides["left"], plan.sides["right"]
    tensors = {"left": [faces(x), faces(r)], "right": [faces(v) for v in (a, b, g)]}
    (high, wide), step = plan.shape.block, plan.shape.step
    lines = {}  # what each line casts, in its order, and each core's own tiles
    own = {}
    for name, side in (("left", left), ("right", right)):
        for core, words in side.words.items():
            at = core % 12 if side.along == "column" else core // 12
            line, casts = list(words[5:21]), 0
            for job in range(words[3]):
                tiles = block_made(words, job, tensors[name], side.made, side.staged)
                if words[HEAD + 6 * job + 5]:
                    own.setdefault(core, []).append(tiles[:wide])
                    continue
                place = line.index(core) + casts * side.ranks
                lines[name, at, place] = tiles
                casts += 1
    down_, across_ = (-(-side // 32) * 32 for side in (n, m))
    got = np.zeros((batch * down_, across_))
    for core in left.words:
        across, down = core % 12, core // 12
        i, j = (across, down) if plan.shape.along == "i" else (down, across)
        rows = iter(own[core])
        for lap, (top, first) in enumerate(plan.shape.tops()):
            up = gate = 0
            for block in range(plan.blocks):
                xs = whole(
                    lines["left", i, lap * plan.blocks + block][: high * step],
                    high,
                    step,
                )
                both = lines["right", j, lap * (plan.blocks + 1) + block]
                size = step * wide
                up = up + xs @ whole(both[:size], step, wide)
                gate = gate + xs @ whole(both[size : 2 * size], step, wide)
            tail = lines["right", j, lap * (plan.blocks + 1) + plan.blocks]
            row = whole(tail[:wide], 1, wide)[:1]
            mine = np.concatenate([whole(next(rows), 1, wide) for _ in range(high)])
            y = mine + up * gate * row
            top, first = (top + i) * high * 32, (first + j) * wide * 32
            part = got[top : top + high * 32, first : first + wide * 32]
            part += y[: part.shape[0], : part.shape[1]]
    got = got.reshape(batch, down_, across_)[:, :n, :m]
    want = r + (x @ a.astype(np.float64)) * (x @ b.astype(np.float64)) * g[:1]
    assert np.abs(got - want).max() < 1e-6 * np.abs(want).max()


def shape_of(plan, side):
    """The cores along the way `side` is cast."""
    return plan.shape.cores[side.along == "column"]


def whole(tiles, rows, columns):
    """A block's tiles as an array; the tiles past the threads' last are not read."""
    tiles = np.nan_to_num(tiles).astype(np.float64)
    tiles = tiles.reshape(rows, columns, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5)
    return tiles.reshape(rows * 32, columns * 32)
