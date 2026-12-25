"""A regular thread's plan: every core's words make the tiles its thread's index says,
for a product and convolutions of 1, 2 and 3 dimensions (no card)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from regular_fixture import block_made, faces, plan_of

sys.path.insert(0, str(Path(__file__).parents[4] / "examples" / "35_threads"))
import same

import komorebi as km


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
    data = {"left": faces(x), "right": faces(w)}
    total = {}
    sums = np.zeros((plan.threads[0] * 32, columns * 32))
    for name, each in (("left", side), ("right", right)):
        for core, words in each.words.items():
            core_x, core_y = core % 12, core // 12
            own = core_x if each.along == "column" else core_y
            line = [n for n in words[4:20]]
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
    assert not sums[y.shape[0] :].any()


def shape_of(plan, side):
    """The cores along the way `side` is cast."""
    return plan.shape.cores[side.along == "column"]


def whole(tiles, rows, columns):
    """A block's tiles as an array; the tiles past the threads' last are not read."""
    tiles = np.nan_to_num(tiles).astype(np.float64)
    tiles = tiles.reshape(rows, columns, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5)
    return tiles.reshape(rows * 32, columns * 32)
