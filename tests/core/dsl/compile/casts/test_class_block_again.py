"""A block a broadcast cast, taken by two products of one turn (no card): waited for
once at its cast, read in place by both, freed once at the end of the turn."""

import pytest
from broadcast_product_fixture import project, tensors

import komorebi as km
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source, movement_source

STEP, HIGH, WIDE = 2, 2, 3


class Twice(km.Program):
    """The left block of a turn in two products, each with a weight of its own cast."""

    up: km.L1[km.fp32, HIGH, WIDE, 32, 32]
    gate: km.L1[km.fp32, HIGH, WIDE, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        along = km.Broadcast(self, along="row", window=2)
        down = km.Broadcast(self, along="column", window=2)
        for i in range(4):
            if along.sender():
                xs = along.cast(x.tiles[0:HIGH, i * STEP : i * STEP + STEP].read())
            else:
                xs = along.arrive()
            if down.sender():
                ws = down.cast(w.tiles[i * STEP : i * STEP + STEP, 0:WIDE].read())
            else:
                ws = down.arrive()
            self.up += project(xs, ws)
            self.gate += project(xs, ws)
        y.tiles[0:HIGH, 0:WIDE].write(self.up)
        y.tiles[0:HIGH, WIDE : 2 * WIDE].write(self.gate)


class SomeTurns(km.Program):
    """A block cast in the turns an if picks."""

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor, n: int):
        down = km.Broadcast(self, along="column", window=2)
        for i in range(n):
            acc = km.tile.zeros(km.fp32, 2)
            if i > 0:
                if down.sender():
                    ws = down.cast(w.tiles[i : i + 1, 0:2].read())
                else:
                    ws = down.arrive()
                for xb in km.Stream(x.tiles[self.rank : self.rank + 1, 0:1], block=1):
                    acc += project(xb, ws)
            y.tiles[self.rank : self.rank + 1, 0:2].write(acc)


class Skipped(km.Program):
    """A block cast every turn and taken in some."""

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        down = km.Broadcast(self, along="column", window=2)
        for i in range(4):
            if down.sender():  # noqa: SIM108
                ws = down.cast(w.tiles[0:1, 0:2].read())
            else:
                ws = down.arrive()
            if i < self.rank:
                km.cxx("(void)ws;", takes=[ws])


def turn_of(cls):
    """The compute lines of the loop's turn."""
    source = compute_source(compile_class(cls, {}, tensors()))
    return source[source.index("for (uint32_t i = 0;") :]


def test_a_block_two_products_take_is_waited_for_and_freed_once_a_turn():
    turn = turn_of(Twice)
    for block in ("kBroadcast0", "kBroadcast1"):
        assert turn.count(f"km::broadcast_receive(compute, {block},") == 1
        assert turn.count(f"km::broadcast_done({block},") == 1
        last = turn.rindex(f"matmul_block({'kBroadcast0'},")
        assert turn.index(f"km::broadcast_done({block},") > last
    assert turn.count("matmul_block(kBroadcast0, kBroadcast1,") == 2


def test_a_block_some_turns_skip_is_refused():
    said = r"down's block is not filled as often as it is freed on every path"
    with pytest.raises(Refused, match=said) as error:
        compile_class(Skipped, {}, tensors())
    assert "under `line" in str(error.value) and "if i < self.rank:" in str(error.value)


def test_a_cast_under_an_if_of_its_loop_counts_the_blocks_it_cast():
    """Compute ends on the mover's count: the loop's own would wait for good."""
    built = compile_class(SomeTurns, {}, tensors())
    movement, compute = movement_source(built), compute_source(built)
    assert "down.reserve(km_blocks_down)" in movement
    assert "!down.cast(km_blocks_down)" in movement
    under = compute[compute.index("if (i > 0) {") :]
    assert under.index("km_blocks_down++") < under.index("tile_regs_commit")
    assert "kBroadcast0Window, km_blocks_down);" in compute
