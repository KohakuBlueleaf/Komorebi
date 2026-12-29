"""Refusals that say what is so, and what to write instead (no card)."""

import pytest
from broadcast_product_fixture import project, tensors

import komorebi as km
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source

K = 8


@km.tile_function
def squared(a):
    return a * a


@km.tile_function(tolerance=1e-5)
def squares(row):
    return km.reduce_sum(row * row, exact=True).col()


@km.tile_function(tolerance=1e-5)
def over_its_sum(row):
    return row * km.reduce_sum(row * row, exact=True).col()


@km.tile_function
def add_square(a, s):
    return s + a * a


@km.tile_function
def gated(up, gate):
    return up * km.silu(gate)


class Summed(km.Program):
    """A sum of a function of tiles that is no product."""

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        acc = km.tile.zeros(km.fp32)
        for a in km.Stream(x.pages(0, K)):
            acc += squared(a)
        y.pages(0, 1).write(acc)


class RowOfTwo(km.Program):
    total: km.L1[km.fp32, 1, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        for row in km.Stream(x.tiles[0:1, 0:2], row=2, block=2):
            self.total.write(squares(row))


class TwoFields(km.Program):
    """Two products of one loop, a field each."""

    a1: km.L1[km.bf16, K, 1, 32, 32]
    b1: km.L1[km.bf16, K, 1, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.a1.fill(km.Stream(w.tiles[0:K, 0:1]))
        self.b1.fill(km.Stream(w.tiles[0:K, 1:2]))
        up = km.tile.zeros(km.fp32)
        gate = km.tile.zeros(km.fp32)
        for xb in km.Stream(x.tiles[0:1, 0:K], block=2):
            up += project(xb, self.a1)
            gate += project(xb, self.b1)
        y.pages(0, 1).write(up)
        y.pages(1, 1).write(gate)


def made_in_a_function():
    """A class whose handler calls a tile function of the function around it."""

    @km.tile_function
    def doubled(a):
        return a + a

    class Inside(km.Program):
        @km.handler
        def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
            out = km.Stream(y.pages(0, K), write=True)
            for a in km.Stream(x.pages(0, K)):
                out.push(doubled(a))

    return Inside


class Stepped(km.Program):
    """What Summed is told to write."""

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        acc = km.tile.zeros(km.fp32)
        for a in km.Stream(x.pages(0, K)):
            acc = add_square(a, acc)
        y.pages(0, 1).write(acc)


class RowOfFour(km.Program):
    """What RowOfTwo is told to write."""

    total: km.L1[km.fp32, 1, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        for row in km.Stream(x.tiles[0:1, 0:4], row=4, block=4):
            self.total.write(squares(row))


class PushedRow(km.Program):
    """The other thing RowOfTwo is told to write."""

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        out = km.Stream(y.tiles[0:1, 0:2], write=True, block=2)
        for row in km.Stream(x.tiles[0:1, 0:2], row=2, block=2):
            out.push(over_its_sum(row))


class TwoLoops(km.Program):
    """What TwoFields is told to write."""

    a1: km.L1[km.bf16, K, 1, 32, 32]
    b1: km.L1[km.bf16, K, 1, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.a1.fill(km.Stream(w.tiles[0:K, 0:1]))
        self.b1.fill(km.Stream(w.tiles[0:K, 1:2]))
        up = km.tile.zeros(km.fp32)
        for xb in km.Stream(x.tiles[0:1, 0:K], block=2):
            up += project(xb, self.a1)
        gate = km.tile.zeros(km.fp32)
        for xb in km.Stream(x.tiles[0:1, 0:K], block=2):
            gate += project(xb, self.b1)
        y.pages(0, 1).write(gated(up, gate))


class InClass(km.Program):
    """What the class made in a function is told to write."""

    @km.tile_function
    def doubled(a):
        return a + a

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        out = km.Stream(y.pages(0, K), write=True)
        for a in km.Stream(x.pages(0, K)):
            out.push(self.doubled(a))


CASES = [
    (Summed, "a sum of what a function makes of each tile, step it: acc = f"),
    (RowOfTwo, "row is a row of 2 tiles, and .* a row of more than 2 tiles only"),
    (TwoFields, "adds a product with another field already.*nothing would wait for "),
    (made_in_a_function(), "doubled is a name of the function around Inside.*self.dou"),
]


@pytest.mark.parametrize("cls, said", CASES, ids=[cls.__name__ for cls, _ in CASES])
def test_a_refusal_names_its_cause(cls, said):
    with pytest.raises(Refused, match=said):
        compile_class(cls, {}, tensors())


@pytest.mark.parametrize("cls", [Stepped, RowOfFour, PushedRow, TwoLoops, InClass])
def test_what_it_says_to_write_builds(cls):
    assert "case kHandlerRun" in compute_source(compile_class(cls, {}, tensors()))
