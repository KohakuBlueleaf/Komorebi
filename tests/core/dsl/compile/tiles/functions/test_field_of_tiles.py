"""A field of several tiles in a call on a stream's tiles (no card): walked with a
rectangle as wide as it, tile c with column c; refused where the lines do not say
which of its tiles goes with a tile of the stream."""

import pytest
from broadcast_product_fixture import tensors

import komorebi as km
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source

N = 4


@km.tile_function
def scaled(x, w):
    return x * w.row()


@km.tile_function
def shifted(x, w):
    return x + w.col()


class Walked(km.Program):
    held: km.L1[km.bf16, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:1, 0:N]))
        out = km.Stream(y.tiles[0:2, 0:N], write=True, block=N)
        for a in km.Stream(x.tiles[0:2, 0:N], block=N):
            out.push(scaled(a, self.held))


class OneRow(km.Program):
    """A row a core: its tiles lie one behind the other, a rectangle all the same."""

    held: km.L1[km.bf16, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:1, 0:N]))
        out = km.Stream(y.tiles[self.rank : self.rank + 1, 0:N], write=True, block=4)
        for a in km.Stream(x.tiles[self.rank : self.rank + 1, 0:N], block=4):
            out.push(scaled(a, self.held))


class One(km.Program):
    """A field of one tile, for any stream: held, as before."""

    held: km.L1[km.bf16, 1, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:1, 0:1]))
        out = km.Stream(y.pages(0, N), write=True, block=2)
        for a in km.Stream(x.pages(0, N), block=2):
            out.push(scaled(a, self.held))


class Pages(km.Program):
    held: km.L1[km.bf16, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:1, 0:N]))
        out = km.Stream(y.pages(0, N), write=True, block=2)
        for a in km.Stream(x.pages(0, N), block=2):
            out.push(scaled(a, self.held))


class Column(km.Program):
    held: km.L1[km.bf16, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:1, 0:N]))
        out = km.Stream(y.tiles[0:2, 0:N], write=True, block=N)
        for a in km.Stream(x.tiles[0:2, 0:N], block=N):
            out.push(shifted(a, self.held))


@pytest.mark.parametrize("cls", [Walked, OneRow])
def test_a_field_as_wide_as_the_rectangle_is_walked_with_it(cls):
    compute = compute_source(compile_class(cls, {}, tensors()))
    index = "(km_block0 * kRead0Block + km_tile0 + km_slot0) % 4"
    assert f"unary_bcast<BroadcastType::ROW>(kFieldHeld, {index}," in compute
    assert "km_held0" not in compute  # not kept: another tile each call


def test_a_field_of_one_tile_is_held():
    compute = compute_source(compile_class(One, {}, tensors()))
    assert "unary_bcast<BroadcastType::ROW>(kFieldHeld, 0, 1)" in compute
    assert "km_held0 < 2" in compute


@pytest.mark.parametrize("cls", [Pages, Column])
def test_a_field_that_goes_with_no_column_is_refused(cls):
    said = "self.held is 4 tiles, and the lines do not say which of them goes with"
    with pytest.raises(Refused, match=said) as error:
        compile_class(cls, {}, tensors())
    assert "t.tiles[r0:r1, 0:4]" in str(error.value)
