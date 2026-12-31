"""`(y.tiles[..].write(f(self.h, self.g)), z.tiles[..].write(self.h))` (no card): the
writes of one line one after another, a field of sums that several take waited for once
and freed after the last of them; a write of anything but sums is refused there."""

import pytest

import komorebi as km
from komorebi import formats
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.front.nodes import prune, render


class Pages:
    """A DRAM buffer as a tensor needs it: page size, pages, address."""

    def __init__(self, page_size):
        self.page_size, self.num_pages, self.address = page_size, 64, 0x1000

    def accessor_args(self):
        return [2, self.page_size]


def compute_of(cls):
    """The compute kernel's text of the class's handler."""
    page = formats.tile_bytes("bfloat16")
    tensors = {n: Tensor(Pages(page), (64, 1024), "bfloat16", "tile") for n in "xwyz"}
    compiled = compile_class(cls, {}, tensors)
    return "\n".join(render(prune(compiled.compute["up"]), 0))


@km.tile_function
def project(x, w):
    return x @ w


@km.tile_function
def both(h, g):
    return h * g


class Shared(km.Program):
    h: km.L1[km.fp32, 1, 4, 32, 32]
    g: km.L1[km.fp32, 1, 4, 32, 32]

    @km.handler
    def up(self, x: km.Tensor, w: km.Tensor, y: km.Tensor, z: km.Tensor):
        for xb, wb in zip(
            km.Stream(x.tiles[0:1, 0:8], block=2),
            km.Stream(w.tiles[0:8, 0:4], block=8),
        ):
            self.h += project(xb, wb)
            self.g += project(xb, wb)
        (
            y.tiles[0:1, 0:4].write(both(self.h, self.g)),
            z.tiles[0:1, 0:4].write(self.h),
        )


class OfTiles(km.Program):
    h: km.L1[km.fp32, 1, 4, 32, 32]

    @km.handler
    def up(self, x: km.Tensor, w: km.Tensor, y: km.Tensor, z: km.Tensor):
        acc = km.tile.zeros(km.fp32)
        for xb, wb in zip(
            km.Stream(x.tiles[0:1, 0:8], block=2),
            km.Stream(w.tiles[0:8, 0:4], block=8),
        ):
            self.h += project(xb, wb)
        (
            y.tiles[0:1, 0:4].write(self.h),
            z.tiles[0:1, 0:1].write(acc),
        )


def test_a_field_two_writes_take_is_freed_after_the_last():
    text = compute_of(Shared)
    first = text.index("both of the fields' sums")
    second = text.index("self.h's sums, packed again")
    freed = "cb_pop_front(kFieldH, kFieldHPages);"
    assert text.count(freed) == 1 and text.index(freed) > second > first
    other = "cb_pop_front(kFieldG, kFieldGPages);"
    assert text.count(other) == 1 and first < text.index(other) < second
    assert text.count("cb_push_back(kFieldH, kFieldHPages);") == 1


def test_a_write_of_no_sums_among_several_is_refused():
    with pytest.raises(Refused, match="writes of one line take fields of sums each"):
        compute_of(OfTiles)
