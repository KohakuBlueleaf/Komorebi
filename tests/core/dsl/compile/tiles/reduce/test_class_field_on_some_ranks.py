"""A field compute writes, on the ranks an if picks (no card): freed at the handler's
end only where it was written, and refused where a line takes it unwritten."""

import ast
from types import SimpleNamespace

import pytest

import komorebi as km
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.checks.balance import written
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source

WIDE = 4


@km.tile_function
def squares(row):
    return km.reduce_sum(row * row, exact=True).col()


@km.tile_function
def scaled(x, total):
    return x * total.col()


class Teams(km.Program):
    """Teams of two cores add a row's squares up; the ranks past the last team rest."""

    total: km.L1[km.fp32, 1, 32, 32]

    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor, rows: int):
        left = self.rank % 2 * WIDE
        if self.rank < 2 * rows:
            for r in range(self.rank // 2, min(self.rank // 2 + 1, rows)):
                mine = x.tiles[r : r + 1, left : left + WIDE]
                for row in km.Stream(mine, block=WIDE, row=WIDE):
                    self.total.write(squares(row))
                km.all_reduce(self.total, group=2)
                out = km.Stream(y.tiles[r : r + 1, left : left + WIDE], write=True)
                for a in km.Stream(x.tiles[r : r + 1, left : left + WIDE]):
                    out.push(scaled(a, self.total))


class Unwritten(km.Program):
    """The sum over the group taken by the ranks that wrote nothing as well."""

    total: km.L1[km.fp32, 1, 32, 32]

    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor, rows: int):
        r = self.rank
        if r < rows:
            for row in km.Stream(x.tiles[r : r + 1, 0:WIDE], block=WIDE, row=WIDE):
                self.total.write(squares(row))
        km.all_reduce(self.total, group=2)
        out = km.Stream(y.tiles[r : r + 1, 0:WIDE], write=True)
        for a in km.Stream(x.tiles[r : r + 1, 0:WIDE]):
            out.push(scaled(a, self.total))


def tensors():
    x = Tensor(
        SimpleNamespace(page_size=lambda: 2048), (256, 64 * WIDE), "bfloat16", "tile"
    )
    return {"x": x, "y": x}


def test_a_field_written_on_some_ranks_is_freed_there():
    source = compute_source(compile_class(Teams, {}, tensors()))
    end = source.rindex("if (km_packed_total) {")
    assert "cb_pop_front(kFieldTotal, kFieldTotalPages);" in source[end:]


def test_a_sum_over_ranks_that_wrote_nothing_is_refused():
    said = r"all_reduce.*self\.total is taken here also by a core that did not write it"
    with pytest.raises(Refused, match=said):
        compile_class(Unwritten, {}, tensors())


WRITE, TAKE = "self.t.write(a)", "km.all_reduce(self.t)"
PATHS = {
    "one after the other": ([WRITE, TAKE], None),
    "a loop runs a turn": (["for r in x:", f"    {WRITE}", TAKE], None),
    "one side of an if": (["if r:", f"    {WRITE}", TAKE], 3),
    "both sides": (["if r:", f"    {WRITE}", "else:", f"    {WRITE}", TAKE], None),
    "the other side": (["if r:", f"    {WRITE}", "else:", f"    {TAKE}"], 4),
    "a turn's own if": (["for r in x:", "    if r:", f"        {WRITE}",
                         f"    {TAKE}"], 4),
    "the turn before's": (["for r in x:", "    if r:", f"        {TAKE}",
                           f"    {WRITE}"], None),
    "a write that takes": (["if r:", f"    {WRITE}", "self.t.write(f(self.t))"], 3),
}  # fmt: skip


@pytest.mark.parametrize("name", PATHS)
def test_each_take_follows_a_write_on_every_path(name):
    lines, line = PATHS[name]
    taken = written(ast.parse("\n".join(lines)).body, "t")[1]
    assert getattr(taken, "lineno", None) == line
