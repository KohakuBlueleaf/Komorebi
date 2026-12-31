"""What a regular thread cannot be: each refusal names the line, the cause and what to
write instead, at the class or at its plan (no card)."""

import re

import pytest
from cut_fixture import line_of
from regular_fixture import plan_of, tensor

import komorebi as km
from komorebi.dsl.threads.regular import make, reader

LOOPS = "total += self.x.tiles[i, k] @ self.w.tiles[k, j]"


def thread_class(*lines, body=LOOPS, turns="range(self.K)", store="i, j", more=""):
    """The source of a class whose thread is the regular form with one part changed."""
    loop = "\n".join(f"            {line}" for line in (lines or (body,)))
    return f"""
import komorebi as km

class Bad(km.Program):
    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor
    {more}

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in {turns}:
{loop}
        self.y.tiles[{store}] = total
"""


REFUSED = {
    "both threads in one read": (
        thread_class(body="total += self.x.tiles[i + j, k] @ self.w.tiles[k, j]"),
        "total +=",
        ("depends on i and j", "leave j out of its index"),
    ),
    "a tile of every row's threads": (
        thread_class(store="i, 0"),
        "self.y.tiles",
        ("leaves out j", "write a tile a thread"),
    ),
    "tiles that are no neighbours": (
        thread_class(store="j, i"),
        "self.y.tiles",
        ("neighbouring tiles", "self.y.tiles[i, j]"),
    ),
    "a loop of its thread's own length": (
        thread_class(turns="range(i + 1)"),
        "for k",
        ("different i", "km.outside"),
    ),
    "a sum of no product": (
        thread_class(body="total += self.x.tiles[i, k]"),
        "total +=",
        ("no sum of a product",),
    ),
    "an end of an index": (
        thread_class(store="i, j", more="").replace("] = total", "] = total * i"),
        "self.y.tiles",
        ("i is an index", "made of tiles"),
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_thread_of_another_form_is_refused_at_its_class(case, tmp_path, monkeypatch):
    text, line, said = REFUSED[case]
    (tmp_path / "bad_thread.py").write_text(text)
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(__import__("sys").modules, "bad_thread", raising=False)
    with pytest.raises(km.KomorebiError) as caught:
        __import__("bad_thread")
    number = next(n for n, each in enumerate(text.split("\n"), 1) if line in each)
    assert f"line {number}" in str(caught.value)
    for part in said:
        assert part in str(caught.value)


class Past(km.Program):
    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i + 1, k] @ self.w.tiles[k, j]  # here
        self.y.tiles[i, j] = total


def test_a_read_past_the_tensor_is_refused_with_its_thread():
    with pytest.raises(km.KomorebiError, match=re.escape("i = 3, k = 0")) as caught:
        plan_of(Past, 2, ((128, 64), (64, 32), (128, 32)))
    assert f"line {line_of(Past, 'here')}" in str(caught.value)
    assert "tile row 4" in str(caught.value) and "km.outside" in str(caught.value)


class Whole(Past):
    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total


class ByRows(Whole):
    def source(self, row: km.Row, k):
        return row, k

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[self.source(i, k)] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total


def test_a_tile_given_to_a_method_of_rows_is_refused():
    class Later(ByRows):
        def source(self, i, k):
            return super().source(i + 1, k)

    with pytest.raises(km.KomorebiError, match="annotate the parameter of source"):
        plan_of(Later, 2, ((128, 64), (64, 32), (96, 32)))


def test_no_room_for_a_thread_and_cores_past_the_threads_are_refused():
    shapes = ((2048, 64), (64, 2048), (2048, 2048))
    assert plan_of(Whole, 2, shapes, cores=(1, 1)).rounds > 1
    with pytest.raises(km.KomorebiError, match="one thread and a step of 1 turn"):
        plan_of(Whole, 2, shapes, room=8000)
    with pytest.raises(km.KomorebiError, match=r"cores=\(13, 1\).*12 x 10 grid"):
        plan_of(Whole, 2, shapes, cores=(13, 1))
    with pytest.raises(km.KomorebiError, match="step=3.*one of 1, 2"):
        plan_of(Whole, 2, shapes, step=3)


def test_a_number_of_cores_is_the_most_a_plan_takes():
    shapes = ((2048, 64), (64, 2048), (2048, 2048))
    columns, rows = plan_of(Whole, 2, shapes, cores=24).shape.cores
    assert columns * rows <= 24


def test_a_plan_keeps_off_the_cores_that_run_no_class():
    shapes = [(320, 320)] * 3
    assert plan_of(Whole, 10, shapes).shape.cores == (10, 10)  # its last core is 117
    columns, rows = plan_of(Whole, 10, shapes, ranks=117).shape.cores
    assert (rows - 1) * 12 + columns <= 117


class Ended(Whole):
    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total * self.w.tiles[0, j]


def test_what_lies_past_a_tensors_edge_is_no_value_of_the_result():
    with pytest.raises(km.KomorebiError, match="leave out the last 4 of x's 100"):
        plan_of(Whole, 3, ((64, 100), (100, 32), (64, 32)))
    with pytest.raises(km.KomorebiError, match="w has 30 columns, and y 32"):
        plan_of(Whole, 2, ((64, 64), (64, 30), (64, 32)))
    with pytest.raises(km.KomorebiError, match=r"(?s)w has 10 rows.*\.row\(\)"):
        plan_of(Ended, 1, ((64, 10), (10, 32), (64, 32)))
    plan_of(Ended, 1, ((10, 10), (10, 32), (10, 32)))


def test_rows_of_matrices_that_end_inside_a_tile_are_refused():
    with pytest.raises(km.KomorebiError, match="matrices of 40 rows each end inside"):
        plan_of(ByRows, 2, ((2, 40, 64), (64, 32), (2, 40, 32)))


def test_a_batch_read_in_its_first_matrix_alone_is_refused():
    with pytest.raises(km.KomorebiError, match="reads 1 of the 2 matrices of w"):
        plan_of(Whole, 1, ((2, 40, 20), (2, 20, 32), (2, 40, 32)))
    with pytest.raises(km.KomorebiError, match="x has 40 rows, and y 50"):
        plan_of(Whole, 1, ((2, 40, 20), (20, 32), (2, 50, 32)))


class Two(km.Program):
    K = km.constant()
    x: km.Tensor
    w: km.Tensor
    r: km.Tensor
    y: km.Tensor
    z: km.Tensor

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[i, k] @ self.w.tiles[k, j]
        r = self.r.tiles[i, j]
        self.y.tiles[i, j] = total + r
        self.z.tiles[i, j] = total


def test_two_results_are_one_line_of_two_writes():
    thread = reader.read(Two, {"K": 2})
    assert [each.tensor for each in thread.writes] == ["y", "z"]
    shapes = ((64, 64), (64, 96), (64, 96), (64, 96), (64, 96))
    plan = plan_of(Two, 2, shapes)
    assert plan.own_rows == plan.shape.block[0]  # y's go out before z's begin
    tensors = dict(zip("xwryz", map(tensor, shapes), strict=True))
    (text,) = make.source(thread, plan, tensors, "HiFi2").values()
    assert "].write(self.end_0(self.total, self.own_0))," in text
    assert "].write(self.total)," in text


def test_results_of_two_shapes_and_one_stored_twice_are_refused():
    shapes = ((64, 64), (64, 96), (64, 96), (64, 96), (60, 96))
    with pytest.raises(km.KomorebiError, match=r"z is \(60, 96\) and y \(64, 96\)"):
        plan_of(Two, 2, shapes)

    with pytest.raises(km.KomorebiError, match="y is stored above already"):

        class Twice(Two):
            @km.thread
            def tile(self, i, j):
                total = km.Held[km.fp32, 32, 32]()
                for k in range(self.K):
                    total += self.x.tiles[i, k] @ self.w.tiles[k, j]
                self.y.tiles[i, j] = total
                self.y.tiles[i, j] = total
