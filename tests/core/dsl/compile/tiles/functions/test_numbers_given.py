"""Numbers given to a tile function (no card): a literal, a constant of the class or
arithmetic of them is an immediate of its code; the tiles alone are its operands."""

import importlib
import sys
from types import SimpleNamespace

import pytest

import komorebi as km
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source
from komorebi.dsl.tile.emit import emit

HALF = 0.5


@km.tile_function
def scaled(x, by, plus=0.0):
    return x * by + plus


@km.tile_function
def halved(x):
    return x * 0.5


class Mean(km.Program):
    """A row over the root of its mean square, the row's width a constant."""

    WIDE = km.constant(4)

    @km.tile_function
    def norm(row, columns, eps=1e-6):
        mean = km.reduce_sum(row * row, exact=True) * (1 / columns)
        return row * km.rsqrt(mean + eps).col()

    @km.handler
    def rows(self, x: km.Tensor, y: km.Tensor):
        out = km.Stream(y.tiles[0:1, 0 : self.WIDE], write=True, block=self.WIDE)
        tiles = x.tiles[0:1, 0 : self.WIDE]
        for row in km.Stream(tiles, block=self.WIDE, row=self.WIDE):
            out.push(self.norm(row, 32 * self.WIDE))


def of(call, word="int"):
    """A class whose handler pushes `call` of the stream's tile x."""
    return f"""
class Made(km.Program):
    N = km.constant(3)

    @km.handler
    def run(self, a: km.Tensor, y: km.Tensor, n: {word}):
        out = km.Stream(y.tiles[0:1, 0:4], write=True)
        for x in km.Stream(a.tiles[0:1, 0:4]):
            out.push({call})
"""


def built(cls, constants=None, names=("x", "y")):
    pages = SimpleNamespace(page_size=lambda: 2048)
    tensor = Tensor(pages, (32, 32 * 8), "bfloat16", "tile")
    given = dict.fromkeys(names, tensor)
    return compile_class(cls, {}, given, constants=constants)


def made(tmp_path, monkeypatch, call, word="int"):
    """What `call` compiles to, its class written to a module of its own."""
    path = tmp_path / "module_of_numbers.py"
    path.write_text(
        f"import komorebi as km\nfrom {__name__} import HALF, scaled, halved\n"
        + of(call, word)
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module(path.stem)
    try:
        return built(module.Made, {"N": 3}, names=("a", "y"))
    finally:
        sys.modules.pop(path.stem)


def code(compiled, name):
    """The C++ of a tile function."""
    return emit(compiled.units[name][1])


def test_a_number_of_the_shape_is_in_the_code_and_no_operand():
    four, eight = built(Mean, {"WIDE": 4}), built(Mean, {"WIDE": 8})
    for compiled in (four, eight):
        source = compute_source(compiled)
        assert "norm_init()" in source and "_bits" not in source
    assert code(four, "norm") != code(eight, "norm")
    with pytest.raises(Refused, match="WIDE is a symbol the build solves"):
        built(Mean)


@pytest.mark.parametrize(
    "call",
    [
        "scaled(x, 1.5)",
        "scaled(x, by=self.N / 2)",
        "scaled(x, HALF * self.N, plus=0)",
        "scaled(x, -(-self.N) * 0.5, 0.0)",
    ],
)
def test_each_way_to_give_a_number_is_the_same_code(tmp_path, monkeypatch, call):
    first = made(tmp_path, monkeypatch, "scaled(x, 1.5, 0.0)")
    other = made(tmp_path, monkeypatch, call)
    assert code(other, "scaled") == code(first, "scaled")


def test_a_word_of_the_command_is_no_number(tmp_path, monkeypatch):
    with pytest.raises(Refused, match="annotate it `n: float`"):
        made(tmp_path, monkeypatch, "scaled(x, n)")
    compiled = made(tmp_path, monkeypatch, "scaled(x, n)", "float")
    assert "scaled(" in compute_source(compiled) and "n)" in compute_source(compiled)


def test_a_call_of_numbers_alone_and_a_division_by_zero_are_refused(
    tmp_path, monkeypatch
):
    with pytest.raises(Refused, match="takes the tiles of the loop's streams"):
        made(tmp_path, monkeypatch, "halved(2.0)")
    with pytest.raises(Refused, match="division by zero"):
        made(tmp_path, monkeypatch, "scaled(x, 1 / (self.N - 3))")
