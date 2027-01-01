"""tanh, erf and log in a tile function: each is lowered with its bound printed, and
an error tighter than the bound is refused; and what is refused says what to write."""

import pytest

from komorebi.dsl.tile import trace, unit_program
from komorebi.dsl.tile.ir import F32, KernelIR, PlanError, TensorParam


def stream(fn, operands=1):
    given = [TensorParam(f"x{n}", False, F32) for n in range(operands)]
    y = TensorParam("y", True, F32)
    ir = KernelIR("f", [*given, y], [], {})
    with trace.Tracer(ir):
        *xs, ys = map(trace.TensorProxy, (*given, y))
        for t in trace.grid(trace.num_tiles(xs[0])):
            trace.store(ys.tiles[t], fn(*(trace.load(x.tiles[t]) for x in xs)))
    return unit_program(ir)


@pytest.mark.parametrize("name", ["tanh", "erf", "log"])
def test_function_lowered_with_its_bound(name):
    unit = stream(getattr(trace, name))
    done = {p.name: p.done for p in unit.passes}
    assert done["templates"][0].startswith(f"{name} (line")
    assert "accurate, relative error" in done["templates"][0]


def test_error_tighter_than_the_bound_is_refused():
    with pytest.raises(PlanError, match="no template meets"):
        stream(lambda x: trace.log(x, error=1e-9))


BESIDE_TANH = {
    "a product's end": (3, lambda t, r, s: r + trace.tanh(t) * s),
    "GELU": (1, lambda x: 0.5 * x * (1 + trace.tanh(0.8 * (x + 0.04 * x * x * x)))),
    "a gate": (2, lambda a, b: trace.sigmoid(b) * trace.tanh(a)),
    "two": (2, lambda a, b: trace.tanh(0.5 * a) * trace.tanh(0.25 * b)),
    "four operands": (
        4,
        lambda a, b, c, d: a + b * trace.tanh(c) + d * trace.sigmoid(c),
    ),
}


@pytest.mark.parametrize("name", BESIDE_TANH)
def test_tanh_beside_other_values_fits_the_registers(name):
    operands, fn = BESIDE_TANH[name]
    stream(fn, operands)


class Torch:
    """What torch does with an argument that is no tensor of its own."""

    @staticmethod
    def tanh(x):
        return type(x).__torch_function__(Torch.tanh, (), (x,))


@pytest.mark.parametrize(
    "fn, way",
    [
        (Torch.tanh, r"write km.tanh\(x\)"),
        (lambda x: x.tanh(), r"write km.tanh\(x\)"),
        (lambda x: x**0.5, r"write km.sqrt\(x\)"),
        (lambda x: x * float(x), r"write km.exp\(x\) and its like"),
        (lambda x: trace.reduce_sum(x, exact=True).col(), "a stream of rows"),
    ],
)
def test_what_is_not_of_a_tile_function_is_told_what_to_write(fn, way):
    with pytest.raises(PlanError, match=way):
        stream(fn)
