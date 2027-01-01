"""km.row_sum and its like in a class: refused, with the way a class reads a row."""

import pytest
from class_lines_fixture import Pages

import komorebi as km
from komorebi.device.tensor import Tensor
from komorebi.dsl.compiler import compile_class
from komorebi.errors import KomorebiError


@pytest.mark.parametrize("name", ["row_sum", "row_mean", "row_max", "row_min"])
def test_a_class_reads_its_rows_itself(name):
    of = getattr(km, name)

    class Centred(km.Program):
        @km.tile_function
        def centred(x):
            return x - of(x)

        @km.handler
        def run(self, x: km.Tensor, y: km.Tensor):
            out = km.Stream(y.pages(0, 4), write=True, block=4)
            for a in km.Stream(x.pages(0, 4), block=4):
                out.push(self.centred(a))

    x, y = (Tensor(Pages(4096), (32, 128), "float32", "tile") for _ in range(2))
    with pytest.raises(KomorebiError, match=rf"{name} is of a formula") as refusal:
        compile_class(Centred, {}, {"x": x, "y": y})
    assert "km.reduce_sum(row, exact=True).col()" in str(refusal.value)
