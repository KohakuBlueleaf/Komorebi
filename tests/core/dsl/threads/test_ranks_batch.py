"""A batch method on the host: its rows from the generated C++, its products and tile
functions in numpy, with the refusals a card's make gives (no card)."""

import shutil

import numpy as np
import pytest
from ranks_fixture import on_ranks

import komorebi as km

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
N, INPUTS, HIDDEN = 40, 33, 300  # of a tile, of the 8 tiles DST holds: over the edge


@km.tile_function(fidelity="HiFi4")
def layer(x, w, b):
    return x @ w + b


@km.tile_function(fidelity="HiFi4")
def last(x, w):
    return x @ w


@km.tile_function
def bent(x):
    return km.where(x > 4.0, 0.5 * x, km.relu(x))


@km.tile_function
def lifted(x):
    return abs(x - 1.0)


@km.tile_function
def summed(x):
    return x - km.reduce_sum(x, exact=True).col()


class Net(km.Program):
    x: km.Home[km.Floats[INPUTS], N]
    y: km.Home[km.Floats[3], N]
    w: km.Copies[km.bf16, INPUTS, HIDDEN]
    b: km.Copies[km.bf16, HIDDEN]
    v: km.Copies[km.bfp8_b, HIDDEN, 3]

    @km.batch(32)
    def net(self, x: km.Floats[INPUTS]) -> km.Floats[3]:
        hidden = lifted(bent(layer(km.rows(x), self.w, self.b)))
        return last(hidden, self.v)

    @km.thread
    def asks(self, i: km.u32):
        km.go(self.x[i])
        y: km.Floats[3] = km.ask(self.net[i], self.x[i])
        km.emit(self.y[i], y)


class Sums(Net):
    @km.batch(32)
    def net(self, x: km.Floats[INPUTS]) -> km.Floats[3]:
        return summed(last(layer(km.rows(x), self.w, self.b), self.v))


def given():
    """States of small whole numbers, which no format rounds."""
    rng = np.random.default_rng(3)
    w = rng.integers(-1, 2, (INPUTS, HIDDEN)) * (rng.random((INPUTS, HIDDEN)) < 0.2)
    return {
        "x": rng.integers(-3, 4, (N, INPUTS)).astype(np.float32),
        "w": w,
        "b": rng.integers(-3, 4, HIDDEN),
        "v": rng.integers(-1, 2, (HIDDEN, 3)),
    }


@pytest.mark.parametrize("options", [{}, {"ranks": 5, "place": {"net": range(2)}}])
def test_answers_are_numpys(options):
    states = given()
    sums = states["x"] @ states["w"] + states["b"]
    hidden = abs(np.where(sums > 4, sums / 2, np.maximum(sums, 0)) - 1)
    found = on_ranks(Net, "asks", N, **options, **states)
    assert np.array_equal(found["y"], hidden @ states["v"])


def test_a_tile_function_no_card_takes_is_refused():
    with pytest.raises(km.ProgramError) as refusal:
        Sums.on_host(**given())
    text = str(refusal.value)
    assert "Sums.net, line " in text and "the tile function summed" in text
    assert "work that part out in the thread, from the answer" in text
