"""A field filled under an if (no card): freed under the same if, so that a core that
skips it frees nothing; a handler that cannot be so is refused, with its lines."""

import pytest
from broadcast_product_fixture import project, tensors

import komorebi as km
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compiler import compile_class
from komorebi.dsl.program import compute_source, movement_source

K, N = 8, 4


class Under(km.Program):
    """The fill, its products and nothing after them, on some cores alone."""

    held: km.L1[km.bf16, K, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        if self.rank < 5:
            self.held.fill(km.Stream(w.tiles[0:K, 0:N]))
            for i in range(2):
                acc = km.tile.zeros(km.fp32, N)
                for xb in km.Stream(x.tiles[i : i + 1, 0:K], block=2):
                    acc += project(xb, self.held)
                y.pages(i * N, N).write(acc)


class Always(km.Program):
    """The same fill with no if around it: freed at the handler's end, as before."""

    held: km.L1[km.bf16, K, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        self.held.fill(km.Stream(w.tiles[0:K, 0:N]))
        if self.rank < 5:
            acc = km.tile.zeros(km.fp32, N)
            for xb in km.Stream(x.tiles[0:1, 0:K], block=2):
                acc += project(xb, self.held)
            y.pages(0, N).write(acc)
        again = km.tile.zeros(km.fp32, N)
        for xb in km.Stream(x.tiles[1:2, 0:K], block=2):
            again += project(xb, self.held)
        y.pages(N, N).write(again)


class After(km.Program):
    """Filled under the if, taken after it by every core."""

    held: km.L1[km.bf16, K, N, 32, 32]

    @km.handler
    def run(self, x: km.Tensor, w: km.Tensor, wt: km.Tensor, y: km.Tensor):
        if self.rank < 5:
            self.held.fill(km.Stream(w.tiles[0:K, 0:N]))
        acc = km.tile.zeros(km.fp32, N)
        for xb in km.Stream(x.tiles[0:1, 0:K], block=2):
            acc += project(xb, self.held)
        y.pages(0, N).write(acc)


def case_of(source):
    return source[source.index("case kHandlerRun") :]


def depth(text, at):
    """How many braces are open at `at`."""
    return text.count("{", 0, at) - text.count("}", 0, at)


def test_a_field_filled_under_an_if_is_freed_under_it():
    compiled = compile_class(Under, {}, tensors())
    compute, movement = case_of(compute_source(compiled)), movement_source(compiled)
    pop, test = "cb_pop_front(kFieldHeld, kFieldHeldPages)", "if (km_rank < 5) {"
    assert compute.count(pop) == 1 and movement.count(test) == 1
    assert depth(compute, compute.index(pop)) == depth(compute, compute.index(test)) + 1
    assert compute.index(pop) > compute.rindex("matmul_block(")


def test_a_field_filled_by_all_is_waited_for_by_all():
    """The first product stands under an if, and the second waits for itself."""
    compute = case_of(compute_source(compile_class(Always, {}, tensors())))
    assert compute.count("compute.wait_front(kFieldHeld,") == 2
    pop, test = "cb_pop_front(kFieldHeld, kFieldHeldPages)", "if (km_rank < 5) {"
    assert compute.count(pop) == 1
    assert depth(compute, compute.index(pop)) == depth(compute, compute.index(test))


def test_a_field_taken_where_it_may_not_be_filled_is_refused():
    with pytest.raises(Refused, match=r"self.held is filled under an if \(line \d+\)"):
        compile_class(After, {}, tensors())
