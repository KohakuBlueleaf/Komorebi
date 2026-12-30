"""Pinned threads of tiles on the host: no two values a core holds at once share a slot,
and what the threads would do wrong is refused before a core runs (no card)."""

import re

import pytest

import komorebi as km
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.pinned.order import order
from komorebi.dsl.threads.pinned.place import Placed, root
from komorebi.dsl.threads.pinned.record import Value, record, recording
from komorebi.dsl.threads.pinned.source import Source


def lists_of(cls, starts, ranks, *args):
    owner = Owner(cls)
    threads = cut_owner(owner)
    with recording():
        steps = {
            (name, number): record(owner, threads[name], number, args)
            for name, count in starts.items()
            for number in range(count)
        }
    return order(owner, steps, lambda thread: thread[1] % ranks)


class Tree(km.Program):
    paint: km.Everywhere[km.Tiles[2], 16]
    out: km.Home[km.Tiles[2], 16]

    @km.thread
    def add(self, j: km.u32, n: km.u32):
        part = km.tile.zeros(km.fp32, 2)
        part += self.paint[j]
        step = 1
        while step < n:
            if j & step:
                km.send(self.add[j - step], part)
                return
            if j + step < n:
                part += km.wait(self.add[j + step])
            step *= 2
        km.emit(self.out[0], part)


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("ranks", [1, 3, 16])
def test_values_held_at_once_share_no_slot(ranks, direct):
    lists = lists_of(Tree, {"add": 16}, ranks, 16)
    dtypes = {"paint": "float32", "out": "float32"}
    placed = Placed(lists, lambda thread: thread[1] % ranks, dtypes, direct)
    assert placed.sent == sum((j - (j & -j)) % ranks != j % ranks for j in range(1, 16))
    for rank, steps in lists.items():
        core, lives = placed.cores[rank], {}
        for at, (thread, step) in enumerate(steps):
            if step.kind == "wait" and placed.across(thread, step):
                lives[id(step.out)] = [0, at, step.out.count]  # it may land at once
            elif step.kind not in ("send", "emit", "wait"):
                lives[id(step.out)] = [at, at, step.out.count]
            for value in step.takes:
                if isinstance(value, Value):
                    left = direct and step.kind in ("send", "emit")
                    life = lives[id(root(value))]
                    life[1] = max(life[1], len(steps) if left else at)
        held = [(core.slots[key], *life) for key, life in lives.items()]
        for n, (slot, first, last, count) in enumerate(held):
            for other, start, end, tiles in held[:n]:
                together = first < end and start < last
                apart = slot + count <= other or other + tiles <= slot
                assert apart or not together


@km.tile_function
def shaded(a, b):
    return a * b + a


class Shades(km.Program):
    paint: km.Everywhere[km.Tiles[1], 4]
    shade: km.Everywhere[km.Tiles[1], 4]
    out: km.Home[km.Tiles[1], 4]

    @km.thread
    def one(self, t: km.u32):
        part = shaded(self.paint[t], self.shade[t])
        km.emit(self.out[t], shaded(part, self.shade[t]))


@pytest.mark.parametrize("shade, sets", [("bfloat16", 2), ("float32", 0)])
def test_a_tile_function_s_operands_are_each_read_in_their_own_format(shade, sets):
    dtypes = {"paint": "float32", "shade": shade, "out": "float32"}
    lists = lists_of(Shades, {"one": 4}, 2)
    placed = Placed(lists, lambda thread: thread[1] % 2, dtypes)
    source = Source(Owner(Shades), placed, list(dtypes), 8, "shades.py")
    text = source.files["compute.hpp"]
    again = r"reconfig_data_format_srca\(kFieldRing1\);\s*copy_init\(kFieldRing1\);\s*"
    assert len(re.findall(again + r"copy_tile\(kFieldRing1", text)) == sets


class Lonely(km.Program):
    out: km.Home[km.Tiles[1], 4]

    @km.thread
    def gives(self, t: km.u32):
        km.send(self.takes[t + 1], km.tile.zeros(km.fp32))

    @km.thread
    def takes(self, t: km.u32):
        shade: km.Tiles[1] = km.wait(self.gives[t])
        km.emit(self.out[t], shade)


class Decides(km.Program):
    seen: km.Everywhere[km.Tiles[1], 4]
    out: km.Home[km.Tiles[1], 4]

    @km.thread
    def looks(self, t: km.u32):
        shade = self.seen[t] * 2.0
        if shade > 1.0:
            km.emit(self.out[t], shade)

    @km.thread
    def past(self, t: km.u32):
        km.emit(self.out[t], self.seen[t + 1])


REFUSED = [
    (Lonely, {"gives": 2, "takes": 2}, km.ProgramError, "would wait for a value"),
    (Lonely, {"takes": 1}, km.ProgramError, "a thread that was not started"),
    (Lonely, {"gives": 1}, km.ProgramError, "never wait for them"),
    (Decides, {"looks": 1}, km.ProgramError, "km.where(a > b, x, y)"),
    (Decides, {"past": 4}, IndexError, "index 4 of 4"),
]


@pytest.mark.parametrize("cls, starts, error, said", REFUSED)
def test_what_would_go_wrong_is_refused_with_its_line(cls, starts, error, said):
    with pytest.raises(error, match=re.escape(said)) as refused:
        lists_of(cls, starts, 2)
    assert re.search(r"line \d+", str(refused.value))
