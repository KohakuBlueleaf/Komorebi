"""The cut of a thread: what is live over each stop, through loops, branches and names
set again; which threads are pinned (no card)."""

import importlib
from pathlib import Path

import pytest
from cut_fixture import cuts, line_of

import komorebi as km
from komorebi.dsl.threads.cut import cut_class

EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "35_threads"


class State:
    count: km.u32
    seen: km.Words[10]

    def next(self) -> km.u32:
        self.count += 1
        return self.count


class Straight(km.Program):
    a: km.Home[km.u32, 8]
    b: km.Home[km.Words[3], 8]

    @km.thread
    def t(self, i: km.u32, unused: km.u32):
        first: km.u32 = i + 1
        dead = i * 2
        km.go(self.a[first])
        found: km.u32 = self.a[first]
        km.go(self.b[found])
        row: km.Words[3] = self.b[found]
        km.go(self.a[i])
        self.a[i] = row[0] + dead * 0


def test_what_a_later_line_reads_travels_and_nothing_else():
    assert cuts(Straight) == [
        ("go", "self.a[first]", {"i": 4, "first": 4, "dead": 4}),
        ("go", "self.b[found]", {"i": 4, "dead": 4, "found": 4}),
        ("go", "self.a[i]", {"i": 4, "dead": 4, "row": 12}),
    ]


class Redefined(km.Program):
    a: km.Home[km.u32, 8]

    @km.thread
    def t(self, i: km.u32):
        value = i + 5
        km.go(self.a[value])
        value: km.u32 = self.a[value]
        km.go(self.a[i])
        value = 3
        self.a[i] = value


def test_a_name_set_again_before_it_is_read_does_not_travel():
    first, second = cuts(Redefined)
    assert first[2] == {"i": 4, "value": 4}
    assert second[2] == {"i": 4}


class Loops(km.Program):
    a: km.Home[km.u32, 8]

    @km.thread
    def t(self, i: km.u32, n: km.u32):
        total = 0
        for turn in range(n):
            for _ in range(2, n + 1):
                km.go(self.a[turn])
                total += self.a[turn]
        n = 4
        for k in range(n):
            km.go(self.a[k])
            self.a[k] = total
            n = 2
        for _ in range(3):
            km.go(self.a[i])


def test_a_loop_carries_its_turn_and_an_end_its_body_may_change():
    inner = line_of(Loops, "range(2, n + 1)")
    middle = line_of(Loops, "for k in")
    last = line_of(Loops, "range(3)")
    nested, second, third = cuts(Loops)
    assert nested[2] == {
        "i": 4,
        "n": 4,
        "total": 4,
        "turn": 4,
        f"the loop's turn (line {inner})": 4,
        f"the loop's end (line {inner})": 4,
    }
    assert second[2] == {
        "i": 4,
        "total": 4,
        "k": 4,
        f"the loop's end (line {middle})": 4,
    }
    assert third[2] == {"i": 4, f"the loop's turn (line {last})": 4}


class Ways(km.Program):
    a: km.Home[km.u32, 8]

    @km.thread
    def t(self, i: km.u32, n: km.u32):
        left, scale = i + 1, 2.5
        while i < n:
            if i & 1:
                km.go(self.a[i])
                self.a[i] = left
                return
            only = i * 3
            km.go(self.a[n])
            self.a[n] = only
            i += 2
        km.emit(self.a[left], int(scale))


def test_each_branch_keeps_what_its_ways_on_read():
    ended, on, _ = cuts(Ways)
    assert ended[2] == {"i": 4, "left": 4}  # it returns after its line
    assert on[2] == {"i": 4, "left": 4, "scale": 4, "only": 4}  # n: on every core


class Leaves(km.Program):
    a: km.Home[km.u32, 8]

    @km.thread
    def t(self, i: km.u32, n: km.u32):
        best, step = i, 1
        while True:
            km.go(self.a[i])
            if self.a[i] > n:
                break
            if self.a[i] == 0:
                i += step
                continue
            best = i
            i += 1
        km.go(self.a[best])
        self.a[best] = 1


def test_break_and_continue_lead_where_python_goes():
    around, after = cuts(Leaves)
    assert around[2] == {"i": 4, "best": 4, "step": 4}
    assert after[2] == {"best": 4}


class Stays(km.Program):
    a: km.Home[km.u32, 8]

    def f(self, x: km.u32, y: km.u32) -> km.u32:
        return x + y

    @km.thread
    def t(self, i: km.u32):
        held: km.Held[State] = State()
        km.go(self.a[i])
        row = self.a[i]
        value: km.u32 = km.ask(self.f[i], held.next(), 2)
        held.count = value
        self.a[i] = held.count + row


def test_a_held_object_stays_over_an_answer_and_not_over_a_go():
    with pytest.raises(km.ProgramError, match=r"held \(km.Held\[State\], 44 B"):
        cuts(Stays)  # and not over the go
    first, second, _ = cuts(Asks)
    assert first[2] == {"i": 4, "held": 44}
    assert second[2] == {"i": 4, "held": 44, "value": 4}


class Asks(km.Program):
    a: km.Home[km.u32, 8]

    def f(self, x: km.u32, y: km.u32) -> km.u32:
        return x + y

    @km.thread
    def t(self, i: km.u32):
        held: km.Held[State] = State()
        value: km.u32 = km.ask(self.f[i], held.next(), 2)
        value += km.ask(self.f[i], held.next(), value)
        km.emit(self.a[i], held.count + value)


class Carry(km.Program):
    left: km.Home[km.u32, 64] = km.home(merge=km.add)
    log: km.Home[km.u32, 64] = km.home(merge=km.store)

    def f(self, x: km.u32) -> km.u32:
        return x + 1

    @km.thread
    def t(self, i: km.u32):
        km.go(self.left[i])
        old = self.left[i]
        self.left[i] = old - 1
        answer: km.u32 = km.ask(self.f[i], old)
        km.emit(self.log[i], old + answer)

    @km.thread
    def over_a_go(self, i: km.u32):
        km.go(self.left[i])
        old = self.left[i]
        km.go(self.log[i])
        self.log[i] = old


def test_a_word_read_from_a_home_is_its_value():
    _, asked, _ = cuts(Carry)
    assert asked[2] == {"i": 4, "old": 4}
    assert cut_class(Carry)["t"].locals["old"].place == ""
    assert "view" not in Carry.report()
    assert cuts(Carry, "over_a_go")[1][2] == {"i": 4, "old": 4}


class Views(km.Program):
    a: km.Home[km.Words[4], 8]
    b: km.Home[km.u32, 8]

    def f(self, x: km.u32) -> km.u32:
        return x

    @km.thread
    def t(self, i: km.u32):
        at = i + 1
        km.go(self.a[at])
        row = self.a[at]
        at = 0
        value: km.u32 = km.ask(self.f[i], at)
        row[1] += value
        found = row[0] + value
        km.go(self.b[i])
        self.b[i] = found


def test_a_view_stays_as_its_index_and_the_report_says_it_is_read_again():
    _, asked, gone = cuts(Views)
    assert asked[2] == {"i": 4, "row": 4}
    assert gone[2] == {"i": 4, "found": 4}
    ask = next(line for line in Views.report().splitlines() if " ask " in line)
    assert "row 4 (a view: self.a[at] is read again after)" in ask


class Swapped(km.Program):
    a: km.Home[km.Words[4], 8]

    def f(self, x: km.u32) -> km.u32:
        return x

    @km.thread
    def t(self, i: km.u32):
        km.go(self.a[i])
        one, two = self.a[i], self.a[i]
        one, two = two, one
        mine, other = km.Words[2](1, 2), km.Words[2](3, 4)
        mine, other = other, mine
        value: km.u32 = km.ask(self.f[i], mine[0])
        self.a[i][0] = one[0] + two[1] + mine[0] + other[1] + value


def test_views_of_one_state_and_arrays_nobody_sets_may_change_names():
    _, asked = cuts(Swapped)
    assert asked[2] == {"i": 4, "one": 4, "two": 4, "mine": 8, "other": 8}


class Tree(km.Program):
    y: km.Home[km.Tiles[2], 1]

    @km.thread
    def t(self, j: km.u32, n: km.u32):
        part = km.tile.zeros(km.fp32, 2)
        step = 1
        while step < n:
            if j & step:
                km.send(self.t[j - step], part)
                return
            if j + step < n:
                part += km.wait(self.t[j + step])
            step *= 2
        km.emit(self.y[0], part)


def test_a_tree_of_waits_is_pinned():
    thread = cut_class(Tree)["t"]
    assert thread.why_moving == ""
    assert cuts(Tree) == [
        ("send", "self.t[j - step]", {}),
        ("wait", "self.t[j + step]", {"j": 4, "part": 8192, "step": 4}),
        ("emit", "self.y[0]", {}),
    ]


class Received(km.Program):
    @km.thread
    def t(self, j: km.u32):
        other: km.u32 = km.wait(self.t[j + 1])
        km.send(self.t[other], j)


class Decided(km.Program):
    a: km.Everywhere[km.u32, 8]

    @km.thread
    def t(self, j: km.u32):
        if self.a[j] > 2:
            return
        km.send(self.t[j + 1], j)


@pytest.mark.parametrize(
    "cls, why",
    [
        (Straight, "km.go at line {}"),
        (Asks, "km.ask at line {}"),
        (Received, "names a place its data decide"),
        (Decided, "its data decide which words run"),
    ],
)
def test_a_thread_its_data_lead_is_moving(cls, why):
    why = (
        why.format(line_of(cls, "km.go(" if cls is Straight else "km.ask("))
        if "{}" in why
        else why
    )
    assert why in cut_class(cls)["t"].why_moving


@pytest.mark.parametrize(
    "example, kinds",
    [
        ("lookup", ["moving"]),
        ("handlers", ["moving"]),
        ("selfplay", ["moving"]),
        ("ask", ["moving"]),
        ("wide", ["moving"]),
        ("path", ["moving"]),
        ("tile", ["moving", "moving"]),
        ("product", ["pinned"]),
    ],
)
def test_the_examples_are_cut(example, kinds, monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))
    module = importlib.import_module(example)
    program = next(
        each
        for each in vars(module).values()
        if isinstance(each, type) and issubclass(each, km.Program)
    )
    heads = [line for line in program.report().splitlines() if line[0] != " "]
    assert [head.split("): ")[1].split()[0].strip(",") for head in heads] == kinds
