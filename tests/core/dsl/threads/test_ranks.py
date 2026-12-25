"""Threads over the ranks of a host program give what their lines give in Python, for
any number of ranks, any order of messages and the fewest units (no card)."""

import shutil

import numpy as np
import pytest
from ranks_fixture import in_python, on_ranks

import komorebi as km
from komorebi.dsl.threads.making.running import UNITS

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
N = 24
SCALE = 0.25


def same(cls, thread, count, *args, runs=({},), **given):
    """Runs the threads on the ranks, once a set of make options, and in Python."""
    wanted = in_python(cls, thread, count, *args, **given)
    for run in runs:
        found = on_ranks(cls, thread, count, *args, **run, **given)
        for name, values in wanted.items():
            assert np.array_equal(found[name], values), (run, name)


def twist(x: km.u32, by: km.u32) -> km.u32:
    return x << by ^ x >> 32 - by


def halves(x: km.u32) -> tuple[km.u32, km.Words[2]]:
    return x.bit_count(), km.Words[2](x >> 16, x & 65535)


def scaled(row: km.Floats[3], by: km.fp32) -> km.Floats[3]:
    made = km.Floats[3](0.0, 0.0, 0.0)
    for k in range(3):
        made[k] = row[k] * by
    return made


class Arithmetic(km.Program):
    words: km.Home[km.Words[14], N]
    floats: km.Home[km.Floats[9], N]
    seeds: km.Everywhere[km.u32, N]

    @km.thread
    def t(self, i: km.u32, half: km.fp32):
        x = self.seeds[i]
        y = self.seeds[(i + 1) % N]
        km.go(self.words[i])
        row = self.words[i]
        row[0], row[1] = x + y, x - y
        row[2] = x * y
        row[3] = x // (i + 3) + x % (i + 7)
        row[4] = (x & y) | (x ^ i) & ~y
        row[5] = twist(x, i + 1) + (x << i + 20) + (y >> i + 20)
        row[6] = min(x, y, 7 + i) + max(x, y)
        row[7] = x if x > y else y // 3
        row[8] = 3 < i <= 9 or not i % 5
        row[9] = int(half * i) + len(row)
        row[10] = -2 // 3 + (1 << 5) * 9
        row[11] ^= x
        row[12], two = halves(x)
        row[13] = two[0] - two[1]
        km.go(self.floats[i])
        a = i * SCALE
        b: km.fp32 = float(i)
        three = scaled(km.Floats[3](a, b, -a), half)
        self.floats[i] = km.Floats[9](
            a + b, a - b, a * b, (b - 5) // 2, (b - 5) % 2, abs(a - 3), three[0],
            three[1] + three[2], min(a, 1) / 2,
        )  # fmt: skip


def test_arithmetic_is_pythons():
    seeds = np.random.default_rng(3).integers(0, 1 << 32, N, np.uint32)
    same(Arithmetic, "t", N, 1.5, seeds=seeds)


class Walk(km.Program):
    a: km.Home[km.u32, N]
    b: km.Home[km.u32, N]
    couples: km.Home[km.Words[2], N]

    @km.thread
    def carries(self, i: km.u32):
        km.go(self.a[i])
        old = self.a[i]
        self.a[i] = old - 1
        km.go(self.b[N - 1 - i])
        self.b[N - 1 - i] = old

    @km.thread
    def views(self, i: km.u32):
        km.go(self.couples[i])
        row = self.couples[i]
        kept = km.Words[2](row)
        row[0] += 5
        other: km.Words[2] = km.Words[2](row[1], row[0])
        kept, other = other, kept
        km.go(self.couples[N - 1 - i])
        self.couples[N - 1 - i] = km.Words[2](kept[0] + other[1], kept[1])


class Stands(km.Program):
    a: km.Home[km.u32, N]
    b: km.Home[km.u32, N]

    @km.thread
    def loops(self, i: km.u32, n: km.u32):
        total = 0
        for turn in range(n):
            for _ in range(2, n + 1):
                at = (turn + i) % N
                km.go(self.a[at])
                total += self.a[at]
        end = 4
        for k in range(end):
            if k == 2:
                continue
            at = (k + i) % N
            km.go(self.a[at])
            total += k + self.a[at]
            end = 2
        while total % 7 != 0:
            at = total % N
            km.go(self.a[at])
            total += 1
            if self.a[at] == 9:
                break
        km.emit(self.b[i], total)


EVERY = ({"ranks": 1}, {"ranks": 3, "quota": 4}, {"ranks": 7, "seed": 2})


def test_loops_go_on_where_python_does():
    a = np.arange(N) % 11
    same(Stands, "loops", N, 5, runs=EVERY, a=a)


def test_a_word_read_before_a_go_is_the_one_carried():
    same(Walk, "carries", N, runs=EVERY, a=np.arange(N) * 3)


def test_a_view_changes_its_place_and_a_copy_does_not():
    """Half the threads: the places they write are nobody else's."""
    pairs = np.arange(2 * N).reshape(N, 2)
    same(Walk, "views", N // 2, runs=EVERY, couples=pairs)


class Merges(km.Program):
    total: km.Home[km.u32, 2] = km.home(merge=km.add)
    least: km.Home[km.Floats[2], 3] = km.home(merge=km.min)
    most: km.Home[km.u32, 3] = km.home(merge=km.max)
    last: km.Home[km.u32, N * 40]

    def mixed(self, old: km.u32, new: km.u32) -> km.u32:
        return old ^ new * 3

    own: km.Home[km.u32, 5] = km.home(merge=mixed)

    @km.thread
    def t(self, i: km.u32, turns: km.u32):
        for turn in range(turns):
            km.emit(self.total[0], i + turn)
            km.emit(self.least[turn % 3], km.Floats[2](i * 0.5, turn * -1.0))
            km.emit(self.most[i % 3], i * turn)
            km.emit(self.own[i % 5], i + turn)
        km.emit(self.last[i], turns)


def test_values_meet_by_the_homes_rule_with_hardly_a_unit():
    """Every value of the first home goes to one rank, which must give units back."""
    runs = [{"ranks": 1}, {"ranks": 5, "quota": 4}]
    runs += [{"ranks": 12, "quota": 4, "seed": seed} for seed in (5, 6)]
    runs += [{"ranks": 40, "quota": UNITS}]  # the fewest a make takes
    same(Merges, "t", N * 40, 4, runs=runs)


class LastGo(km.Program):
    sums: km.Home[km.u32, N] = km.home(merge=km.add)

    @km.thread
    def t(self, i: km.u32):
        km.emit(self.sums[i], i)
        km.go(self.sums[0])


def test_a_method_may_end_with_a_go():
    assert (on_ranks(LastGo, "t", N)["sums"] == np.arange(N)).all()


MANY = 1 << 14


class Crowd(km.Program):
    here: km.Home[km.u32, MANY]
    out: km.Home[km.u32, MANY]
    sums: km.Home[km.u32, MANY] = km.home(merge=km.add)

    @km.thread
    def t(self, i: km.u32):
        km.go(self.here[i])
        a = self.here[i] + i
        km.emit(self.sums[MANY - 1 - i], a)
        km.go(self.out[MANY - 1 - i])
        self.out[MANY - 1 - i] = a


def test_more_threads_than_units_emit_and_go_on():
    """The threads that wait for a second unit never hold them all."""
    after = on_ranks(Crowd, "t", MANY, ranks=8, quota=512, deadline=15.0)
    for name in ("out", "sums"):
        assert (after[name] == np.arange(MANY)[::-1]).all()


class Gathered(km.Program):
    here: km.Home[km.u32, 2]
    out: km.Home[km.u32, N * 9]

    def twice(self, x: km.u32) -> km.u32:
        return x * 2

    @km.thread
    def t(self, i: km.u32):
        km.go(self.here[i % 2])
        answer: km.u32 = km.ask(self.twice[i], i + 1)
        km.emit(self.out[i], answer)


def test_more_threads_than_frames_ask_where_they_went():
    after = on_ranks(Gathered, "t", N * 9, ranks=5, frames=1)
    assert (after["out"] == 2 * np.arange(1, N * 9 + 1)).all()


class Placed(km.Program):
    table: km.Copies[km.Words[3], N]
    out: km.Home[km.u32, N]

    @km.thread
    def t(self, i: km.u32):
        at = i * 5 % N
        km.go(self.table[at])
        found = self.table[at][2]
        km.go(self.out[i])
        self.out[i] = found


def test_state_lives_where_the_make_says():
    table = np.arange(N * 3).reshape(N, 3)
    ranks = np.random.default_rng(1).integers(0, 6, N)
    runs = (
        {"ranks": 6, "place": {"out": km.cyclic, "table": ranks}},
        {"ranks": 6, "place": {"table": km.cyclic}, "copies": {"table": 3}},
        {"ranks": 7, "copies": {"table": 2}},
        {"ranks": 5, "copies": {"table": 5}},
    )
    same(Placed, "t", N, runs=runs, table=table)


class Faults(km.Program):
    a: km.Home[km.u32, N]

    @km.thread
    def index(self, i: km.u32, n: km.u32):
        km.go(self.a[i + n])  # here
        self.a[i + n] = 1

    @km.thread
    def element(self, i: km.u32, n: km.u32):
        row = km.Words[4](1, 2, 3, 4)
        km.emit(self.a[i], row[i + n])  # here too

    @km.thread
    def divides(self, i: km.u32, n: km.u32):
        km.emit(self.a[i], 7 // (n - i))  # and here


@pytest.mark.parametrize(
    "thread, n, error, said",
    [
        ("index", 6, IndexError, "`: index 24 of 24 elements"),
        ("element", 0, IndexError, "index 4 of 4 elements"),
        ("divides", 5, ZeroDivisionError, "7 divided by n - i, which is 0"),
    ],
)
def test_where_python_would_raise_the_run_does(thread, n, error, said):
    count = 19 if thread == "index" else 5 if thread == "element" else 6
    with pytest.raises(error) as raised:
        on_ranks(Faults, thread, count, n, ranks=1)
    assert said in str(raised.value) and "test_ranks.py, line " in str(raised.value)


class Counter:
    seen: km.Words[5]
    count: km.u32
    sum: km.fp32

    def __init__(self, start: km.u32):
        self.count = start

    def note(self, value: km.u32) -> km.u32:
        self.seen[self.count % 5] = value
        self.count += 1
        return self.seen[(self.count + 2) % 5]

    def add(self, value: km.fp32):
        self.sum += value


class Asks(km.Program):
    left: km.Home[km.u32, N] = km.home(merge=km.add)
    log: km.Home[km.u32, N] = km.home(merge=km.store)
    sums: km.Home[km.fp32, N]
    scale: km.Everywhere[km.fp32, 7]

    def think(self, x: km.u32) -> km.u32:
        return x * 3 + 1

    def weigh(self, pair: km.Words[2], by: km.fp32) -> km.fp32:
        return pair[0] * self.scale[pair[1] % 7] + by

    @km.thread
    def take(self, i: km.u32):
        km.go(self.left[i])
        old = self.left[i]
        self.left[i] = old - 1
        answer: km.u32 = km.ask(self.think[i + 5], old)
        km.emit(self.log[i], old + answer)

    @km.thread
    def holds(self, i: km.u32, turns: km.u32):
        held: km.Held[Counter] = Counter(i)
        last = 0
        for turn in range(turns):
            seen = held.note(turn * i)
            worth: km.fp32 = km.ask(
                self.weigh[i + turn * 7], km.Words[2](seen % 100, turn), 0.5
            )
            held.add(worth)
            km.emit(self.left[(i + turn) % N], held.count)
            last += km.ask(self.think[turn], last % 50)
        km.emit(self.log[i], last)
        km.emit(self.sums[i], held.sum)


SCALE_TABLE = np.arange(7) * 0.25


def test_the_word_read_before_an_ask_is_the_one_used_after():
    same(Asks, "take", N, runs=EVERY, left=np.arange(N) + 7, scale=SCALE_TABLE)


def test_a_thread_keeps_its_object_while_others_answer():
    """One frame, or many: the same values, whoever waits meanwhile."""
    runs = (
        {"ranks": 1},
        {"ranks": 3, "frames": 1, "quota": 4},
        {"ranks": 3, "frames": 8, "quota": 5, "seed": 4},
        {"ranks": 11, "frames": 3, "quota": 4, "seed": 5},
    )
    same(Asks, "holds", N, 9, runs=runs, scale=SCALE_TABLE)


class Meets(km.Program):
    out: km.Home[km.u32, N * 4] = km.home(merge=km.add)
    total: km.Home[km.fp32, 1]

    @km.thread
    def gives(self, i: km.u32, n: km.u32):
        km.send(self.takes[(i + 3) % n], i * 7)
        km.send(self.takes[(i + 3) % n], i + 1)
        km.emit(self.out[i], 1)

    @km.thread
    def takes(self, i: km.u32, n: km.u32):
        first: km.u32 = km.wait(self.gives[(i + n - 3) % n])
        km.go(self.out[n - 1 - i])
        self.out[n - 1 - i] += first
        second: km.u32 = km.wait(self.gives[(i + n - 3) % n])
        km.emit(self.out[i], first * second)

    @km.thread
    def adds(self, j: km.u32, n: km.u32):
        part: km.fp32 = j * 0.5
        step = 1
        while step < n:
            if j & step:
                km.send(self.adds[j - step], part)
                return
            if j + step < n:
                part += km.wait(self.adds[j + step])
            step *= 2
        km.emit(self.total[0], part)


def test_values_sent_meet_the_threads_that_wait():
    runs = (
        {"ranks": 1, "frames": N * 4, "slots": 200},
        {"ranks": 3, "quota": 4, "frames": N * 2, "slots": 99},
        {"ranks": 7, "seed": 3, "frames": 14},
        {"ranks": 40, "seed": 8, "quota": 4, "frames": 8},
    )
    same(Meets, ["gives", "takes"], N * 4, N * 4, runs=runs)


def test_a_tree_of_threads_adds_up():
    runs = ({"ranks": 1, "frames": 60}, {"ranks": 9, "frames": 6, "quota": 4})
    same(Meets, "adds", 53, 53, runs=runs)


def test_methods_run_on_the_ranks_they_are_given():
    """The threads that give on some ranks, those that take on others."""
    place = {"gives": range(2), "takes": range(2, 5)}
    runs = ({"ranks": 5, "frames": N * 4, "place": place},)
    same(Meets, ["gives", "takes"], N * 4, N * 4, runs=runs)
    place = {"think": range(3, 4), "take": range(3)}
    runs = ({"ranks": 4, "place": place},)
    left = np.arange(N) + 7
    same(Asks, "take", N, runs=runs, left=left, scale=SCALE_TABLE)
    with pytest.raises(km.ProgramError, match="the ranks are 0 to 3"):
        on_ranks(Quiet, "gives", 9, 4, ranks=4, place={"gives": range(3, 6)})


class Quiet(km.Program):
    out: km.Home[km.u32, N]

    @km.thread
    def takes(self, i: km.u32, n: km.u32):
        got: km.u32 = km.wait(self.gives[i])
        km.emit(self.out[i], got)

    @km.thread
    def gives(self, i: km.u32, n: km.u32):
        if i != n:
            km.send(self.takes[i], i)


def test_a_quiet_end_names_who_waits_for_what():
    with pytest.raises(km.ProgramError) as quiet:
        on_ranks(Quiet, ["takes", "gives"], 9, 4, ranks=2)
    line = "takes, line {}, `km.wait(self.gives[i])`"
    assert "1 of 18 threads have not ended; 1 wait for a value" in str(quiet.value)
    assert "thread 4 of takes, line " in str(quiet.value)
    assert line.partition("{}")[2] in str(quiet.value)


def test_a_quiet_end_for_want_of_frames_says_how_many():
    """Every thread of the tree but the leaves waits: one frame a rank is too few."""
    with pytest.raises(km.ProgramError, match="frames=1, and 27 is enough for all"):
        on_ranks(Meets, "adds", 53, 53, ranks=2, frames=1)


def test_a_value_nobody_waits_for_is_told():
    with pytest.raises(km.ProgramError, match="9 value.s. were sent to threads that"):
        on_ranks(Quiet, "gives", 9, 20, ranks=2)


def test_a_full_box_says_what_to_give():
    with pytest.raises(km.ProgramError, match="with more, slots="):
        on_ranks(Quiet, "gives", 9, 20, ranks=2, slots=3)
