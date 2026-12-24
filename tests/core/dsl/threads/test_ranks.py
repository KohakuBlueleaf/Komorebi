"""Threads over the ranks of a host program give what their lines give in Python, for
any number of ranks, any order of messages and the fewest units (no card)."""

import shutil

import numpy as np
import pytest
from ranks_fixture import in_python, on_ranks

import komorebi as km

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
N = 24
SCALE = 0.25


def same(folder, cls, thread, count, *args, runs=({},), **given):
    """Runs the threads on the ranks, once a set of make options, and in Python."""
    wanted = in_python(cls, thread, count, *args, **given)
    for run in runs:
        found = on_ranks(folder, cls, thread, count, *args, **run, **given)
        for name, values in wanted.items():
            assert np.array_equal(found[name], values), (run, name)


def twist(x: km.u32, by: km.u32) -> km.u32:
    return x << by ^ x >> 32 - by


def scaled(row: km.Floats[3], by: km.fp32) -> km.Floats[3]:
    made = km.Floats[3](0.0, 0.0, 0.0)
    for k in range(3):
        made[k] = row[k] * by
    return made


class Arithmetic(km.Program):
    words: km.Home[km.Words[12], N]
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
        km.go(self.floats[i])
        a = i * SCALE
        b: km.fp32 = float(i)
        three = scaled(km.Floats[3](a, b, -a), half)
        self.floats[i] = km.Floats[9](
            a + b, a - b, a * b, (b - 5) // 2, (b - 5) % 2, abs(a - 3), three[0],
            three[1] + three[2], min(a, 1) / 2,
        )  # fmt: skip


def test_arithmetic_is_pythons(tmp_path):
    seeds = np.random.default_rng(3).integers(0, 1 << 32, N, np.uint32)
    same(tmp_path, Arithmetic, "t", N, 1.5, seeds=seeds)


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


def test_loops_go_on_where_python_does(tmp_path):
    a = np.arange(N) % 11
    same(tmp_path, Stands, "loops", N, 5, runs=EVERY, a=a)


def test_a_word_read_before_a_go_is_the_one_carried(tmp_path):
    same(tmp_path, Walk, "carries", N, runs=EVERY, a=np.arange(N) * 3)


def test_a_view_changes_its_place_and_a_copy_does_not(tmp_path):
    """Half the threads: the places they write are nobody else's."""
    pairs = np.arange(2 * N).reshape(N, 2)
    same(tmp_path, Walk, "views", N // 2, runs=EVERY, couples=pairs)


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


def test_values_meet_by_the_homes_rule_with_hardly_a_unit(tmp_path):
    """Every value of the first home goes to one rank, which must give units back."""
    runs = [{"ranks": 1}, {"ranks": 5, "quota": 4}]
    runs += [{"ranks": 12, "quota": 4, "seed": seed} for seed in (5, 6)]
    same(tmp_path, Merges, "t", N * 40, 4, runs=runs)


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


def test_state_lives_where_the_make_says(tmp_path):
    table = np.arange(N * 3).reshape(N, 3)
    ranks = np.random.default_rng(1).integers(0, 6, N)
    runs = (
        {"ranks": 6, "place": {"out": km.cyclic, "table": ranks}},
        {"ranks": 6, "place": {"table": km.cyclic}, "copies": {"table": 3}},
        {"ranks": 7, "copies": {"table": 2}},
        {"ranks": 5, "copies": {"table": 5}},
    )
    same(tmp_path, Placed, "t", N, runs=runs, table=table)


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
def test_where_python_would_raise_the_run_does(tmp_path, thread, n, error, said):
    count = 19 if thread == "index" else 5 if thread == "element" else 6
    with pytest.raises(error) as raised:
        on_ranks(tmp_path, Faults, thread, count, n, ranks=1)
    assert said in str(raised.value) and "test_ranks.py, line " in str(raised.value)
