"""What a thread cannot be: each refusal names the line, the cause and what to write
instead (no card)."""

import re

import pytest
from cut_fixture import cuts, line_of

import komorebi as km


class Board:
    cells: km.Words[64]


class Lines(km.Program):
    """A base with the state the refused threads name."""

    keys: km.Home[km.u32, 64]
    pairs: km.Home[km.Words[2], 64]
    others: km.Home[km.Words[2], 64]
    fixed: km.Copies[km.Words[2], 64]
    rows: km.Home[km.Words[2000], 64]
    table: km.Copies[km.u32, 64]
    sines: km.Everywhere[km.fp32, 64]

    def f(self, x: km.u32) -> km.u32:
        return x


class ViewAfterGo(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        row = self.pairs[key]
        km.go(self.keys[key + 1])  # here
        km.emit(self.keys[0], row[0])


class HeldOverGo(Lines):
    @km.thread
    def t(self, key: km.u32):
        board: km.Held[Board] = Board()
        km.go(self.keys[key])  # here
        self.keys[key] = board.cells[0]


class TooLarge(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.rows[key])
        row: km.Words[2000] = self.rows[key]
        km.go(self.keys[key])  # here
        self.keys[key] = row[3]


class ReadElsewhere(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.keys[key])
        key = key + 1
        km.emit(self.keys[0], self.keys[key])  # here


class NeverWent(Lines):
    @km.thread
    def t(self, key: km.u32):
        self.keys[key] = 1  # here


class OneWay(Lines):
    @km.thread
    def t(self, key: km.u32):
        if key > 3:
            km.go(self.keys[key])
        self.keys[key] = 1  # here


class Unset(Lines):
    @km.thread
    def t(self, key: km.u32):
        if key > 3:
            found = 1
        km.emit(self.keys[0], found)  # here


class Untyped(Lines):
    @km.thread
    def t(self, key: km.u32):
        found = self.g(key)
        km.go(self.keys[key])  # here
        self.keys[key] = found


class UntypedAnswer(Lines):
    @km.thread
    def t(self, key: km.u32):
        found = km.ask(self.f[key], key)  # here
        km.emit(self.keys[0], found)


class Inside(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.emit(self.keys[0], 1 + km.ask(self.f[key], key))  # here


class InTest(Lines):
    @km.thread
    def t(self, key: km.u32):
        while km.ask(self.f[key], key):  # here
            key += 1


class WritesCopies(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.table[key])
        self.table[key] = 1  # here


class EmitsToCopies(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.emit(self.table[key], 1)  # here


class GoesEverywhere(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.sines[key])  # here


class Unknown(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.kyes[key])  # here


class TwoTypes(Lines):
    @km.thread
    def t(self, key: km.u32):
        total = 0
        total = total + 0.5  # here
        km.emit(self.keys[0], total)


class ViewAndValue(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        found = self.pairs[key]
        found = km.Words[2](1, 2)  # here
        km.emit(self.pairs[0], found)


class ViewOfTwo(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        found = self.pairs[key]
        km.emit(self.keys[0], found[0])
        km.go(self.others[key])
        found = self.others[key]  # here
        km.emit(self.keys[0], found[0])


class SetInCopies(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.fixed[key])
        row = self.fixed[key]
        row[0] = 1  # here


class SetInCopiesDirectly(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.fixed[key])
        self.fixed[key][0] = 1  # here


class CopySet(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        row: km.Words[2] = self.pairs[key]
        row[0] += 1  # here
        km.emit(self.pairs[0], row)


class CopyThenStore(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        row: km.Words[2] = self.pairs[key]
        self.pairs[key][0] = 5  # here
        km.emit(self.keys[0], row[0])


class TwoNames(Lines):
    @km.thread
    def t(self, key: km.u32):
        one = km.Words[2](key, 2)
        two = one
        two[0] = 7  # here
        km.emit(self.keys[0], one[0])


class TwoObjects(Lines):
    @km.thread
    def t(self, key: km.u32):
        board: km.Held[Board] = Board()
        again = board  # here
        again.cells[0] = 1
        km.emit(self.keys[0], board.cells[0])


class Unpacked(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.pairs[key])
        one, two = self.pairs[key]  # here
        km.emit(self.keys[0], one + two)


class FloatAdded(Lines):
    @km.thread
    def t(self, key: km.u32):
        total = 0
        total += 0.5  # here
        km.emit(self.keys[0], total)


class TurnAfter(Lines):
    @km.thread
    def t(self, key: km.u32):
        for i in range(key):  # here
            km.emit(self.keys[i], 1)
        km.emit(self.keys[0], i)


class TurnSet(Lines):
    @km.thread
    def t(self, key: km.u32):
        for i in range(key):  # here
            i += 1
            km.emit(self.keys[i], 1)


class Returns(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.keys[key])
        return self.keys[key]  # here


class StreamHeld(Lines):
    @km.thread
    def t(self, key: km.u32, x: km.Tensor):
        for tile in km.Stream(x.pages(0, 4)):
            km.go(self.keys[key])  # here
            km.emit(self.keys[0], tile)


class NoIndex(Lines):
    @km.thread
    def t(self):  # here
        pass


class AskCount(Lines):
    @km.thread
    def t(self, key: km.u32):
        found: km.u32 = km.ask(self.f[key], key, 2)  # here
        km.emit(self.keys[0], found)


REFUSED = [
    (
        ViewAfterGo,
        "row is a view of self.pairs[key]",
        "row: km.Words[2] = self.pairs[key]",
    ),
    (HeldOverGo, "board (km.Held[Board], 256 B", "finish with board before going"),
    (TooLarge, "8,004 B would travel, 4,096 at most: row 8,000", "a km.Home"),
    (ReadElsewhere, "read where the thread does not stand", "km.go(self.keys[key])"),
    (NeverWent, "read where the thread does not stand", "km.go(self.keys[key])"),
    (OneWay, "read where the thread does not stand", "km.go(self.keys[key])"),
    (Unset, "found may have no value here", "give found a value before the if"),
    (Untyped, "found (line", "write found: T = ... there"),
    (UntypedAnswer, "found is an answer", "write found: T = km.ask("),
    (Inside, "km.ask is inside a longer line", "value: T = km.ask("),
    (InTest, "km.ask is inside a longer line", "value: T = km.ask("),
    (WritesCopies, "self.table is a km.Copies: read only", "a km.Home"),
    (EmitsToCopies, "self.table is a km.Copies: read only", "km.Home[...]"),
    (GoesEverywhere, "self.sines is on every core", "read it where the thread is"),
    (Unknown, "self.kyes is not a state", "name one of keys, pairs, others"),
    (TwoTypes, "total is km.u32 at line", "write total: km.fp32 = ..."),
    (ViewAndValue, "found is a view of self.pairs[key]", "which copies the value"),
    (ViewOfTwo, "of self.others[key], another state", "two names"),
    (SetInCopies, "self.fixed is a km.Copies: read only", "a km.Home"),
    (SetInCopiesDirectly, "self.fixed is a km.Copies: read only", "a km.Home"),
    (CopySet, "row is self.pairs[key] in Python", "row = km.Words[2](self.pairs[key])"),
    (CopyThenStore, "row is read later", "row = km.Words[2](self.pairs[key])"),
    (TwoNames, "two and one are one array in Python", "two = km.Words[2](one)"),
    (TwoObjects, "one object under two names", "use the one name"),
    (Unpacked, "without a value each", "write a, b = x, y"),
    (FloatAdded, "total is km.u32 at line", "write total: km.fp32 = ..."),
    (TurnAfter, "the loop's i is read after the loop", "a name of its own"),
    (TurnSet, "the loop's i is set again in its body", "another name"),
    (Returns, "a thread has no caller", "km.emit(self.X[i], value)"),
    (StreamHeld, "is inside the loop of line", "loop over a range"),
    (NoIndex, "first parameter is its own index", "i: km.u32"),
    (AskCount, "f takes 1 value(s) (x), 2 given", "km.ask(self.f[i], x)"),
]


@pytest.mark.parametrize("cls, cause, instead", REFUSED, ids=lambda v: str(v)[:24])
def test_the_line_the_cause_and_the_fix(cls, cause, instead):
    with pytest.raises(km.ProgramError) as refusal:
        cuts(cls)
    text = str(refusal.value)
    assert re.match(rf"{cls.__name__}\.t, line {line_of(cls, '# here')}, `", text)
    assert cause in text and instead in text.split(cause, 1)[1]


def test_a_state_named_as_the_programs_own_is_refused():
    with pytest.raises(km.ProgramError, match="give the state another name"):

        class Named(km.Program):
            report: km.Home[km.u32, 4]

            @km.thread
            def t(self, i: km.u32):
                km.emit(self.report[0], i)
