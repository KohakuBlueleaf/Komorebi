"""What a thread cannot be: each refusal names the line, the cause and what to write
instead (no card)."""

import re

import pytest
from cut_fixture import cuts, line_of

import komorebi as km
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.making.host import HostProgram
from komorebi.dsl.threads.owner import Owner


class Board:
    cells: km.Words[64]


class Lines(km.Program):
    """A base with the state the refused threads name."""

    keys: km.Home[km.u32, 64]
    couples: km.Home[km.Words[2], 64]
    others: km.Home[km.Words[2], 64]
    fixed: km.Copies[km.Words[2], 64]
    rows: km.Home[km.Words[2000], 64]
    table: km.Copies[km.u32, 64]
    sines: km.Everywhere[km.fp32, 64]
    weights: km.Copies[km.bf16, 64, 32]
    last: km.Copies[km.bf16, 32, 1]

    def f(self, x: km.u32) -> km.u32:
        return x


class ViewAfterGo(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.couples[key])
        row = self.couples[key]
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
        km.go(self.couples[key])
        found = self.couples[key]
        found = km.Words[2](1, 2)  # here
        km.emit(self.couples[0], found)


class ViewOfTwo(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.couples[key])
        found = self.couples[key]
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
        km.go(self.couples[key])
        row: km.Words[2] = self.couples[key]
        row[0] += 1  # here
        km.emit(self.couples[0], row)


class CopyThenStore(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.couples[key])
        row: km.Words[2] = self.couples[key]
        self.couples[key][0] = 5  # here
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
        km.go(self.couples[key])
        one, two = self.couples[key]  # here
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


def doubled(x: km.u32) -> km.u32:
    return x * 2


def forever(x: km.u32) -> km.u32:
    return forever(x)  # here


def halves(x: km.u32) -> km.u32:
    return x / 2  # here


def sometimes(x: km.u32) -> km.u32:
    if x > 3:  # here
        return 1


def lends(row: km.Words[2]) -> km.Words[2]:
    return row  # here


def pokes(row: km.Words[2]) -> km.u32:
    row[0] = 1  # here
    return row[1]


class Negative(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], -1)  # here


class Signed(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], -key)  # here


class FloatForWord(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], by)  # here


class OneOfItsValues(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], key or 5)  # here


class TruthOfArray(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        pair = km.Words[2](key, 2)
        km.emit(self.keys[0], 1 if pair else 2)  # here


class SumOfArrays(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        pair = km.Words[2](key, 2)
        km.emit(self.keys[0], pair + pair)  # here


class PastTheEnd(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        pair = km.Words[2](key, 2)
        km.emit(self.keys[0], pair[2])  # here


class ByZero(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], key // 0)  # here


class Unknown2(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        pair = km.Words[2](key, 2)
        km.emit(self.keys[0], len(sorted(pair)))  # here


class Keyword(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], doubled(x=key))  # here


class TooMany(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], doubled(key, 2))  # here


class Contains(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        pair = km.Words[2](key, 2)
        km.emit(self.keys[0], key in pair)  # here


class Power(Lines):
    @km.thread
    def t(self, key: km.u32, by: km.fp32):
        km.emit(self.keys[0], key**2)  # here


class SendsAcross(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.send(self.t[key + 1], 1)
        km.go(self.keys[key])
        km.send(self.t[key + 1], 2)  # here


class IndexSet(Lines):
    @km.thread
    def t(self, key: km.u32):
        key += 1
        found: km.u32 = km.wait(self.t[key])  # here
        km.emit(self.keys[0], found)


class TwoKinds(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.send(self.t[key + 1], 0.5)
        found: km.u32 = km.wait(self.t[key - 1])  # here
        km.emit(self.keys[0], found)


@km.tile_function(fidelity="HiFi4")
def layer(x, weights):
    return x @ weights


@km.tile_function
def bent(x):
    return km.relu(x)


@km.tile_function
def both(x, y):
    return x + y


def spread(word: km.u32) -> km.Floats[64]:
    return km.Floats[64]()


class Asked(Lines):
    """A base whose thread asks the batch method `net` of each class."""

    @km.thread
    def t(self, key: km.u32):
        found: km.fp32 = km.ask(self.net[key], key)
        km.emit(self.keys[0], int(found))


class FewTogether(Asked):
    @km.batch(8)
    def net(self, words: km.u32) -> km.fp32:  # here
        return layer(bent(layer(km.rows(words), self.weights)), self.last)


class RowsOfWords(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(words)  # here
        return layer(bent(layer(x, self.weights)), self.last)


class WrongRows(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        return layer(x, self.last)  # here


class WideAnswer(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        return bent(layer(x, self.weights))  # here


class NoMatrix(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        return layer(x, self.keys)  # here


class TwoMatrices(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        first = layer(x, self.weights)
        first = both(first, first)  # here
        return layer(first, self.last)


class LoopInBatch(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        for _ in range(2):  # here
            x = bent(x)
        return x


class SumsAnswer(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.go(self.keys[key])
        self.keys[key] += km.wait(self.t[key])  # here


class AsksThread(Lines):
    @km.thread
    def t(self, key: km.u32):
        found: km.u32 = km.ask(self.t[key], key)  # here
        km.emit(self.keys[0], found)


class NoLength(Lines):
    @km.thread
    def t(self, key: km.u32):
        km.emit(self.keys[0], len(key))  # here


class BentRows(Asked):
    @km.batch(32)
    def net(self, words: km.u32) -> km.fp32:
        x = km.rows(spread(word) for word in words)
        return bent(x)  # here


REFUSED = [
    (SumsAnswer, "an answer arrives later", "then self.keys[key] += value"),
    (AsksThread, "is a thread, which gives no answer", "without @km.thread"),
    (NoLength, "key is km.u32, which has no length", "km.Words[n]"),
    (BentRows, "bent is given x, which is no product", "km.rows calls"),
    (
        ViewAfterGo,
        "row is a view of self.couples[key]",
        "row: km.Words[2] = self.couples[key]",
    ),
    (HeldOverGo, "board (km.Held[Board], 256 B", "finish with board before going"),
    (TooLarge, "8,004 B would travel, 252 at most: row 8,000", "a km.Home"),
    (ReadElsewhere, "read where the thread does not stand", "km.go(self.keys[key])"),
    (NeverWent, "set where the thread does not stand", "km.go(self.keys[key])"),
    (OneWay, "set where the thread does not stand", "km.go(self.keys[key])"),
    (Unset, "found may have no value here", "give found a value before the if"),
    (Untyped, "found (line", "write found: T = ... there"),
    (UntypedAnswer, "found is an answer", "write found: T = km.ask("),
    (Inside, "km.ask is inside a longer line", "value: T = km.ask("),
    (InTest, "km.ask is inside a longer line", "value: T = km.ask("),
    (WritesCopies, "self.table is a km.Copies: read only", "a km.Home"),
    (EmitsToCopies, "self.table is a km.Copies: read only", "km.Home[...]"),
    (GoesEverywhere, "self.sines is on every core", "read it where the thread is"),
    (Unknown, "self.kyes is not a state", "name one of keys, couples, others"),
    (TwoTypes, "total is km.u32 at line", "write total: km.fp32 = ..."),
    (ViewAndValue, "found is a view of self.couples[key]", "which copies the value"),
    (ViewOfTwo, "of self.others[key], another state", "two names"),
    (SetInCopies, "self.fixed is a km.Copies: read only", "a km.Home"),
    (SetInCopiesDirectly, "self.fixed is a km.Copies: read only", "a km.Home"),
    (
        CopySet,
        "row is self.couples[key] in Python",
        "row = km.Words[2](self.couples[key])",
    ),
    (CopyThenStore, "row is read later", "row = km.Words[2](self.couples[key])"),
    (TwoNames, "two and one are one array in Python", "two = km.Words[2](one)"),
    (TwoObjects, "one object under two names", "use the one name"),
    (Unpacked, "without a value each", "write a, b = x, y"),
    (FloatAdded, "total is km.u32 at line", "write total: km.fp32 = ..."),
    (TurnAfter, "the loop's i is read after the loop", "a name of its own"),
    (TurnSet, "the loop's i is set again in its body", "another name"),
    (Returns, "a thread has no caller", "km.emit(self.X[i], value)"),
    (StreamHeld, "is inside the loop of line", "loop over a range"),
    (SendsAcross, "may arrive after this one", "send both from one core"),
    (IndexSet, "the thread is known by key", "count in another name"),
    (TwoKinds, "gives t a km.fp32 at line", "use one type"),
    (FewTogether, "a tile has 32 rows", "write @km.batch(32)"),
    (RowsOfWords, "a row is floats", "f(q) for q in words"),
    (WrongRows, "64 values by a matrix of 32 rows", "with 64 rows"),
    (WideAnswer, "32 values for an answer of 1", "-> km.Floats[32]"),
    (NoMatrix, "is no matrix the class holds", "km.Copies[km.bf16, rows, columns]"),
    (TwoMatrices, "both takes 2 matrices", "one matrix"),
    (LoopInBatch, "not a line of a batch method", "write name = a matrix"),
    (NoIndex, "first parameter is its own index", "i: km.u32"),
    (Negative, "is no 32-bit word", "x - 1 for x + -1"),
    (Signed, "a word has no sign", "write 0 - x"),
    (FloatForWord, "self.keys is a word, and gets a float", "int(...)"),
    (OneOfItsValues, "is one of its values in Python", "write key != 0"),
    (TruthOfArray, "pair is km.Words[2], not a number", "one by one"),
    (SumOfArrays, "pair is km.Words[2], not a number", "one by one"),
    (PastTheEnd, "2 is no index of 2 elements", "0 to 1"),
    (ByZero, "divides by zero", "another divisor"),
    (Unknown2, "sorted is nothing a core can call", "min, max"),
    (Keyword, "a call by keyword", "in their order"),
    (TooMany, "doubled takes 1 value(s), 2 given", "give x"),
    (Contains, "compares no numbers", "use =="),
    (Power, "is no operation of a thread", "write it out"),
    (AskCount, "f takes 1 value(s) (x), 2 given", "km.ask(self.f[i], x)"),
]


@pytest.mark.parametrize("cls, cause, instead", REFUSED, ids=lambda v: str(v)[:24])
def test_the_line_the_cause_and_the_fix(cls, cause, instead):
    with pytest.raises(km.ProgramError) as refusal:
        cuts(cls)
    text = str(refusal.value)
    assert re.match(rf"{cls.__name__}\.(t|net), line {line_of(cls, '# here')}, `", text)
    assert cause in text and instead in text.split(cause, 1)[1]


class Calls(Lines):
    @km.thread
    def recurses(self, key: km.u32):
        km.emit(self.keys[0], forever(key))

    @km.thread
    def divides(self, key: km.u32):
        km.emit(self.keys[0], halves(key))

    @km.thread
    def ends(self, key: km.u32):
        km.emit(self.keys[0], sometimes(key))

    @km.thread
    def borrows(self, key: km.u32):
        km.emit(self.couples[0], lends(km.Words[2](key, 1)))

    @km.thread
    def changes(self, key: km.u32):
        km.emit(self.keys[0], pokes(km.Words[2](key, 1)))


@pytest.mark.parametrize(
    "thread, function, cause, instead",
    [
        ("recurses", forever, "forever calls itself", "write a loop"),
        ("divides", halves, "halves is a word, and gets a float", "int(...)"),
        ("ends", sometimes, "may end after this line without its km.u32", "a return"),
        ("borrows", lends, "an array of the caller's", "return km.Words[2](row)"),
        ("changes", pokes, "changes the caller's row", "km.Words[2](row)"),
    ],
)
def test_a_functions_own_line_is_named(thread, function, cause, instead):
    owner = Owner(Calls)
    owner.threads = {thread: owner.threads[thread]}
    with pytest.raises(km.ProgramError) as refusal:
        cut_owner(owner)
    text = str(refusal.value)
    at = line_of(function, "# here")
    assert f"test_refused.{function.__name__}, line {at}" in text
    assert cause in text and instead in text.split(cause, 1)[1]


class Made(km.Program):
    SIZE = km.constant()
    keys: km.Home[km.u32, 8]

    @km.thread
    def t(self, i: km.u32, n: km.u32):
        km.emit(self.keys[i], n + self.SIZE)


@pytest.mark.parametrize(
    "given, run, said",
    [
        ({}, (), "the constant SIZE has no value; give it to the make, SIZE="),
        ({"SIZE": 1, "kyes": 3}, (), "no state or constant kyes (its states: keys;"),
        ({"SIZE": 1, "ranks": 0}, (), "ranks=0: an int of 1 or more"),
        ({"SIZE": 1, "place": {"keys": "cyclic"}}, (), "give km.block, km.cyclic or"),
        ({"SIZE": 1, "place": {"keys": [0, 1]}}, (), "keys has 8 indices; give one"),
        ({"SIZE": 1}, (-5, 3), "-5 threads: how many is an int of 0 or more"),
        ({"SIZE": 1}, (5, 2.5), "n=2.5; give an int from 0 to 4,294,967,295"),
    ],
)
def test_a_make_or_a_run_says_what_to_give(given, run, said, monkeypatch):
    monkeypatch.setattr(HostProgram, "build", lambda self, placed: None)
    with pytest.raises(km.ProgramError, match=re.escape(said)):
        Made.on_host(**given).run(Made.t, *run)


@pytest.mark.parametrize(
    "name, kind, cause",
    [
        ("report", "state", "program.report is the program's own"),
        ("status", "state", "program.status is the program's own"),
        ("ranks", "state", "ranks= is a keyword of the make"),
        ("frames", "constant", "frames= is a keyword of the make"),
    ],
)
def test_a_state_named_as_the_programs_own_is_refused(name, kind, cause):
    @km.thread
    def t(self, i: km.u32):
        km.emit(self.keys[0], i)

    body = {"__annotations__": {"keys": km.Home[km.u32, 4]}, "t": t}
    if kind == "state":
        body["__annotations__"][name] = km.Home[km.u32, 4]
    else:
        body[name] = km.constant(4)
    with pytest.raises(km.ProgramError) as refusal:
        type("Named", (km.Program,), body)
    assert f"Named.{name}: {cause}; give the {kind} another name" in str(refusal.value)
