"""A pinned thread's lines run once on the host: its indices, tests and loops are
Python's, and every line that works on tiles is kept as a step for its core."""

import ast
import contextlib
import itertools
import operator
import sys
from dataclasses import dataclass, field

from komorebi.dsl.compile.source import refuse
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import NAME_OF, Tiles
from komorebi.errors import ProgramError

TILE_ARITHMETIC = (
    *("exp", "erf", "floor", "log", "maximum", "minimum", "reciprocal"),
    *("relu", "rsqrt", "sigmoid", "silu", "sqrt", "square", "tanh"),
)
OPERATORS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "truediv": operator.truediv,
}


@dataclass
class Step:
    """One line's work on tiles: "zero", "tile" (a tile function), "product", "add",
    "send", "wait" or "emit". `out` = `base` + its result (base None: the result)."""

    kind: str
    line: int
    out: object = None
    base: object = None
    takes: tuple = ()
    function: object = None  # a tile function, or a product's
    to: tuple = None  # a send's or a wait's (method, thread); an emit's (state, index)


class Tiled:
    """What tile arithmetic takes in a thread: a value, or an element of a state."""

    def __bool__(self, _other=None):
        Recorder.now.refuse(
            "a test of a tile's value is known when the core has made it, not before",
            "test the thread's index and arguments, or choose tile by tile in a tile "
            "function, km.where(a > b, x, y)",
        )


def arithmetic(name):
    def forward(self, other):
        return Recorder.now.operation(name, self, other)

    def backward(self, other):
        return Recorder.now.operation(name, other, self)

    return forward, backward


for _name in ("lt", "le", "gt", "ge"):  # a comparison outside a tile function
    setattr(Tiled, f"__{_name}__", Tiled.__bool__)
for _name in OPERATORS:
    forward, backward = arithmetic(_name)
    setattr(Tiled, f"__{_name}__", forward)
    setattr(Tiled, f"__r{_name}__", backward)


def absolute(self):
    return Recorder.now.tile(made("abs", abs), (self,))


Tiled.__abs__ = absolute


class Value(Tiled):
    """`count` tiles a thread holds; a line that adds to it makes the next one. A
    wait's has its count when both ends are met, and `same`, the value sent, when that
    is on this core."""

    def __init__(self, count, zero=False):
        self.count, self.zero, self.same = count, zero, None

    def __iadd__(self, other):
        return Recorder.now.added(self, other)

    def __getitem__(self, index):
        if self.count == 1 and index == 0:
            return self
        Recorder.now.refuse(
            "one tile of a value of several", "keep the tiles apart, a name each"
        )


@dataclass
class Element(Tiled):
    """`count` tiles of a state's element, from tile `page` of its tensor."""

    state: str
    page: int
    count: int

    def __getitem__(self, tile):
        if not 0 <= tile < self.count:
            Recorder.now.past("tile", tile, self.count)
        return Element(self.state, self.page + tile, 1)


@dataclass
class Range:
    """`x.tiles[r0:r1, c0:c1]` of a tensor argument."""

    tensor: str
    rows: tuple
    columns: tuple
    width: int  # the tensor's tiles a row


@dataclass
class Block:
    """`rows` x `columns` tiles of a range, a stream's item; `most`: a whole one's."""

    range: Range
    row: int
    column: int
    rows: int
    columns: int
    most: int


@dataclass
class Tensor:
    """A km.Tensor argument in a thread."""

    name: str
    shape: tuple

    @property
    def tiles(self):
        return self

    def __getattr__(self, name):
        Recorder.now.refuse(
            f"{self.name}.{name} is nothing a thread of tiles reads",
            f"write {self.name}.tiles[r0:r1, c0:c1] in a km.{spelling('stream')}(...)",
        )

    def __getitem__(self, index):
        sides = []
        for part, size in zip(index, self.shape, strict=True):
            size //= 32
            if not isinstance(part, slice):
                part = slice(part, part + 1)
            first, last = part.start or 0, size if part.stop is None else part.stop
            if part.step not in (None, 1) or not 0 <= first <= last <= size:
                Recorder.now.past("tiles", f"{first}:{last}", size)
            sides.append((first, last))
        return Range(self.name, *sides, self.shape[1] // 32)


@dataclass
class Names:
    """`self.X` of threads or of a state: X[i] names one."""

    kind: str
    name: str
    owner: object

    def __getitem__(self, index):
        if self.kind == "thread":
            return ("thread", self.name, index)
        count, kind = self.owner.count(self.name), self.owner.placed[self.name].type
        if not isinstance(kind, Tiles):
            Recorder.now.refuse(
                f"self.{self.name} is words, read when the thread runs, and a pinned "
                "thread's lines are known before",
                f"give what they decide as an argument or a km.{spelling('constant')}",
            )
        if not 0 <= index < count:
            Recorder.now.past("index", index, count)
        return Element(self.name, index * kind.count, kind.count)


class Self:
    """`self` of a thread on the host."""

    def __init__(self, owner):
        self._owner = owner

    def __getattr__(self, name):
        owner = self._owner
        for kind, names in (("thread", owner.threads), ("state", owner.placed)):
            if name in names:
                return Names(kind, name, owner)
        if name in owner.constants:
            return owner.constants[name]
        if name in owner.tile_functions:
            return owner.tile_functions[name]
        if name in owner.helpers:
            return owner.helpers[name].__get__(self)
        found = getattr(owner.cls, name, None)
        if isinstance(found, int | float | tuple):
            return found
        raise AttributeError(f"{owner.cls.__name__} has no {name}")


@dataclass
class Recorder:
    """The steps of the thread that is running (`now`), and the module's words in the
    meaning they have there."""

    where: object
    definition: object
    code: object
    owner: object
    steps: list = field(default_factory=list)

    now = None

    def line(self):
        """The thread's line that is running."""
        frame = sys._getframe(1)
        while frame is not None and frame.f_code is not self.code:
            frame = frame.f_back
        return frame.f_lineno if frame else self.definition.lineno

    def refuse(self, why, instead):
        line = self.line()
        lines = [
            node
            for node in ast.walk(self.definition)
            if isinstance(node, ast.stmt) and node.lineno <= line <= node.end_lineno
        ]
        refuse(self.where, max(lines, key=lambda node: node.lineno), why, instead)

    def past(self, what, index, count):
        line = self.line()
        text = self.where.lines[line - self.where.first].strip()
        raise IndexError(
            f"{self.where.cls}.{self.where.handler}, line {line}, `{text}`: {what} "
            f"{index} of {count}"
        )

    def step(self, kind, **given):
        step = Step(kind, self.line(), **given)
        self.steps.append(step)
        return step

    def used(self, value):
        """An operand: a value of zeros nothing was added to is made here."""
        if isinstance(value, Range | Block):
            self.refuse(
                "tiles of a tensor argument are a product's operands alone",
                "keep what tile arithmetic reads in a state, "
                f"km.{spelling('everywhere')}[km.{spelling('tile_values')}[1], n]",
            )
        if isinstance(value, Product):
            self.refuse(
                f"the product {value.function.name} is made in one line with its sum",
                f"write part += self.{value.function.name}(...), part a "
                f"km.{spelling('tile')}.{spelling('zeros')}(km.fp32, n)",
            )
        if not isinstance(value, Tiled):
            self.refuse(f"{value!r} is no tile", "give a tile value or a state's")
        if isinstance(value, Value) and value.zero:
            value.zero = False
            self.step("zero", out=value)
        return value

    def tile(self, function, takes, base=None):
        takes = tuple(self.used(each) for each in takes)
        count = next((t.count for t in takes if t.count), None)
        out = Value(count)
        self.step("tile", out=out, base=base, takes=takes, function=function)
        return out

    def operation(self, name, left, right):
        """`left` name `right`, one of them a number or both tiles."""
        apply = OPERATORS[name]
        if isinstance(left, Tiled) and isinstance(right, Tiled):
            return self.tile(made(name, apply), (left, right))
        if isinstance(left, Tiled):
            return self.tile(made(name, lambda x: apply(x, right), right), (left,))
        return self.tile(made(f"r{name}", lambda x: apply(left, x), left), (right,))

    def called(self, function, args):
        """A tile function called in a thread: tile by tile, or a product to add."""
        if any(isinstance(arg, Block) for arg in args):
            return Product(function, args)
        return self.tile(function, args)

    def added(self, base, other):
        """base += other."""
        start = None if base.zero else base
        if isinstance(other, Product):
            left, right = other.args
            out = Value(base.count)
            self.step(
                "product",
                out=out,
                base=start,
                takes=(left, right),
                function=other.function,
            )
            return out
        out = Value(base.count)
        self.step("add", out=out, base=start, takes=(self.used(other),))
        return out

    # The words of a thread.

    def zeros(self, format, count=1):
        return Value(count, zero=True)

    def stream(self, tiles, block=1, **options):
        """The blocks of a range: whole rows of it, or columns of its one row."""
        if options or not isinstance(tiles, Range):
            self.refuse(
                "a thread streams the tiles of a tensor argument, block by block",
                f"write km.{spelling('stream')}(x.tiles[r0:r1, c0:c1], block=n)",
            )
        (top, bottom), (first, last) = tiles.rows, tiles.columns
        wide, high = last - first, bottom - top
        if wide == 0 or high == 0:
            return
        if high == 1:
            for at in range(first, last, block):
                yield Block(tiles, top, at, 1, min(block, last - at), block)
            return
        if block % wide:
            self.refuse(
                f"a block of {block} tiles is no whole rows of {wide}",
                f"make block= a multiple of {wide}",
            )
        rows = block // wide
        for at in range(top, bottom, rows):
            yield Block(tiles, at, first, min(rows, bottom - at), wide, block)

    def named(self, word, place, kind):
        if isinstance(place, tuple) and place[0] == "thread" and kind == "thread":
            return place[1:]
        if isinstance(place, Element) and kind == "state":
            return place
        self.refuse(
            f"km.{word} names no {kind} of the class", f"write km.{word}(self.X[i], v)"
        )

    def send(self, place, value):
        to = self.named(spelling("word_send"), place, "thread")
        self.step("send", takes=(self.used(value),), to=to)

    def wait(self, place):
        to = self.named(spelling("word_wait"), place, "thread")
        return self.step("wait", out=Value(None), to=to).out

    def emit(self, place, value):
        element = self.named(spelling("word_emit"), place, "state")
        if self.owner.placed[element.state].kind != "home":
            self.refuse(
                f"self.{element.state} is read only",
                f"declare it km.{spelling('home')}",
            )
        self.step("emit", takes=(self.used(value),), to=element)


class Made:
    """A tile function a line's own arithmetic makes."""

    fidelity = None

    def __init__(self, name, function, key):
        self.name, self.function, self.key = name, function, key


def made(name, function, *numbers):
    return Made(f"line_{name}", function, (name, *numbers))


@dataclass
class Product:
    """`self.times(xb, wb)`: a product of blocks, for a line that adds it."""

    function: object
    args: tuple


class Zeros:
    """`km.tile` in a thread."""

    def __getattr__(self, name):
        if name == spelling("zeros"):
            return Recorder.now.zeros
        return getattr(front.TileNamespace(), name)


@contextlib.contextmanager
def recording():
    """`km`'s words of a thread, and tile functions, as Recorder.now has them."""
    module = sys.modules["komorebi"]
    words = {
        spelling(NAME_OF[word]): lambda *a, word=word: getattr(Recorder.now, word)(*a)
        for word in ("send", "wait", "emit")
    }
    words[spelling("stream")] = lambda *a, **k: Recorder.now.stream(*a, **k)
    words[spelling("tile")] = Zeros()
    for name in TILE_ARITHMETIC:
        if hasattr(module, name):
            words[name] = arithmetic_of(name, getattr(module, name))
    before = {name: vars(module).get(name) for name in words}
    front.RECORDING.append(lambda function, args: Recorder.now.called(function, args))
    vars(module).update(words)
    try:
        yield
    finally:
        front.RECORDING.pop()
        for name, value in before.items():
            if value is None:
                del vars(module)[name]
            else:
                setattr(module, name, value)


def arithmetic_of(name, function):
    def call(*args, **options):
        if not any(isinstance(arg, Tiled) for arg in args):
            return function(*args, **options)
        numbers = [None if isinstance(arg, Tiled) else arg for arg in args]

        def applied(*tiles):
            given = iter(tiles)
            return function(
                *(next(given) if each is None else each for each in numbers), **options
            )

        key = (*numbers, *itertools.chain(*sorted(options.items())))
        return Recorder.now.tile(
            made(name, applied, *key), [arg for arg in args if isinstance(arg, Tiled)]
        )

    return call


def record(owner, thread, number, args):
    """The steps of thread `number` of method `thread` (a cut Thread) with `args`."""
    function = owner.threads[thread.name].function
    recorder = Recorder(thread.where, thread.definition, function.__code__, owner)
    Recorder.now = recorder
    try:
        function(Self(owner), number, *args)
    except RecursionError:
        raise ProgramError(f"{thread.name}: its helpers call each other") from None
    finally:
        Recorder.now = None
    return recorder.steps
