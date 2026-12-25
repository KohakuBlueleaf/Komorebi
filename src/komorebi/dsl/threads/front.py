"""What a thread's text names: the decorators, the five words, the three ways a class's
state lives, the types a thread's values have. The compiler reads the words from the
source; calling one in Python raises ProgramError."""

import functools
import inspect
from dataclasses import dataclass

import numpy as np

from komorebi.dsl.front import front
from komorebi.dsl.front.names import NAMES, spelling
from komorebi.dsl.front.words import Word, Words
from komorebi.errors import ProgramError

TILE_BYTES = front.FORMATS["fp32"].tile_bytes
WORDS = ("go", "emit", "send", "wait", "ask")
STOPS = ("go", "wait", "ask")  # the thread stops here and goes on later


@dataclass(frozen=True)
class Scalar:
    """A 32-bit word or float of a thread."""

    name: str
    cxx: str
    bytes: int = 4


U32 = Scalar("km.u32", "uint32_t")
F32 = Scalar("km.fp32", "float")
HALF = Scalar("km.fp32", "km::Half", 2)  # a float of a bfloat16 matrix's row


@dataclass(frozen=True)
class Array:
    """`km.Words[n]`, `km.Floats[n]`: n words or floats, a value that may travel."""

    element: Scalar
    count: int

    def __call__(self, *values):
        """A new array of the n values, of one array's, or of zeros (what a helper
        called in Python gets)."""
        values = values or (np.zeros(self.count),)
        made = np.array(values[0] if len(values) == 1 < self.count else values)
        if made.shape != (self.count,):
            raise ProgramError(
                f"{self.name}{values!r}: {self.count} values, an array of them, or none"
            )
        if self.element is F32:
            return made.astype(np.float32)
        return made.astype(np.uint32).view(Words)

    @property
    def name(self):
        kind = "words" if self.element is U32 else "floats"
        return f"km.{spelling(kind)}[{self.count}]"

    @property
    def cxx(self):
        return f"km::Values<{self.element.cxx}, {self.count}>"

    @property
    def bytes(self):
        return self.count * self.element.bytes


@dataclass(frozen=True)
class Object:
    """`km.Held[T]`: an object of a class of annotated fields; it stays in the L1 of the
    core that made it."""

    cls: type

    def __call__(self, *values):
        """An object as a core makes it: every field 0, then __init__ (for the same
        lines run in Python)."""
        cls = typed_fields(self.cls)
        held = cls.__new__(cls)
        for name, kind in fields_of(self.cls).items():
            setattr(held, name, 0 if isinstance(kind, Scalar) else kind())
        held.__init__(*values)
        return held

    @property
    def name(self):
        return f"km.{spelling('held')}[{self.cls.__name__}]"

    @property
    def cxx(self):
        return self.cls.__name__

    @property
    def bytes(self):
        return sum(kind.bytes for kind in fields_of(self.cls).values())


@dataclass(frozen=True)
class Tiles:
    """`km.Tiles[n]`: n float32 tiles of a core's L1."""

    count: int

    @property
    def name(self):
        return f"km.{spelling('tile_values')}[{self.count}]"

    @property
    def bytes(self):
        return self.count * TILE_BYTES


@dataclass(frozen=True)
class Several:
    """`tuple[T, ...]`: the values a function returns together."""

    parts: tuple

    @property
    def name(self):
        return f"tuple[{', '.join(part.name for part in self.parts)}]"

    @property
    def cxx(self):
        return f"km::Several<{', '.join(part.cxx for part in self.parts)}>"


def parts_of(kind):
    """The types of the values `kind`, what a call gives, is taken apart into."""
    if isinstance(kind, Several):
        return kind.parts
    return (kind.element,) * kind.count if isinstance(kind, Array) else ()


MATRICES = [front.FORMATS[name] for name in ("bf16", "bfp8_b")]  # of a matrix


@dataclass(frozen=True)
class Matrix:
    """`km.Copies[km.bf16, rows, columns]`: a matrix the products of a batch method
    read, whole on each core that answers its questions; `vector`: one row, declared
    `km.Copies[km.bf16, columns]`."""

    format: front.Format
    rows: int
    columns: int
    vector: bool = False

    @property
    def shape(self):
        """Its values' shape in numpy."""
        return (self.columns,) if self.vector else (self.rows, self.columns)

    @property
    def tiles(self):
        """Its rows and columns of tiles."""
        return -(-self.rows // 32), -(-self.columns // 32)


def type_of(annotation):
    """The type an annotation gives a thread's value, or None when it is none."""
    if isinstance(annotation, Scalar | Array | Object | Tiles):
        return annotation
    if annotation is int or annotation is front.FORMATS["u32"]:
        return U32
    if annotation is float or annotation is front.FORMATS["fp32"]:
        return F32
    return None


@functools.cache
def typed_fields(cls):
    """`cls` with fields that keep their types where Python runs its lines: a word
    wraps, a float is a float32, an array is a copy."""
    kinds = fields_of(cls)

    def __setattr__(self, name, value):
        kind = kinds.get(name)
        if kind is U32:
            value = Word(value)
        elif kind is F32:
            value = np.float32(value)
        elif isinstance(kind, Array):
            value = kind(value)
        object.__setattr__(self, name, value)

    return type(cls.__name__, (cls,), {"__setattr__": __setattr__})


def fields_of(cls):
    """{field: type} of a held class: its annotations, in order."""
    fields = {}
    for name, annotation in inspect.get_annotations(cls).items():
        kind = type_of(annotation)
        if kind is None or isinstance(kind, Tiles):
            raise ProgramError(
                f"{cls.__name__}.{name}: {annotation!r} is no type of a held object's "
                f"field: km.{spelling('u32')}, km.{spelling('fp32')}, "
                f"km.{spelling('words')}[n], km.{spelling('floats')}[n] or a held "
                "object"
            )
        fields[name] = kind
    if not fields:
        raise ProgramError(
            f"{cls.__name__}: a held object's class declares its fields, "
            f"`count: km.{spelling('u32')}`, one a line in its body"
        )
    return fields


class Sized:
    """The spelling `km.Words[n]`: a type of a count."""

    def __init__(self, kind, make):
        self.kind, self.make = kind, make

    def __getitem__(self, count):
        if isinstance(count, front.Constant) and count.default is not None:
            count = count.default
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ProgramError(
                f"km.{spelling(self.kind)}[{count!r}]: a count, an int of 1 or more"
            )
        return self.make(count)


class Held:
    """`km.Held[T]`: an object of class T that stays in one core's L1."""

    def __class_getitem__(cls, held):
        if not isinstance(held, type):
            raise ProgramError(
                f"km.{spelling('held')}[{held!r}]: a class with annotated fields"
            )
        return Object(held)


@dataclass(frozen=True)
class Placed:
    """The annotation of a class's state: how it lives ("home", "copies" or
    "everywhere"), an element's type, how many indices."""

    kind: str
    type: object
    count: object  # an int, or a constant of the class


class Living:
    """The spelling `km.Home[T, n]` (`km.Copies`, `km.Everywhere` alike)."""

    def __init__(self, kind):
        self.kind = kind

    def __getitem__(self, key):
        said = f"km.{spelling(self.kind)}"
        if isinstance(key, tuple) and len(key) == 3:
            return self.matrix(said, *key)
        if not isinstance(key, tuple) or len(key) != 2:
            raise ProgramError(f"{said}[T, n]: an element's type and the count")
        kind, count = type_of(key[0]), key[1]
        if key[0] in MATRICES:
            return self.matrix(said, key[0], 1, count, vector=True)
        if kind is None or isinstance(kind, Object):
            raise ProgramError(
                f"{said}[{getattr(kind, 'name', repr(key[0]))}, ...]: an element is "
                f"km.{spelling('u32')}, "
                f"km.{spelling('fp32')}, km.{spelling('words')}[n], "
                f"km.{spelling('floats')}[n] or km.{spelling('tile_values')}[n]"
            )
        whole = isinstance(count, int) and not isinstance(count, bool) and count >= 1
        if not whole and not isinstance(count, front.Constant):
            raise ProgramError(
                f"{said}[T, {count!r}]: the count is an int of 1 or more or a "
                f"km.{spelling('constant')} of the class"
            )
        return Placed(self.kind, kind, count)

    def matrix(self, said, format_, rows, columns, vector=False):
        """`km.Copies[km.bf16, rows, columns]`, or km.bfp8_b."""
        sized = all(type(n) is int and n >= 1 for n in (rows, columns))
        if self.kind != "copies" or format_ not in MATRICES or not sized:
            other = (
                ": km.bfp8 has another exponent, which the matrix unit does not take "
                "beside bfloat16"
                if format_ == front.FORMATS["bfp8"]
                else ""
            )
            known = {id(value): f"km.{name}" for name, value in front.FORMATS.items()}
            raise ProgramError(
                f"{said}[{known.get(id(format_), repr(format_))}, {rows!r}, "
                f"{columns!r}]: a matrix is km.{spelling('copies')}[km.bf16, rows, "
                f"columns] or km.{spelling('copies')}[km.bfp8_b, rows, columns], two "
                f"ints{other}; rows of words or floats are "
                f"{said}[km.{spelling('floats')}[columns], rows]"
            )
        return Placed(self.kind, Matrix(format_, rows, columns, vector), 1)


@dataclass(frozen=True)
class Merge:
    """How an emitted value meets the one it lands on."""

    name: str


MERGES = {name: Merge(name) for name in ("add", "min", "max", "store")}


class HomeOptions:
    """`total: km.Home[km.u32, 1] = km.home(merge=km.add)`: how an emitted value meets
    the state, one of km.add, km.min, km.max, km.store or a method of the class."""

    def __init__(self, merge=MERGES["store"]):
        if not isinstance(merge, Merge) and not inspect.isfunction(merge):
            names = ", ".join(f"km.{name}" for name in MERGES)
            raise ProgramError(
                f"km.{spelling('home_options')}(merge={merge!r}): one of {names}, or a "
                "method of the class written above it, (old, new) to the merged value"
            )
        self.merge = merge


@dataclass(frozen=True)
class Place:
    """Where index i of a state lives among the parts: "block" (runs of indices),
    "cyclic" (i mod the parts) or "table" (a list, a rank an index)."""

    kind: str
    table: tuple = ()


BLOCK, CYCLIC = Place("block"), Place("cyclic")


def place_of(owner, name, given):
    """The make's rule for `name` as a Place: km.block, km.cyclic or a list of ranks."""
    if isinstance(given, Place):
        return given
    try:
        table = tuple(int(rank) for rank in given)
    except (TypeError, ValueError):
        raise ProgramError(
            f"{owner}: place of {name} is {given!r}; give "
            f"km.{spelling('place_block')}, km.{spelling('place_cyclic')} or a list "
            "with a rank for each index"
        ) from None
    return Place("table", table)


class ThreadMethod:
    """A method decorated with `km.thread`."""

    def __init__(self, function):
        self.function = function
        self.name = function.__name__
        self.owner = None

    def __set_name__(self, owner, name):
        self.name, self.owner = name, owner

    def __get__(self, program, owner=None):
        return self

    def __call__(self, *args, **kwargs):
        raise ProgramError(
            f"{self.name} is a thread: the compiler cuts it for the cores; start "
            f"threads with program.run({self.owner.__name__}.{self.name}, count, ...)"
        )


class BatchMethod:
    """A method decorated with `km.batch(n)`: asked, it is handed up to n questions of
    one packet together and gives as many answers."""

    def __init__(self, function, most):
        self.function, self.most = function, most
        self.name = function.__name__


def batch(most):
    if inspect.isfunction(most):
        said = f"km.{spelling('batch_questions')}"
        raise ProgramError(f"@{said} of {most.__name__}: write @{said}(32)")
    if isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= 32:
        raise ProgramError(
            f"km.{spelling('batch_questions')}({most!r}): the most questions together, "
            "1 to 32"
        )
    return lambda function: BatchMethod(function, most)


def word_only(kind):
    """A word of a thread, read by the compiler."""

    def call(*args, **kwargs):
        raise ProgramError(
            f"km.{spelling(kind)} is a word of a thread: write it in a "
            f"@km.{spelling('thread')} method of a class deriving km.Program"
        )

    call.__name__ = spelling(kind)
    return call


def exports():
    """The module-level names of `komorebi` for threads."""
    made = {
        "thread": ThreadMethod,
        "batch_questions": batch,
        **{NAME_OF[word]: word_only(NAME_OF[word]) for word in WORDS},
        "home": Living("home"),
        "copies": Living("copies"),
        "everywhere": Living("everywhere"),
        "home_options": HomeOptions,
        "held": Held,
        "words": Sized("words", lambda count: Array(U32, count)),
        "floats": Sized("floats", lambda count: Array(F32, count)),
        "tile_values": Sized("tile_values", Tiles),
        "question_rows": word_only("question_rows"),
        "place_block": BLOCK,
        "place_cyclic": CYCLIC,
        **{f"merge_{name}": merge for name, merge in MERGES.items()},
    }
    return {NAMES[kind].spelling: value for kind, value in made.items()}


# A word's row in the names table (`send` is a handler's too).
NAME_OF = {word: f"word_{word}" for word in WORDS}
