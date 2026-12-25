"""The indices of a regular thread's reads and writes: which of its names an expression
depends on, through the class's methods too, and its value for every thread and turn."""

import ast
import inspect
import linecache
import traceback

import numpy as np

from komorebi.dsl.compile.source import refuse, source_of
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.owner import self_name
from komorebi.errors import ProgramError

ROWS = 32  # of a tile


class Row:
    """`def source(self, row: km.Row, k)`: the parameter takes a tile index and stands
    for each of the tile's 32 rows in turn."""


class Outside:
    """`return km.outside`: no such row; its values are zeros."""

    def __repr__(self):
        return f"km.{spelling('no_row')}"


OUTSIDE = Outside()


def exports():
    """The module-level names of `komorebi` for regular threads."""
    return {spelling("tile_row"): Row, spelling("no_row"): OUTSIDE}


class RunTime(Exception):
    """An index reads state of the class: known only when the thread runs."""


class Split(Exception):
    """A test in an index is true for some threads and false for others."""

    def __init__(self, mask):
        super().__init__()
        self.mask = mask


def value_of(other):
    return other.value if isinstance(other, Index) else other


def counts(part):
    """Whether a part of a tile's index is a number."""
    return isinstance(part, Index | int | np.integer)


def gives(out):
    """What an index that is no row and column gives, for its refusal."""
    if not isinstance(out, tuple):
        return "one number" if counts(out) else "nothing"
    if len(out) == 2:
        return "no number for one of them"
    return f"{len(out)} values"


def binary(name):
    def operation(self, other):
        return Index(getattr(self.value, name)(value_of(other)))

    return operation


class Index:
    """An int of a thread's index arithmetic, for many threads at once. A test of it
    that they do not answer alike raises Split: each answer is then followed alone."""

    __hash__ = None

    def __init__(self, value):
        self.value = value

    for _name in ("add", "sub", "mul", "floordiv", "mod"):
        locals()[f"__{_name}__"] = binary(f"__{_name}__")
        locals()[f"__r{_name}__"] = binary(f"__r{_name}__")
    for _name in ("lt", "le", "gt", "ge", "eq", "ne", "and", "or"):
        locals()[f"__{_name}__"] = binary(f"__{_name}__")

    def __divmod__(self, other):
        return self // other, self % other

    def __neg__(self):
        return Index(-self.value)

    def __bool__(self):
        true = self.value != 0
        if true.all() or not true.any():
            return bool(true.all())
        raise Split(true)

    def __index__(self):
        first = self.value[0]
        if (self.value == first).all():
            return int(first)
        raise Split(self.value == first)


class Threads:
    """`self` of an index: the class's constants, ints and tuples, and its methods. A
    km.Row parameter of the method the thread calls is given each row of its tile; a
    method called from there, or by super(), is given what its caller gives."""

    def __init__(self, owner, row):
        self._owner, self._row, self._called = owner, row, False

    @property
    def __class__(self):  # super() in a method of the class
        return self._owner.cls

    def __getattr__(self, name):
        owner = self._owner
        if name in owner.constants:
            return owner.constants[name]
        if name not in owner.helpers:
            plain = getattr(owner.cls, name, None)
            if isinstance(plain, int | tuple):
                return plain
            raise RunTime(name)
        function = owner.helpers[name]

        def call(*args):
            rows = () if self._called else row_parameters(function)
            self._called = True
            named = list(inspect.signature(function).parameters)[1:]
            return function(
                self,
                *(
                    arg * ROWS + self._row if parameter in rows else arg
                    for parameter, arg in zip(named, args, strict=True)
                ),
            )

        return call


def row_parameters(function):
    """The names of a method's parameters annotated km.Row."""
    annotations = inspect.get_annotations(function)
    return {name for name, annotation in annotations.items() if annotation is Row}


def by_rows(owner, expression):
    """Whether an index calls a method that is asked row by row."""
    return any(
        isinstance(node, ast.Call)
        and self_name(node.func) in owner.helpers
        and row_parameters(owner.helpers[self_name(node.func)])
        for node in ast.walk(expression)
    )


def rows_of_a_base(owner, expression):
    """A method the index calls that takes a tile where the one it overrides, or calls,
    takes a km.Row: (its name, the other's), or None."""
    for node in ast.walk(expression):
        name = self_name(node.func) if isinstance(node, ast.Call) else None
        if name not in owner.helpers or row_parameters(owner.helpers[name]):
            continue
        for inner in ast.walk(source_of(owner.helpers[name])[0]):
            if not isinstance(inner, ast.Call):
                continue
            called, above = self_name(inner.func), ()
            if called in owner.helpers:
                above = (owner.helpers[called],)
            elif isinstance(inner.func, ast.Attribute) and "super()" in ast.unparse(
                inner.func.value
            ):
                called = inner.func.attr
                above = [vars(cls).get(called) for cls in owner.cls.__mro__]
            if any(row_parameters(each) for each in above if each is not None):
                return name, called
    return None


def depends(owner, expression, names):
    """Which of `names` the value of an index depends on: an argument of a method of the
    class counts when the method's lines use its parameter."""
    if isinstance(expression, ast.Name):
        return {expression.id} & names
    parts = list(ast.iter_child_nodes(expression))
    if isinstance(expression, ast.Call) and self_name(expression.func) in owner.helpers:
        definition = source_of(owner.helpers[self_name(expression.func)])[0]
        used = {
            node.id
            for line in definition.body
            for node in ast.walk(line)
            if isinstance(node, ast.Name)
        }
        named = [each.arg for each in definition.args.args[1:]]
        parts = [
            arg for arg, name in zip(expression.args, named) if name in used
        ]  # one not used is asked for nothing
    found = set()
    for part in parts:
        found |= depends(owner, part, names)
    return found


def values(owner, where, node, expression, names, given):
    """The (row, column) of index `expression` for every combination of `given` ({name:
    how many}): two arrays of one axis a name, and of one more, the tile's rows, where a
    method is asked row by row (row -1: outside)."""
    rows = by_rows(owner, expression)
    if mixed := rows_of_a_base(owner, expression):
        refuse(
            where,
            node,
            f"{mixed[0]} takes a tile and calls {mixed[1]}, which takes a "
            f"km.{spelling('tile_row')}",
            f"annotate the parameter of {mixed[0]} km.{spelling('tile_row')} too",
        )
    shape = (*given.values(), ROWS if rows else 1)
    places = np.indices(shape).reshape(len(shape), -1)
    found = np.empty((2, places.shape[1]), np.int64)
    code = compile(ast.Expression(expression), where.file, "eval")
    todo = [np.arange(places.shape[1])]
    while todo:
        some = todo.pop()
        *own, row = (Index(axis[some]) for axis in places)
        known = dict(zip(given, own))
        try:
            out = eval(code, names | known | {"self": Threads(owner, row)})
        except Split as split:
            todo += [some[split.mask], some[~split.mask]]
            continue
        except RunTime as read:
            at_run_time(where, node, read)
        if out is OUTSIDE:
            found[:, some] = -1
        elif isinstance(out, tuple) and len(out) == 2 and all(map(counts, out)):
            for axis, part in enumerate(out):
                found[axis, some] = value_of(part)
        else:
            refuse(
                where,
                node,
                "a tile's index is a row and a column, and this gives " + gives(out),
                f"give (row, column), or km.{spelling('no_row')} for no such row",
            )
    return found[0].reshape(shape), found[1].reshape(shape)


def at_run_time(where, node, read):
    """Refuses an index that reads the class's state, at the line that reads it."""
    frame = traceback.extract_tb(read.__traceback__)[-2]
    name = read.args[0]
    why = (
        f"self.{name} is read when the thread runs, so which threads share this tile "
        "is not known when the program is built: that is a moving thread"
    )
    instead = (
        f"make the index of the thread's own index, its loop and constants, or write "
        f"km.{spelling('word_go')}(self.X[i]) to where the value lives"
    )
    if frame.filename == where.file and frame.lineno == node.lineno:
        refuse(where, node, why, instead)
    text = linecache.getline(frame.filename, frame.lineno).strip()
    raise ProgramError(
        f"{where.cls}.{frame.name}, line {frame.lineno}, `{text}` (an index of line "
        f"{node.lineno}): {why}; {instead}"
    )
