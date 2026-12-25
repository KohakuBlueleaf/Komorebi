"""A class with threads as the compiler reads it: its state, threads, helpers and
constants, and the type of an expression of a thread's lines."""

import ast
import inspect
import typing

from komorebi.dsl.compile.expressions import OPERATORS
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import (
    F32,
    U32,
    Array,
    BatchMethod,
    HomeOptions,
    Living,
    Matrix,
    Object,
    Placed,
    Scalar,
    Several,
    ThreadMethod,
    Tiles,
    fields_of,
    type_of,
)
from komorebi.errors import ProgramError

MATH = {"sqrt": "km::root", "floor": "km::floor_of", "exp": "__builtin_expf",
        "log": "__builtin_logf", "sin": "km::sine",
        "cos": "km::cosine"}  # fmt: skip
BITS = {"bit_count": "popcount", "bit_length": "bit_length"}  # a word's, in C++
KINDS = {spelling("u32"): U32, spelling("fp32"): F32}  # km.u32(x), km.fp32(x)
COMPARED = (ast.Compare, ast.BoolOp)


class Owner:
    """The class: `placed` its state by name, `threads`, `helpers` (plain methods),
    `batches`, `constants` (values by name: the defaults, or a made program's)."""

    def __init__(self, cls, constants=None):
        self.cls = cls
        self.placed, self.threads, self.helpers, self.batches = {}, {}, {}, {}
        self.matrices = {}
        self.merges, self.tile_functions = {}, {}
        for klass in reversed(cls.__mro__):
            for name, annotation in inspect.get_annotations(klass).items():
                if isinstance(annotation, Living):
                    said = f"km.{spelling(annotation.kind)}"
                    raise ProgramError(
                        f"{cls.__name__}.{name}: {said} alone; write {name}: "
                        f"{said}[T, n], an element's type and how many"
                    )
                if isinstance(annotation, Placed):
                    matrix = isinstance(annotation.type, Matrix)
                    (self.matrices if matrix else self.placed)[name] = annotation
            for name, value in vars(klass).items():
                for known in (self.threads, self.helpers, self.batches):
                    known.pop(name, None)  # a parent's of that name: the class's own
                if isinstance(value, ThreadMethod):
                    self.threads[name] = value
                elif isinstance(value, BatchMethod):
                    self.batches[name] = value
                elif isinstance(value, front.TileFunction):
                    self.tile_functions[name] = value
                elif isinstance(value, HomeOptions):
                    self.merges[name] = value.merge
                elif (
                    inspect.isfunction(value)
                    and not name.startswith("__")
                    and not value.__module__.startswith("komorebi.")
                ):
                    self.helpers[name] = value
        self.constants = dict(constants or {})
        self.declared = front.constants_of(cls)
        for name, declared in self.declared.items():
            if name not in self.constants and declared.default is not None:
                self.constants[name] = declared.default
        for name in self.merges:
            if name not in self.placed or self.placed[name].kind != "home":
                raise ProgramError(
                    f"{cls.__name__}.{name}: km.{spelling('home_options')}(merge=) is "
                    f"a km.{spelling('home')}'s; declare "
                    f"{name}: km.{spelling('home')}[T, n]"
                )

    def count(self, name):
        """How many indices state `name` has (None: a constant not given yet)."""
        count = self.placed[name].count
        if isinstance(count, front.Constant):
            return self.constants.get(count.name)
        return count

    def state(self, node):
        """The state `node` names (`self.X`), or None."""
        name = self_name(node)
        return name if name in self.placed else None


def names_known(owner, given):
    """Refuses a make's keyword that is no state and no constant of the class."""
    states = [*owner.placed, *owner.matrices]
    for name in given:
        if name not in states and name not in owner.declared:
            raise ProgramError(
                f"{owner.cls.__name__} has no state or constant {name} (its states: "
                f"{', '.join(states)}; its constants: "
                f"{', '.join(owner.declared) or 'none'})"
            )


def constants_known(cls, constants):
    """Refuses a make that leaves a constant without a value."""
    for name in front.constants_of(cls):
        if constants.get(name) is None:
            raise ProgramError(
                f"{cls.__name__}: the constant {name} has no value; give it to the "
                f"make, {name}=, or a default, {name} = km.{spelling('constant')}(...)"
            )


def no_host(cls, **given):
    """The `on_host()` of a class whose threads work on tiles."""
    raise ProgramError(
        f"{cls.__name__}: its threads work on tiles, and run on a card only; "
        "on_host() is for threads of words and floats"
    )


def self_name(node):
    """X of `self.X`, or None."""
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return node.attr
    return None


def km_name(node):
    """X of `km.X`, or None."""
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "km"
    ):
        return node.attr
    return None


def element(owner, node):
    """(state, index expression) of `self.X[i]`, X a state of the class; else None."""
    if isinstance(node, ast.Subscript):
        name = owner.state(node.value)
        if name is not None:
            return name, node.slice
    return None


def returned(function):
    """The type a function's `->` annotation gives, or None."""
    annotation = inspect.get_annotations(function).get("return")
    if typing.get_origin(annotation) is not tuple:
        return type_of(annotation)
    parts = tuple(type_of(part) for part in typing.get_args(annotation))
    kept = parts and all(isinstance(part, Scalar | Array) for part in parts)
    return Several(parts) if kept else None


class Typing:
    """The types of a function's expressions: `names` its module's, `types` its own
    names' so far (None: not known)."""

    def __init__(self, owner, names, types):
        self.owner, self.names, self.types = owner, names, types

    def program_name(self, node):
        """X of `self.X` where self is the program (in a held object's method it is the
        object, a name with a type)."""
        return None if "self" in self.types else self_name(node)

    def of(self, node):
        """The type of expression `node`, None when its lines do not tell."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int):  # a bool is one
                return U32
            return F32 if isinstance(node.value, float) else None
        if isinstance(node, ast.Name):
            if node.id in self.types:
                return self.types[node.id]
            return self.plain(self.names.get(node.id))
        if isinstance(node, COMPARED):
            return U32
        if isinstance(node, ast.UnaryOp):
            return U32 if isinstance(node.op, ast.Not) else self.of(node.operand)
        if isinstance(node, ast.IfExp):
            ways = self.of(node.body), self.of(node.orelse)
            return ways[0] if ways[0] == ways[1] else self.joined(*ways)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                return F32
            if type(node.op) not in OPERATORS:
                return None
            return self.joined(self.of(node.left), self.of(node.right))
        if isinstance(node, ast.Subscript):
            found = self.program_name(node.value) and element(self.owner, node)
            if found:
                return self.owner.placed[found[0]].type
            base = self.of(node.value)
            if isinstance(base, Tiles):
                return Tiles(1)
            if isinstance(base, Several):
                place = self.whole(node.slice)
                return base.parts[place] if place in range(len(base.parts)) else None
            return base.element if isinstance(base, Array) else None
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        return None

    @staticmethod
    def plain(value):
        """A module's int or float."""
        if isinstance(value, bool | int):
            return U32
        return F32 if isinstance(value, float) else None

    @staticmethod
    def joined(left, right):
        """The type of an operation of two: a float with a word is a float."""
        if left == right:
            return None if isinstance(left, Array | Object) else left
        if isinstance(left, Tiles) or isinstance(right, Tiles):
            return left if isinstance(left, Tiles) else right
        if {left, right} == {U32, F32}:
            return F32
        return None

    def attribute(self, node):
        name = self.program_name(node)
        if name is not None:
            return self.plain(self.owner.constants.get(name))
        base = self.of(node.value)
        if isinstance(base, Object):
            return fields_of(base.cls).get(node.attr)
        module = self.names.get(ast.unparse(node.value))
        found = getattr(module, node.attr, None) if inspect.ismodule(module) else None
        return self.plain(found)

    def array(self, node):
        """The type `km.Words[n]` or `km.Floats[n]` names, or None."""
        for kind, made in (("words", U32), ("floats", F32)):
            if km_name(node.value) == spelling(kind):
                count = self.whole(node.slice)
                return None if count is None else Array(made, count)
        return None

    def whole(self, node):
        """An int the build knows: a literal, a module's or the class's constant."""
        if isinstance(node, ast.Name):
            found = self.names.get(node.id)
        elif isinstance(node, ast.Constant):
            found = node.value
        else:
            found = self.owner.constants.get(self.program_name(node))
        return found if isinstance(found, int) else None

    def call(self, node):
        function = node.func
        if isinstance(function, ast.Name):
            if function.id in ("min", "max") and node.args:
                kinds = [self.of(arg) for arg in node.args]
                return self.joined(kinds[0], kinds[-1])
            if function.id in ("int", "len"):
                return U32
            if function.id == "abs" and node.args:
                return self.of(node.args[0])
            if function.id == "float":
                return F32
            named = self.names.get(function.id)
            if isinstance(named, front.TileFunction):
                return self.of(node.args[0]) if node.args else None
            if inspect.isclass(named) and inspect.get_annotations(named):
                return Object(named)
            return returned(named) if inspect.isfunction(named) else None
        if km_name(function) in KINDS:
            return KINDS[km_name(function)]
        if isinstance(function, ast.Subscript):  # km.Words[2](a, b)
            return self.array(function)
        name = self.program_name(function)
        if name in self.owner.tile_functions:
            return self.of(node.args[0]) if node.args else None
        if name is not None:
            helper = self.owner.helpers.get(name)
            return returned(helper) if helper is not None else None
        if ast.unparse(function) == f"km.{spelling('tile')}.{spelling('zeros')}":
            size = node.args[1] if len(node.args) > 1 else ast.Constant(1)
            count = self.whole(size)
            return None if count is None else Tiles(count)
        if isinstance(function, ast.Attribute):
            named = ast.unparse(function.value)
            module = self.names.get(named)
            if named == "math" and function.attr in MATH:
                return F32
            if inspect.ismodule(module):
                found = getattr(module, function.attr, None)
                return returned(found) if inspect.isfunction(found) else None
            base = self.of(function.value)
            if base == U32 and function.attr in BITS:
                return U32
            if isinstance(base, Object):
                method = getattr(base.cls, function.attr, None)
                return returned(method) if inspect.isfunction(method) else None
        return None
