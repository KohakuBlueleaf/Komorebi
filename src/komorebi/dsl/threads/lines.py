"""A thread's lines as C++: expressions with their types, statements, and the functions
and held objects they use. A line means what it means in Python or is refused; what only
the card can see (an index out of range, a division by zero) stops the run at its site.
"""

import ast
import inspect
import math
import operator
from dataclasses import dataclass

import numpy as np

from komorebi.dsl.compile.expressions import COMPARISONS, OPERATORS
from komorebi.dsl.compile.source import line_text
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import (
    F32,
    HALF,
    U32,
    Array,
    Object,
    Several,
    Tiles,
    fields_of,
    parts_of,
)
from komorebi.dsl.threads.graph import Function
from komorebi.dsl.threads.owner import (
    BITS,
    KINDS,
    MATH,
    element,
    km_name,
    returned,
    self_name,
)

WORD = 1 << 32
STACK_BYTES = 512  # a function's arrays: pack's CPU keeps them in its 4 KiB of memory
FOLDS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Div: operator.truediv,
    ast.LShift: operator.lshift, ast.RShift: operator.rshift, ast.Pow: operator.pow,
    ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
}  # fmt: skip
ARRAYS = f"write km.{spelling('words')}[n](...) or km.{spelling('floats')}[n](...)"
WAYS = {  # what to write for an expression no thread has, by its node
    ast.List: ARRAYS,
    ast.Tuple: ARRAYS,
    ast.Slice: "take the elements one by one, in a for over a range",
}
WRAPPING = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}


@dataclass(frozen=True)
class Value:
    """An expression: its C++ text and type, or the Python number it is."""

    text: str
    kind: object
    number: object = None


@dataclass(frozen=True)
class Site:
    """A line the card may stop at: what a fault there is."""

    error: type
    file: str
    line: int
    source: str
    why: str  # with {seen}, the value the card saw


def named_kind(value):
    """The name of a value's type, for a refusal."""
    return value.kind.name if value.kind else "a value of no known type"


def cxx(name):
    """A Python name in C++, where none is a keyword or a macro: `slot` slot_, a loop's
    own `turn@2` km_turn_2."""
    return "km_" + name.replace("@", "_") if "@" in name else f"{name}_"


def state_cxx(name):
    """The state self.`name` in C++, which no variable of a thread hides."""
    return f"km_self_{name}"


class Unit:
    """What a program's threads use, each lowered once: functions, held classes; and
    the sites of the lines the card may stop at."""

    def __init__(self, owner):
        self.owner = owner
        self.functions, self.structs, self.sites = {}, {}, []
        self.names, self.under = set(), []

    def site(self, where, error, why):
        """The number of a new site, 1 on, for the generated code."""
        function, node = where
        source = line_text(function.where, node)
        self.sites.append(Site(error, function.file, node.lineno, source, why))
        return len(self.sites)

    def function(self, function, caller, node, me=None):
        """The Lines of a Python function called at `node` of `caller`."""
        if function in self.functions:
            return self.functions[function]
        if function in self.under:
            caller.refuse(
                node,
                f"{function.__name__} calls itself, and a core's stack is small",
                "write a loop",
            )
        self.under.append(function)
        said = function.__module__.rpartition(".")[2]
        if me or function in self.owner.helpers.values():
            said = (me or self.owner).cls.__name__
        lines = FunctionLines(Function(self.owner, function, said, me), self)
        self.lowered(function, lines, said, me)
        self.under.remove(function)
        return lines

    def lowered(self, key, lines, said, me=None):
        lines.name = self.free_name(lines, said, me)
        lines.lower()
        self.functions[key] = lines

    def row(self, function, caller, node):
        """The Lines of a function that works out a matrix's row: its floats kept as
        bfloat16 from the start where it only sets them (RowLines)."""
        said = function.__module__.rpartition(".")[2]
        graph = Function(self.owner, function, said, None)
        made = row_made(graph)
        if made is None:
            return self.function(function, caller, node)
        graph.locals[made].type = Array(HALF, graph.locals[made].type.count)
        lines = RowLines(graph, self)
        lines.made = made
        self.lowered((function, HALF), lines, f"{said}_row")
        return lines

    def free_name(self, lines, said, me):
        """A C++ name no other function has."""
        if me:
            return f"km_{lines.f.name}"
        name = f"{said.strip('_')}_{lines.f.name}"
        while name in self.names:
            name += "_"
        self.names.add(name)
        return name

    def struct(self, cls):
        """The C++ name of a held class, its fields' classes noted before it."""
        for kind in fields_of(cls).values():
            if isinstance(kind, Object):
                self.struct(kind.cls)
        return self.structs.setdefault(cls, f"{cls.__name__}_{len(self.structs)}")

    def cxx(self, kind):
        return self.struct(kind.cls) if isinstance(kind, Object) else kind.cxx

    def source(self):
        """The C++ of the held classes and the functions."""
        out = []
        for cls, name in self.structs.items():
            out += ["", f"struct {name} {{  // {cls.__name__}"]
            out += [f"    {self.cxx(k)} {cxx(f)};" for f, k in fields_of(cls).items()]
            for lines in self.functions.values():
                if lines.f.me is not None and lines.f.me.cls is cls:
                    out.append(f"    {lines.head()};")
            out.append("};")
        free = [lines for lines in self.functions.values() if lines.f.me is None]
        out += ["", *(f"{lines.head()};" for lines in free)]
        for lines in self.functions.values():
            out += ["", *lines.whole()]
        return out


class Lines:
    """The C++ of one function's body, its names' types those of its graph `f`."""

    def __init__(self, function, unit):
        self.f, self.unit, self.owner = function, unit, unit.owner
        self.body, self.depth = [], 1
        self.reached = {id(node.statement) for node in function.nodes}
        self.temporaries = 0
        self.changes = False  # whether it changes an object it was given
        for local in function.locals.values():
            if isinstance(local.type, Object):
                unit.struct(local.type.cls)

    def refuse(self, node, why, instead):
        self.f.refuse(node, why, instead)

    def put(self, text):
        self.body.append("    " * self.depth + text)

    def temporary(self):
        self.temporaries += 1
        return f"km_{self.temporaries}"

    def site(self, node, error, why):
        return self.unit.site((self.f, node), error, why)

    # numbers and types

    def fold(self, node):
        """The Python number `node` is at the build, or None."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, int | float) else None
        if isinstance(node, ast.Name) and node.id not in self.f.locals:
            found = self.f.names.get(node.id)
            return found if isinstance(found, int | float) else None
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base, found = node.value.id, None
            if base == "self" and self.f.me is None:
                found = self.owner.constants.get(node.attr)
            elif base not in self.f.locals and inspect.ismodule(self.f.names.get(base)):
                found = getattr(self.f.names[base], node.attr, None)
            return found if isinstance(found, int | float) else None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            found = self.fold(node.operand)
            return None if found is None else -found
        if isinstance(node, ast.BinOp) and type(node.op) in FOLDS:
            left, right = self.fold(node.left), self.fold(node.right)
            if left is None or right is None:
                return None
            try:
                return FOLDS[type(node.op)](left, right)
            except (ArithmeticError, ValueError, TypeError) as error:
                why = f"{ast.unparse(node)}: {error.args[-1]}"
                self.refuse(node, why, "write another number")
        return None

    def number(self, node, number):
        kind = F32 if isinstance(number, float) else U32
        return Value("", kind, number)

    def fit(self, value, kind, node, what="this"):
        """The C++ text of `value` as a `kind`; refused where Python's value would not
        be the same."""
        if value.kind == kind == F32 or (kind == F32 and value.kind == U32):
            if value.number is not None:
                return float_text(value.number)
            return value.text if value.kind == F32 else f"float({value.text})"
        if value.kind == kind == U32:
            if value.number is None:
                return value.text
            if not 0 <= value.number < WORD:
                self.refuse(
                    node,
                    f"{value.number} is no 32-bit word: a word has no sign and wraps "
                    "at 2^32",
                    "write x - 1 for x + -1, or make it a float",
                )
            return f"{int(value.number)}u"
        if value.kind == kind and isinstance(kind, Array | Object | Several):
            return value.text
        given = named_kind(value)
        if kind == U32 and value.kind == F32:
            self.refuse(
                node,
                f"{what} is a word, and gets a float",
                "write int(...), which drops the fraction, or make it km.fp32",
            )
        self.refuse(
            node,
            f"{what} is {kind.name if kind else '?'}, and gets {given}",
            f"give it a {kind.name}" if kind else "write its type, name: T = value",
        )

    def scalar(self, value, node):
        """`value`, refused when it is an array or an object."""
        if value.kind not in (U32, F32):
            given = value.kind.name if value.kind else "no value"
            self.refuse(
                node,
                f"{ast.unparse(node)} is {given}, not a number",
                "work on its elements, one by one",
            )
        return value

    def word(self, node, what):
        """The text of an expression that must be a word."""
        return self.fit(self.scalar(self.value(node), node), U32, node, what)

    # expressions

    def value(self, node):
        number = self.fold(node)
        if number is not None:
            return self.number(node, number)
        method = getattr(self, f"value_{type(node).__name__.lower()}", None)
        if method is None:
            self.refuse(
                node,
                f"{ast.unparse(node)} is no expression of a thread",
                WAYS.get(
                    type(node),
                    "use numbers, names, elements, arithmetic, "
                    "comparisons and calls",
                ),
            )
        return method(node)

    def value_name(self, node):
        if node.id == "self" and self.f.me is not None:
            return Value("(*this)", self.f.me)
        local = self.f.locals.get(node.id)
        if local is None or local.type is None:
            self.refuse(
                node,
                f"{node.id} is no number, no name of this function",
                "pass it, or make it a constant of the class or the module",
            )
        if local.place:
            return Value(f"{state_cxx(local.home)}({cxx(node.id)})", local.type)
        return Value(cxx(node.id), local.type)

    def value_attribute(self, node):
        if self.f.me is None and self_name(node) in self.owner.declared:
            return Value("0u", U32)  # the make gives it; the class's check has none
        base = self.object_of(node)
        kind = fields_of(base.kind.cls).get(node.attr)
        if kind is None:
            self.refuse(
                node,
                f"{base.kind.cls.__name__} has no field {node.attr}",
                f"declare it in the class's body, {node.attr}: km.{spelling('u32')}",
            )
        return Value(f"{base.text}.{cxx(node.attr)}", kind)

    def object_of(self, node):
        """The held object whose field or method `node` (an attribute) names."""
        named = isinstance(node.value, ast.Name) and node.value.id == "self"
        if named and self.f.me is None:
            self.refuse(
                node,
                f"self.{node.attr} is no constant, and a state is named with its index",
                f"write self.{node.attr}[i], or declare it a km.{spelling('constant')}",
            )
        base = self.value(node.value)
        if not isinstance(base.kind, Object):
            self.refuse(
                node,
                f"{ast.unparse(node.value)} is {named_kind(base)}, which has no "
                f".{node.attr}",
                "name a held object's field, or write len(...) for an array's length",
            )
        return base

    def value_subscript(self, node):
        return self.element_of(node)

    def element_of(self, node):
        """An element, as a value or a place to set."""
        found = element(self.owner, node) if self.f.me is None else None
        if found is not None:
            return self.placed(node, *found)
        base = self.value(node.value)
        if isinstance(base.kind, Several):
            place, count = self.fold(node.slice), len(base.kind.parts)
            if place not in range(count):
                self.refuse(
                    node,
                    f"{ast.unparse(node.slice)} is none of the {count} values of "
                    f"{ast.unparse(node.value)}",
                    f"write a number, 0 to {count - 1}, or a, b = "
                    f"{ast.unparse(node.value)}",
                )
            return Value(f"km::value_of<{place}>({base.text})", base.kind.parts[place])
        if not isinstance(base.kind, Array):
            self.refuse(
                node,
                f"{ast.unparse(node.value)} is {named_kind(base)}, which has no "
                "elements",
                f"write {ast.unparse(node.value)} alone, or make it a "
                f"km.{spelling('words')}[n] or a km.{spelling('floats')}[n]",
            )
        at = self.index(node, node.slice, base.kind.count)
        return Value(f"{base.text}[{at}]", base.kind.element)

    def placed(self, node, name, index):
        """An element of a state. A home's index was checked where the thread went."""
        placed = self.owner.placed[name]
        if placed.kind != "everywhere" and not self.stands():
            self.refuse(
                node,
                f"self.{name} is read in a method, which may run on another core",
                "read it in the thread, where it stands, and pass the value",
            )
        if placed.kind == "everywhere":
            count = self.owner.count(name)
            at = self.index(node, index, count if count is not None else WORD)
        else:
            at = self.word(index, "an index")
        return Value(f"{state_cxx(name)}({at})", placed.type)

    def stands(self):
        """Whether these are a thread's own lines, which stand where it went."""
        return False

    def index(self, node, index, count):
        """The text of an index of `count` elements, in range."""
        number = self.fold(index)
        if number is not None and not (isinstance(number, int) and 0 <= number < count):
            self.refuse(
                node,
                f"{ast.unparse(index)} is no index of {count} elements",
                f"an index is a word, 0 to {count - 1}",
            )
        text = self.word(index, "an index")
        if number is not None:
            return text
        why = f"index {{seen}} of {count:,} elements"
        return f"km::index({text}, {count}u, {self.site(node, IndexError, why)})"

    def value_unaryop(self, node):
        if isinstance(node.op, ast.Not):
            return Value(f"uint32_t({self.truth(node)})", U32)
        value = self.scalar(self.value(node.operand), node.operand)
        if isinstance(node.op, ast.UAdd):
            return value
        if isinstance(node.op, ast.Invert) and value.kind == U32:
            return Value(f"(~{self.fit(value, U32, node)})", U32)
        if value.kind == U32:
            self.refuse(
                node,
                "a word has no sign",
                "write 0 - x for its wrapped value, or float(x)",
            )
        return Value(f"(-{value.text})", F32)

    def value_compare(self, node):
        return Value(f"uint32_t({self.truth(node)})", U32)

    def value_boolop(self, node):
        for part in node.values:
            if not isinstance(part, ast.Compare | ast.BoolOp) and not (
                isinstance(part, ast.UnaryOp) and isinstance(part.op, ast.Not)
            ):
                self.refuse(
                    node,
                    f"{ast.unparse(node)} is one of its values in Python, not 0 or 1",
                    f"write {ast.unparse(part)} != 0, or a if ... else b",
                )
        return Value(f"uint32_t({self.truth(node)})", U32)

    def value_ifexp(self, node):
        ways = [self.value(node.body), self.value(node.orelse)]
        kind = ways[0].kind if ways[0].kind == ways[1].kind else F32
        one, other = (
            self.fit(way, kind, part)
            for way, part in zip(ways, (node.body, node.orelse), strict=True)
        )
        return Value(f"({self.truth(node.test)} ? {one} : {other})", kind)

    def value_binop(self, node):
        left = self.scalar(self.value(node.left), node.left)
        right = self.scalar(self.value(node.right), node.right)
        return self.operation(node, node.op, left, right, node.right)

    def operation(self, node, op, left, right, divisor):
        """left op right as Python's, words wrapping at 2^32."""
        said = ast.unparse(node)
        if isinstance(op, ast.Div) or F32 in (left.kind, right.kind):
            a, b = (self.fit(value, F32, node) for value in (left, right))
            if isinstance(op, ast.Div):
                return self.quotient(a, b, right.number)
            if type(op) in WRAPPING:
                return Value(f"({a} {WRAPPING[type(op)]} {b})", F32)
            if isinstance(op, ast.FloorDiv):
                return Value(f"km::floored({a}, {b})", F32)
            if isinstance(op, ast.Mod):
                return Value(f"km::remainder({a}, {b})", F32)
            self.refuse(
                node, f"{said} is an operation of words", "write int(...) first"
            )
        if type(op) not in OPERATORS:
            self.refuse(node, f"{said} is no operation of a thread", "write it out")
        a, b = (self.fit(value, U32, node) for value in (left, right))
        if isinstance(op, ast.FloorDiv | ast.Mod):
            if right.number == 0:
                self.refuse(node, f"{said} divides by zero", "another divisor")
            if right.number is None:
                call = "divided" if isinstance(op, ast.FloorDiv) else "remainder"
                why = f"{{seen}} divided by {ast.unparse(divisor)}, which is 0"
                site = self.site(node, ZeroDivisionError, why)
                return Value(f"km::{call}({a}, {b}, {site})", U32)
        if isinstance(op, ast.LShift | ast.RShift) and not (
            right.number is not None and right.number < 32
        ):
            call = "left" if isinstance(op, ast.LShift) else "right"
            return Value(f"km::{call}({a}, {b})", U32)
        return Value(f"({a} {OPERATORS[type(op)]} {b})", U32)

    @staticmethod
    def quotient(a, b, number):
        """a / b, by a power of two the product it is."""
        size, power = math.frexp(number or 0)
        if abs(size) == 0.5 and abs(power) < 126:
            return Value(f"({a} * {float_text(1 / number)})", F32)
        return Value(f"km::quotient({a}, {b})", F32)

    def truth(self, node):
        """The C++ condition of an expression Python takes for true or false."""
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return f"!({self.truth(node.operand)})"
        if isinstance(node, ast.BoolOp):
            sign = " && " if isinstance(node.op, ast.And) else " || "
            return "(" + sign.join(self.truth(part) for part in node.values) + ")"
        if isinstance(node, ast.Compare):
            return self.compared(node)
        value = self.scalar(self.value(node), node)
        if value.number is not None:
            return "true" if value.number else "false"
        return f"({value.text} != {'0u' if value.kind == U32 else '0.0f'})"

    def compared(self, node):
        parts = [node.left, *node.comparators]
        found = []
        for op, left, right in zip(node.ops, parts, parts[1:], strict=False):
            if type(op) not in COMPARISONS:
                self.refuse(
                    node, f"{ast.unparse(node)} compares no numbers", "use ==, <, ..."
                )
            one = self.scalar(self.value(left), left)
            other = self.scalar(self.value(right), right)
            kind = F32 if F32 in (one.kind, other.kind) else U32
            found.append(
                f"({self.fit(one, kind, left)} {COMPARISONS[type(op)]} "
                f"{self.fit(other, kind, right)})"
            )
        return found[0] if len(found) == 1 else "(" + " && ".join(found) + ")"

    # calls

    def value_call(self, node):
        if node.keywords or any(isinstance(arg, ast.Starred) for arg in node.args):
            self.refuse(
                node, "a call by keyword or with *", "give the values in their order"
            )
        function = node.func
        if isinstance(function, ast.Subscript):
            return self.made_array(node)
        found = self.callee(node)
        if found is not None:
            lines, held = found
            on = "" if held is None else self.object_of(function).text + "."
            return self.called(node, lines, on)
        if km_name(function) in KINDS:
            if KINDS[km_name(function)] == F32:
                return self.call_float(node)
            value = self.call_int(node)
            if value.number is not None:
                return self.number(node, value.number % WORD)
            return value
        if isinstance(function, ast.Attribute) and function.attr in BITS:
            return self.bits(node)
        base = isinstance(function, ast.Attribute) and ast.unparse(function.value)
        if isinstance(function, ast.Name) and function.id not in self.f.names:
            built_in = getattr(self, f"call_{function.id}", None)
            if built_in is not None:
                return built_in(node)
        elif base == "math" and function.attr in MATH and len(node.args) == 1:
            x = self.fit(self.scalar(self.value(node.args[0]), node), F32, node)
            return Value(f"{MATH[function.attr]}({x})", F32)
        self.refuse(
            node,
            f"{ast.unparse(function)} is nothing a core can call",
            "call a Python function of numbers, a method of the class or of a held "
            "object, min, max, abs, int, float, len, a word's bit_count or "
            f"bit_length, or math.{', math.'.join(MATH)}",
        )

    def callee(self, node):
        """(the Lines of the function a call names, the held object it is a method of or
        None); None when it names none."""
        function = node.func
        if isinstance(function, ast.Name) and function.id not in self.f.locals:
            found = self.f.names.get(function.id)
            if inspect.isfunction(found):
                return self.unit.function(found, self, node), None
        if not isinstance(function, ast.Attribute) or km_name(function):
            return None
        name = self_name(function) if self.f.me is None else None
        if name is not None:
            helper = self.owner.helpers.get(name)
            return helper and (self.unit.function(helper, self, node), None)
        kind = self.f.typing.of(function.value)
        if isinstance(kind, Object):
            method = getattr(kind.cls, function.attr, None)
            if inspect.isfunction(method):
                return self.unit.function(method, self, node, kind), function.value
            return None
        module = self.f.names.get(ast.unparse(function.value))
        found = getattr(module, function.attr, None)
        if inspect.ismodule(module) and inspect.isfunction(found):
            return self.unit.function(found, self, node), None
        return None

    def changed_by(self, node):
        """The objects (expressions) a call changes."""
        if not isinstance(node, ast.Call) or isinstance(node.func, ast.Subscript):
            return []
        found = self.callee(node)
        if found is None or not found[0].changes:
            return []
        lines, held = found
        given = zip(lines.f.arguments(), node.args, strict=False)
        return [each for each in [held] if each is not None] + [
            argument
            for parameter, argument in given
            if isinstance(lines.f.locals[parameter.arg].type, Object)
        ]

    def called(self, node, lines, on=""):
        """The call of a lowered function: its arguments as its parameters' types."""
        takes = lines.f.arguments()
        if len(takes) != len(node.args):
            self.refuse(
                node,
                f"{lines.f.name} takes {len(takes)} value(s), {len(node.args)} given",
                f"give {', '.join(each.arg for each in takes) or 'none'}",
            )
        given = []
        for parameter, argument in zip(takes, node.args, strict=True):
            kind = lines.f.locals[parameter.arg].type
            what = f"{lines.f.name}'s {parameter.arg}"
            given.append(self.fit(self.value(argument), kind, argument, what))
        for each in self.changed_by(node):
            self.changed(each)
        return Value(f"{on}{lines.name}({', '.join(given)})", lines.returns)

    def changed(self, node):
        """Notes that an object given to this function changes."""
        while isinstance(node, ast.Attribute | ast.Subscript):
            node = node.value
        if isinstance(node, ast.Name) and (
            node.id == "self" or node.id in self.f.taken()
        ):
            self.changes = True

    def made_array(self, node):
        """km.Words[n](...): n values, a copy of one array's, or none: zeros."""
        kind = self.f.typing.of(node)
        if not isinstance(kind, Array):
            self.refuse(
                node,
                f"{ast.unparse(node.func)} makes no array",
                f"write km.{spelling('words')}[n](...)",
            )
        if not node.args:
            return Value(f"{kind.cxx}{{}}", kind)
        if len(node.args) == 1 and kind.count > 1:
            value = self.value(node.args[0])
            if value.kind == kind:
                return Value(f"{kind.cxx}({value.text})", kind)
        if len(node.args) != kind.count:
            self.refuse(
                node,
                f"{kind.name} has {kind.count} elements, {len(node.args)} given",
                "give a value for each, one array to copy, or nothing for zeros",
            )
        parts = ", ".join(
            self.fit(self.scalar(self.value(arg), arg), kind.element, arg, "an element")
            for arg in node.args
        )
        return Value(f"{kind.cxx}{{{{{parts}}}}}", kind)

    def one(self, node):
        if len(node.args) != 1:
            self.refuse(node, f"{ast.unparse(node)} takes one value", "give it one")
        return self.value(node.args[0])

    def bits(self, node):
        """`x.bit_count()` or `x.bit_length()` of a word."""
        if node.args:
            self.refuse(node, f"{ast.unparse(node)} takes no value", "leave it out")
        text = self.word(node.func.value, f"what {node.func.attr} counts in")
        return Value(f"km::{BITS[node.func.attr]}({text})", U32)

    def call_int(self, node):
        value = self.scalar(self.one(node), node)
        if value.number is not None:
            return self.number(node, int(value.number))
        return value if value.kind == U32 else Value(f"km::whole({value.text})", U32)

    def call_float(self, node):
        return Value(self.fit(self.scalar(self.one(node), node), F32, node), F32)

    def call_abs(self, node):
        value = self.scalar(self.one(node), node)
        text = self.fit(value, value.kind, node)
        return Value(
            text if value.kind == U32 else f"km::magnitude({text})", value.kind
        )

    def call_len(self, node):
        value = self.one(node)
        if not isinstance(value.kind, Array):
            self.refuse(
                node,
                f"{ast.unparse(node.args[0])} is {named_kind(value)}, which has no "
                "length",
                f"give it a km.{spelling('words')}[n] or a km.{spelling('floats')}[n]",
            )
        return self.number(node, value.kind.count)

    def call_min(self, node):
        call = "km::least" if node.func.id == "min" else "km::most"
        if len(node.args) < 2:
            self.refuse(
                node,
                f"{ast.unparse(node)} takes two numbers or more",
                f"write {node.func.id}(a, b), or for an array's values a loop",
            )
        values = [self.scalar(self.value(arg), arg) for arg in node.args]
        kind = F32 if any(value.kind == F32 for value in values) else U32
        first, *rest = (
            self.fit(value, kind, arg)
            for value, arg in zip(values, node.args, strict=True)
        )
        for each in rest:
            first = f"{call}<{kind.cxx}>({first}, {each})"
        return Value(first, kind)

    call_max = call_min

    # statements

    def block(self, body):
        for statement in body:
            self.statement(statement)

    def inside(self, body):
        self.depth += 1
        self.block(body)
        self.depth -= 1

    def statement(self, s):
        if isinstance(s, ast.Break | ast.Continue):
            self.put("break;" if isinstance(s, ast.Break) else "continue;")
            return
        if id(s) not in self.reached:  # no way leads here, or nothing to do
            return
        self.once(s)
        if isinstance(s, ast.If):
            self.put(f"if ({self.truth(s.test)}) {{")
            self.inside(s.body)
            if s.orelse:
                self.put("} else {")
                self.inside(s.orelse)
            self.put("}")
        elif isinstance(s, ast.While):
            self.put(f"while ({self.truth(s.test)}) {{")
            self.inside(s.body)
            self.put("}")
        elif isinstance(s, ast.For):
            self.loop(s)
        elif isinstance(s, ast.Return):
            self.return_(s)
        elif isinstance(s, ast.Expr):
            if not isinstance(s.value, ast.Call):
                self.refuse(
                    s, "a value nobody takes", "give it a name, or leave it out"
                )
            self.put(f"{self.value(s.value).text};")
        elif isinstance(s, ast.AugAssign):
            self.augmented(s)
        else:
            self.assign(s)

    def once(self, s):
        """Refuses a line whose meaning hangs on the order of its calls: one that
        changes an object, beside another use of that object."""
        parts = [s]
        if isinstance(s, ast.If | ast.While | ast.For):
            parts = [s.iter if isinstance(s, ast.For) else s.test]
        items = [item for part in parts for item in ast.walk(part)]
        for call in items:
            for each in self.changed_by(call):
                while isinstance(each, ast.Attribute):
                    each = each.value
                within = {id(item) for item in ast.walk(call)}
                for item in items:
                    beside = (
                        isinstance(item, ast.Name)
                        and item.id == each.id
                        and id(item) not in within
                        and not self.only_set(s, item)
                    )
                    inside = id(item) in within and item is not call
                    if beside or (inside and self.changed_by(item)):
                        self.refuse(
                            s,
                            f"{ast.unparse(call)} changes {each.id}, which this line "
                            "uses beside it: the order would matter",
                            "write each call on a line of its own",
                        )

    @staticmethod
    def only_set(s, name):
        """Whether `name` stands in line `s` as the object whose field is set."""
        return isinstance(s, ast.Assign) and any(
            isinstance(target, ast.Attribute) and target.value is name
            for target in s.targets
        )

    def loop(self, s):
        if getattr(s, "turn", None) is None:
            self.refuse(s, "a loop over no range", "write for i in range(n)")
        turn = cxx(s.turn)
        first = self.word(s.first, "a range's start")
        last = self.word(s.last, "a range's end")
        if s.end is not None:
            self.put(f"{cxx(s.end)} = {last};")
            last = cxx(s.end)
        self.put(f"for ({turn} = {first}; {turn} < {last}; {turn}++) {{")
        self.inside(s.body)
        self.put("}")

    def assign(self, s):
        targets = s.targets if isinstance(s, ast.Assign) else [s.target]
        if isinstance(targets[0], ast.Tuple) and isinstance(s.value, ast.Call):
            self.take_apart(s, targets[0].elts)
            return
        pairs = []
        for target in targets:
            if isinstance(target, ast.Tuple):
                pairs += zip(target.elts, s.value.elts, strict=True)
            else:
                pairs.append((target, s.value))
        if len(pairs) == 1:
            target, value = pairs[0]
            if isinstance(target, ast.Name) and not self.f.locals[target.id].type:
                self.value(value)  # which says better why it has no type
            text, kind = self.place(target)
            if isinstance(kind, Object):
                self.make_object(s, target, value, text)
            else:
                self.put(f"{text} = {self.given(s, target, value, kind)};")
            return
        self.put("{")
        self.depth += 1
        sets = []
        for target, value in pairs:
            text, kind = self.place(target)
            name = self.temporary()
            given = self.given(s, target, value, kind)
            self.put(f"const {kind.cxx if kind else 'uint32_t'} {name} = {given};")
            sets.append(f"{text} = {name};")
        for each in sets:
            self.put(each)
        self.depth -= 1
        self.put("}")

    def take_apart(self, s, targets):
        """`a, b = f(x)`: one call, then its values from left to right."""
        value, name = self.value(s.value), self.temporary()
        several = isinstance(value.kind, Several)
        self.put("{")
        self.depth += 1
        self.put(f"const {value.kind.cxx} {name} = {value.text};")
        for k, (target, part) in enumerate(
            zip(targets, parts_of(value.kind), strict=True)
        ):
            given = Value(
                f"km::value_of<{k}>({name})" if several else f"{name}[{k}]", part
            )
            text, kind = self.place(target)
            self.put(f"{text} = {self.fit(given, kind, s, ast.unparse(target))};")
        self.depth -= 1
        self.put("}")

    def place(self, target):
        """(C++ text, type) of what a target sets; a view's type is None: its index."""
        if isinstance(target, ast.Name):
            local = self.f.locals[target.id]
            if local.type is None:
                self.refuse(
                    target,
                    f"{target.id}'s line does not say its type",
                    f"write {target.id}: T = ...",
                )
            return cxx(target.id), None if local.place else local.type
        if not isinstance(target, ast.Subscript | ast.Attribute):
            self.refuse(target, f"{ast.unparse(target)} is not set", "set a name")
        place = (
            self.element_of(target)
            if isinstance(target, ast.Subscript)
            else self.value_attribute(target)
        )
        self.changed(target)
        return place.text, place.kind

    def given(self, s, target, value, kind):
        """The C++ text of what `target`, a `kind`, gets."""
        if kind is not None:
            return self.fit(self.value(value), kind, s, ast.unparse(target))
        if isinstance(value, ast.Name):  # a view: the index of its place
            return cxx(value.id)
        return self.word(element(self.owner, value)[1], "an index")

    def make_object(self, s, target, value, text):
        self.refuse(
            s,
            f"{ast.unparse(target)} is a held object, and a core's stack is small",
            f"make it in the thread, x: km.{spelling('held')}[T] = T(), and pass it",
        )

    def augmented(self, s):
        text, kind = self.place(s.target)
        plain = isinstance(s.target, ast.Name)
        name = text if plain else self.temporary()
        left = self.scalar(Value(name, kind), s.target)
        right = self.scalar(self.value(s.value), s.value)
        said = ast.copy_location(ast.BinOp(s.target, s.op, s.value), s)
        result = self.operation(said, s.op, left, right, s.value)
        line = f"{name} = {self.fit(result, kind, s, ast.unparse(s.target))};"
        self.put(line if plain else f"{{ {kind.cxx}& {name} = {text}; {line} }}")

    def return_(self, s):
        raise NotImplementedError

    def locals_(self, skipped=()):
        """The declarations of the function's names, all at its start."""
        arrays = 0
        for name, local in self.f.locals.items():
            if name in skipped or local.type is None:
                continue
            if isinstance(local.type, Tiles):
                self.refuse(
                    self.f.definition,
                    f"{name} is tiles, which a function holds none",
                    "",
                )
            kind = "uint32_t" if local.place else self.unit.cxx(local.type)
            arrays += local.bytes if isinstance(local.type, Array) else 0
            if arrays > STACK_BYTES:
                self.refuse(
                    self.f.definition,
                    f"{self.f.name} keeps {arrays} B of arrays, {STACK_BYTES} at most "
                    "in a core's stack",
                    f"keep {name} in a home or in a km.{spelling('held')} object",
                )
            yield f"    {kind} {cxx(name)}{{}};"


class FunctionLines(Lines):
    """A helper function's, or a held object's method's."""

    def lower(self):
        function = self.f.function
        self.returns = self.result()
        annotated = inspect.get_annotations(function).get("return")
        if annotated is not None and self.returns is None:
            self.refuse(
                self.f.definition,
                f"-> {ast.unparse(self.f.definition.returns)} is no type of a value",
                f"write -> km.{spelling('u32')}, km.{spelling('fp32')} or an array's, "
                "or tuple[...] of them",
            )
        for argument in self.f.arguments():
            kind = self.f.locals[argument.arg].type
            if not isinstance(kind, Array | Object):
                continue
            for node in self.f.nodes:
                if argument.arg in node.defs:
                    self.refuse(
                        node.statement,
                        f"{argument.arg} is the caller's, and gets another value here",
                        "give the new value another name",
                    )
        for node in self.f.nodes:
            falls = self.f.end in node.next and not isinstance(
                node.statement, ast.Return
            )
            if falls and self.returns is not None:
                self.refuse(
                    node.statement,
                    f"{self.f.name} may end after this line without its "
                    f"{self.returns.name}",
                    "write a return after it",
                )
        self.block(self.f.definition.body)

    def result(self):
        return returned(self.f.function)

    def return_(self, s):
        if s.value is None:
            if self.returns is not None:
                self.refuse(s, "a return without a value", "return one")
            self.put("return;")
            return
        if isinstance(s.value, ast.Tuple):
            self.returns_several(s, s.value.elts)
            return
        if self.returns is None:
            self.refuse(
                s,
                f"{self.f.name} returns a value, and its line does not say its type",
                f"write def {self.f.name}(...) -> km.{spelling('u32')}, or its type",
            )
        self.put(f"return {self.given_back(s, s.value, self.returns)};")

    def returns_several(self, s, values):
        """`return a, b`."""
        kinds = [self.f.typing.of(value) for value in values]
        if len(parts_of(self.returns)) != len(values) or isinstance(
            self.returns, Array
        ):
            said = ", ".join(getattr(kind, "name", "T") for kind in kinds)
            gives = self.returns.name if self.returns else "no type"
            self.refuse(
                s,
                f"{self.f.name} returns {len(values)} values here, and its line says "
                f"{gives}",
                f"write def {self.f.name}(...) -> tuple[{said}]",
            )
        arrays = [
            value.id
            for value, kind in zip(values, kinds, strict=True)
            if isinstance(value, ast.Name) and isinstance(kind, Array)
        ]
        for name in arrays:
            if arrays.count(name) > 1:
                kind = self.f.locals[name].type.name
                self.refuse(
                    s,
                    f"{name} is returned twice, and is one array in Python",
                    f"write {kind}({name}) for one of them, a copy",
                )
        given = [
            self.given_back(s, value, kind)
            for value, kind in zip(values, self.returns.parts, strict=True)
        ]
        self.put(f"return {self.returns.cxx}{{{', '.join(given)}}};")

    def given_back(self, s, node, kind):
        """The C++ text of a value returned as a `kind`."""
        value = self.value(node)
        if isinstance(value.kind, Array) and not self.own(node):
            self.refuse(
                s,
                f"{ast.unparse(node)} is an array of the caller's or of the "
                "program's, and Python would return that one",
                (
                    f"write return {value.kind.name}({ast.unparse(node)}), a copy"
                    if node is s.value
                    else f"write {value.kind.name}({ast.unparse(node)}) for it, a copy"
                ),
            )
        return self.fit(value, kind, s, self.f.name)

    def own(self, node):
        """Whether an array is this function's own: made here, under no other name."""
        if isinstance(node, ast.Name):
            local = self.f.locals.get(node.id)
            return node.id not in self.f.taken() and local and not local.copied
        return isinstance(node, ast.Call)

    def head(self, scope=""):
        """The function's declaration."""
        takes = []
        for argument in self.f.arguments():
            kind = self.f.locals[argument.arg].type
            name = self.unit.cxx(kind)
            if isinstance(kind, Object):
                name += "&"
            elif isinstance(kind, Array):
                name = f"const {name}&"
            takes.append(f"{name} {cxx(argument.arg)}")
        gives = self.unit.cxx(self.returns) if self.returns else "void"
        free = "" if self.f.me else "inline "
        return f"{free}{gives} {scope}{self.name}({', '.join(takes)})"

    def whole(self):
        scope = f"{self.unit.cxx(self.f.me)}::" if self.f.me else ""
        head = self.head(scope)
        return [
            f"// {self.f.where.cls}.{self.f.name}",
            ("inline " if self.f.me else "") + head + " {",
            *self.locals_(self.f.taken()),
            *self.body,
            "}",
        ]


class RowLines(FunctionLines):
    """A function whose floats, the array `made`, are a row of a bfloat16 matrix."""

    def result(self):
        return self.f.locals[self.made].type

    def given(self, s, target, value, kind):
        if isinstance(target, ast.Name) and target.id == self.made:
            return f"{kind.cxx}{{}}"
        if kind != HALF:
            return super().given(s, target, value, kind)
        found = self.value(value)
        word = found.kind == U32 and found.number is None
        return (
            f"km::half({self.fit(found, U32 if word else F32, s, ast.unparse(target))})"
        )


def row_made(f):
    """The name of the zeros `f` makes, sets one by one and returns, if it does no more
    with them; else None."""
    ends = [n.value for n in ast.walk(f.definition) if isinstance(n, ast.Return)]
    names = {end.id if isinstance(end, ast.Name) else None for end in ends}
    name = names.pop() if len(names) == 1 else None
    kind = f.locals[name].type if name in f.locals else None
    given = [argument.arg for argument in f.arguments()]
    if not isinstance(kind, Array) or kind.element != F32 or name in given:
        return None
    plain = {id(end) for end in ends}
    for s in ast.walk(f.definition):
        if not isinstance(s, ast.Assign) or len(s.targets) != 1:
            continue
        target = s.targets[0]
        if isinstance(target, ast.Subscript):
            plain.add(id(target.value))
        elif isinstance(s.value, ast.Call) and not s.value.args:  # km.Floats[n]()
            plain.add(id(target))
    uses = [n for n in ast.walk(f.definition) if isinstance(n, ast.Name)]
    return name if all(id(n) in plain for n in uses if n.id == name) else None


def float_text(number):
    """A Python number as the C++ float nearest it."""
    single = np.float32(number)
    if not np.isfinite(single):
        return (
            '__builtin_nanf("")'
            if np.isnan(single)
            else ("__builtin_inff()" if single > 0 else "-__builtin_inff()")
        )
    text = str(single)
    text = text if "." in text or "e" in text else text + ".0"
    return f"({text}f)" if text.startswith("-") else f"{text}f"
