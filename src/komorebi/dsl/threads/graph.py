"""A function of a thread's language as a graph: the steps of its lines, its names'
types, what is live at each. Threads, a class's helpers and held objects' methods are
read by it alike; a line no lowering could make right is refused."""

import ast
from dataclasses import dataclass, field

from komorebi.dsl.compile.source import Where, file_of, refuse, source_of
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import (
    F32,
    NAME_OF,
    U32,
    WORDS,
    Array,
    Object,
    Several,
    Tiles,
    parts_of,
    type_of,
)
from komorebi.dsl.threads.owner import (
    Typing,
    element,
    km_name,
    returned,
    self_name,
)

SIMPLE = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)
ASSIGNS = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For)
SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
          ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)  # fmt: skip
LEAVES = (ast.Return, ast.Break, ast.Continue)


@dataclass
class Local:
    """A name of the thread: its type, the line that made it; `place`: it is a view of
    that place, an element of state `home` (what it keeps is the place's index, a word);
    `copied`: {a state one of its lines copies an array out of: that place}."""

    name: str
    type: object = None
    line: int = 0
    annotated: bool = False
    place: str = ""
    home: str = ""
    copied: dict = field(default_factory=dict)

    @property
    def bytes(self):
        return U32.bytes if self.place else self.type.bytes

    @property
    def said(self):
        """The name as a report and a refusal say it."""
        kind, _, own = self.name.partition("@")
        return f"the loop's {kind} (line {self.line})" if own else self.name


@dataclass(eq=False)
class Node:
    """A step of the graph: the names it reads and sets, where it goes on."""

    statement: ast.stmt
    uses: set = field(default_factory=set)
    defs: set = field(default_factory=set)
    word: object = None  # the cut's Word of a thread's step
    role: str = ""  # a range loop's "start", "head" (its test) or "step"
    next: list = field(default_factory=list)
    before: set = field(default_factory=set)  # live at its start
    after: set = field(default_factory=set)  # live at its end
    here: frozenset | None = None  # the places the thread stands at, at its start

    @property
    def line(self):
        return self.statement.lineno


def word_of(node):
    """The word (go, emit, send, wait, ask) call `node` is, or None."""
    if isinstance(node, ast.Call):
        name = km_name(node.func)
        for word in WORDS:
            if name == spelling(NAME_OF[word]):
                return word
    return None


def names(node, context):
    """The names of `node` in a context (ast.Load, ast.Store), annotations left out."""
    if node is None:
        return set()
    skipped = set()
    for item in ast.walk(node):
        if isinstance(item, ast.AnnAssign):
            skipped |= {id(n) for n in ast.walk(item.annotation)}
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name)
        and isinstance(item.ctx, context)
        and id(item) not in skipped
    }


def stored_names(body):
    """Every name the statements of `body` set."""
    return set().union(set(), *(names(statement, ast.Store) for statement in body))


def changed(statement):
    """The names a statement may change: those it sets, the bases of the elements and
    fields it sets, the objects whose methods it calls."""
    found = names(statement, ast.Store)
    for item in ast.walk(statement):
        base = None
        if isinstance(item, ast.Subscript | ast.Attribute) and isinstance(
            item.ctx, ast.Store
        ):
            base = item.value
        elif isinstance(item, ast.Call) and isinstance(item.func, ast.Attribute):
            base = item.func.value
        while isinstance(base, ast.Subscript | ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name):
            found.add(base.id)
    return found


def made(value):
    """Whether an array expression makes a new one: a call, a call's value, a sum."""
    called = isinstance(value, ast.Subscript) and isinstance(value.value, ast.Call)
    return called or isinstance(value, ast.Call | ast.BinOp | ast.UnaryOp)


def said_method(definition):
    """Whether the function takes self."""
    arguments = definition.args.args
    return bool(arguments) and arguments[0].arg == "self"


def poked(statement):
    """The names one of whose elements `statement` sets (`row[0] = 1`: row)."""
    return {
        item.value.id
        for item in ast.walk(statement)
        if isinstance(item, ast.Subscript)
        and isinstance(item.ctx, ast.Store)
        and isinstance(item.value, ast.Name)
    }


def given(s):
    """[(name, the expression it gets)] of an assignment's names (`a, b = x, y` two;
    `a += x`: a + x)."""
    found = []
    if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
        old = ast.copy_location(ast.Name(s.target.id, ast.Load()), s)
        return [(s.target.id, ast.copy_location(ast.BinOp(old, s.op, s.value), s))]
    if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name):
        return [(s.target.id, s.value)] if s.value is not None else []
    for target in s.targets if isinstance(s, ast.Assign) else []:
        if isinstance(target, ast.Name):
            found.append((target.id, s.value))
        elif (
            isinstance(target, ast.Tuple)
            and isinstance(s.value, ast.Tuple)
            and len(target.elts) == len(s.value.elts)
        ):
            found += [
                (each.id, value)
                for each, value in zip(target.elts, s.value.elts)
                if isinstance(each, ast.Name)
            ]
        elif isinstance(target, ast.Tuple):  # a call's values, one by one
            for place, each in enumerate(target.elts):
                part = ast.Subscript(s.value, ast.Constant(place), ast.Load())
                if isinstance(each, ast.Name):
                    found.append(
                        (each.id, ast.fix_missing_locations(ast.copy_location(part, s)))
                    )
    return found


class Function:
    """A function's graph: `nodes` in the source's order, `entry`, `end`, `locals` by
    name; `me` the held object's type its self is (None: the program)."""

    def __init__(self, owner, function, said, me=None):
        self.owner, self.function, self.me = owner, function, me
        self.definition, lines, first = source_of(function)
        self.name, self.file = function.__name__, file_of(function)
        self.where = Where(said, self.name, lines, first, self.file)
        self.names = function.__globals__
        self.nodes, self.locals, self.loops = [], {}, []
        self.method = said_method(self.definition)
        self.parameters()
        self.stored = stored_names(self.definition.body) | set(self.locals)
        self.end = Node(self.definition)
        self.entry = self.block(self.definition.body, self.end, None, None)
        self.reachable()
        self.types()
        self.liveness()
        self.one_array()

    def refuse(self, node, why, instead):
        refuse(self.where, node, why, instead)

    def element(self, node):
        """(state, index) of an element of the program's state; None in a held object's
        method, whose self is the object."""
        return element(self.owner, node) if self.me is None else None

    # the graph

    def arguments(self):
        """The function's parameters after self."""
        return self.definition.args.args[int(self.method) :]

    def parameters(self):
        annotations = self.function.__annotations__
        for argument in self.arguments():
            kind = type_of(annotations.get(argument.arg))
            if kind is None:
                self.refuse(
                    argument,
                    f"{argument.arg} has no type",
                    f"write {argument.arg}: km.{spelling('u32')}, "
                    f"km.{spelling('fp32')}, km.{spelling('words')}[n], "
                    f"km.{spelling('floats')}[n] or km.{spelling('held')}[T]",
                )
            self.locals[argument.arg] = Local(
                argument.arg, kind, argument.lineno, annotated=True
            )

    def add(self, statement, uses=(), defs=(), word=None, role=""):
        node = Node(statement, set(uses) & self.stored, set(defs), word, role)
        self.nodes.append(node)
        return node

    def loop_name(self, kind, node):
        """A loop's own turn or end, a name of the thread the author did not write."""
        name = f"{kind}@{sum('@' in name for name in self.locals)}"
        self.locals[name] = Local(name, U32, node.lineno, annotated=True)
        self.stored.add(name)
        return name

    def block(self, body, after, out, again):
        """The first node of `body`, which goes on to `after`; `out` and `again` are
        where a break and a continue go."""
        for statement in reversed(body):
            after = self.statement(statement, after, out, again)
        return after

    def statement(self, s, after, out, again):
        if isinstance(s, ast.If):
            self.no_word(s, s.test)
            node = self.add(s, names(s.test, ast.Load))
            node.next = [
                self.block(s.body, after, out, again),
                self.block(s.orelse, after, out, again),
            ]
            return node
        if isinstance(s, ast.While):
            return self.while_loop(s, after)
        if isinstance(s, ast.For):
            return self.for_loop(s, after)
        if isinstance(s, ast.Return):
            self.returned(s)
            node = self.add(s, names(s.value, ast.Load))
            node.next = [self.end]
            return node
        if isinstance(s, ast.Break | ast.Continue):
            return out if isinstance(s, ast.Break) else again
        if isinstance(s, ast.Pass) or (
            isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
        ):
            return after
        if isinstance(s, ast.Assign | ast.AnnAssign | ast.AugAssign | ast.Expr):
            return self.simple(s, after)
        self.refuse(
            s,
            "not a line of a thread",
            "write an assignment, an if, a while, a for over a range, a call or one of "
            "the five words",
        )

    def returned(self, s):
        """A return's checks: a function's value is checked where it is lowered."""

    def no_word(self, s, expression):
        """Refuses a word inside an expression: it stands on a line of its own."""
        for item in ast.walk(expression):
            word = word_of(item)
            if word is not None:
                gives = word in ("wait", "ask")
                self.refuse(
                    s,
                    f"km.{spelling(NAME_OF[word])} is inside a longer line, and the "
                    "thread may stop there",
                    "write it on a line of its own"
                    + (f", value: T = {ast.unparse(item)}, then use value" * gives),
                )

    def while_loop(self, s, after):
        if s.orelse:
            self.refuse(s, "a loop with an else", "write the else's lines after it")
        self.no_word(s, s.test)
        node = self.add(s, names(s.test, ast.Load))
        forever = isinstance(s.test, ast.Constant) and bool(s.test.value)
        self.loops.append(None)
        node.next = [self.block(s.body, node, after, node)]
        self.loops.pop()
        node.next += [] if forever else [after]
        return node

    def for_loop(self, s, after):
        """A loop over a range: its turn is state of the thread; over anything else
        (a stream), its position stays in the core."""
        if s.orelse:
            self.refuse(s, "a loop with an else", "write the else's lines after it")
        self.no_word(s, s.iter)
        ranged = (
            isinstance(s.iter, ast.Call)
            and isinstance(s.iter.func, ast.Name)
            and s.iter.func.id == "range"
        )
        if not ranged:
            head = self.add(s, names(s.iter, ast.Load), names(s.target, ast.Store))
            self.loops.append(s.lineno)
            head.next = [self.block(s.body, head, after, head), after]
            self.loops.pop()
            return head
        if not isinstance(s.target, ast.Name) or not 1 <= len(s.iter.args) <= 2:
            self.refuse(
                s, "a loop counts one name over a range", "write for i in range(n)"
            )
        turn = s.target.id
        if turn == "_":
            turn = self.loop_name("turn", s)
        elif turn in stored_names(s.body):
            self.refuse(
                s,
                f"the loop's {turn} is set again in its body, which Python's loop "
                "does not notice",
                "give the body's value another name",
            )
        first, end = [ast.Constant(0), *s.iter.args][-2:]
        kept = isinstance(end, ast.Constant) or (
            self_name(end) in self.owner.constants
            or (isinstance(end, ast.Name) and end.id not in stored_names(s.body))
        )
        s.turn, s.first, s.last = turn, first, end  # for the lowering
        s.end = None if kept else self.loop_name("end", s)
        bound = names(end, ast.Load) if kept else {s.end}
        head = self.add(s, {turn} | bound, role="head")
        step = self.add(s, {turn}, {turn}, role="step")
        step.next = [head]
        self.loops.append(None)
        head.next = [self.block(s.body, step, after, step), after]
        self.loops.pop()
        defs = {turn} if kept else {turn, s.end}
        start = self.add(s, names(s.iter, ast.Load), defs, role="start")
        start.next = [head]
        return start

    def simple(self, s, after):
        """An assignment or a call, with at most one word, the whole right side."""
        value = s.value
        if value is None:
            self.refuse(s, "a name without a value", "give it one on this line")
        for item in ast.walk(s):
            if isinstance(item, SCOPES):
                self.refuse(
                    s,
                    "a function, a comprehension or := inside a line",
                    "write a loop, or a method of the class and call it",
                )
        for target in s.targets if isinstance(s, ast.Assign) else []:
            if not isinstance(target, ast.Tuple | ast.List | ast.Starred):
                continue
            elts = target.elts if isinstance(target, ast.Tuple) else [target]
            pairs = isinstance(value, ast.Tuple) and len(value.elts) == len(elts)
            called = isinstance(value, ast.Call) and word_of(value) is None
            if not (pairs or (called and len(s.targets) == 1)) or any(
                isinstance(each, ast.Starred | ast.Tuple | ast.List) for each in elts
            ):
                self.refuse(
                    s,
                    "names on the left without a value each on the right",
                    "write a, b = x, y, or a, b = f(x) of a function that returns "
                    "both, or a line a name",
                )
        word = word_of(value)
        if word is None:
            self.no_word(s, s)
            uses = names(s, ast.Load)
            if isinstance(s, ast.AugAssign):
                uses |= names(s.target, ast.Store)
            node = self.add(s, uses, names(s, ast.Store))
            node.next = [after]
            return node
        return self.at_word(s, word, value, after)

    def at_word(self, s, word, value, after):
        """The steps of a line whose call is one of the five words: a thread's."""
        self.refuse(
            s,
            f"km.{spelling(NAME_OF[word])} is a thread's, and {self.name} is no thread",
            f"write it in the @km.{spelling('thread')} method",
        )

    def reachable(self):
        """Keeps the nodes the start reaches, in the source's order."""
        seen, stack = set(), [self.entry]
        while stack:
            node = stack.pop()
            if id(node) not in seen:
                seen.add(id(node))
                stack += node.next
        self.nodes = [n for n in reversed(self.nodes) if id(n) in seen]
        self.nodes.sort(key=lambda node: node.line)

    # the types

    def types(self):
        """Each name's type: its annotation, else what its first lines give."""
        types = {name: local.type for name, local in self.locals.items()}
        if self.me is not None:
            types["self"] = self.me
        typing = Typing(self.owner, self.names, types)
        pending = [n.statement for n in self.nodes if isinstance(n.statement, ASSIGNS)]
        for statement in pending:
            if isinstance(statement, ast.AnnAssign):
                self.annotated(statement, types)
        for _ in range(len(pending) + 1):
            before = dict(types)
            for statement in pending:
                self.inferred(statement, types, typing)
            if types == before:
                break
        for node in self.nodes:  # those whose lines tell no type, a stream loop's
            for name in node.defs - set(self.locals):
                self.locals[name] = Local(name, None, node.line)
        self.answers()
        for statement in pending:
            self.agreed(statement, types, typing)
        self.typing = typing

    def answers(self):
        """The types of a thread's answers."""

    def annotated(self, s, types):
        name, kind = s.target.id if isinstance(s.target, ast.Name) else None, None
        if name is None:
            self.refuse(s, "a type is a name's", "write name: T = value")
        try:
            given = eval(  # the annotation, as Python would evaluate it in the module
                compile(ast.Expression(s.annotation), self.file, "eval"), self.names
            )
            kind = type_of(given)
        except NameError as error:
            self.refuse(
                s,
                f"{error.name} is no name of the module",
                f"write {error.name} at the top of the file, not inside a function",
            )
        if kind is None:
            self.refuse(
                s,
                f"{ast.unparse(s.annotation)} is no type of a thread's value",
                f"use km.{spelling('u32')}, km.{spelling('fp32')}, "
                f"km.{spelling('words')}[n], km.{spelling('floats')}[n], "
                f"km.{spelling('tile_values')}[n] or km.{spelling('held')}[T]",
            )
        local = self.locals.get(name)
        if local is not None and local.type != kind:
            self.refuse(
                s,
                f"{name} is {local.type.name} at line {local.line} and {kind.name} "
                "here",
                "use two names",
            )
        if local is None:
            self.locals[name] = Local(name, kind, s.lineno, annotated=True)
        types[name] = kind

    def view(self, value, typing):
        """(place, state) `value` is a view of: an array or tiles that are an element of
        a home or of copies, or a name that is a view; ('', '') of a value. A word, a
        float, a part of an element and an element of everywhere are values."""
        if isinstance(value, ast.Name) and value.id in self.locals:
            return self.locals[value.id].place, self.locals[value.id].home
        found = self.element(value)
        if (
            found is None
            or self.owner.placed[found[0]].kind == "everywhere"
            or not isinstance(typing.of(value), Array | Tiles)
        ):
            return "", ""
        return ast.unparse(value), found[0]

    def inferred(self, s, types, typing):
        """A name's type where its line tells it (an annotated one keeps its own)."""
        for name, value in given(s):
            kind = None if word_of(s.value) else typing.of(value)
            if kind is not None and name not in self.locals:
                place, home = self.view(value, typing)
                self.locals[name] = Local(name, kind, s.lineno, place=place, home=home)
                types[name] = kind
        if isinstance(s, ast.For) and getattr(s, "turn", None):
            if s.turn not in self.locals:
                self.locals[s.turn] = Local(s.turn, U32, s.lineno, annotated=True)
            types[s.turn] = U32

    def agreed(self, s, types, typing):
        """Refuses a name of two types, of two states' views, or a view in one line and
        a value in another."""
        self.taken_apart(s, typing)
        for name, value in given(s):
            local = self.locals[name]
            if local.annotated:
                continue  # the lowering turns the value into the name's type
            if word_of(s.value):
                if isinstance(s, ast.AugAssign):
                    continue
                self.refuse(
                    s,
                    f"{name} is an answer, and this line does not say its type",
                    f"write {name}: T = {ast.unparse(value)}",
                )
            kind, (place, home) = typing.of(value), self.view(value, typing)
            if bool(place) != bool(local.place):
                seen, other = local.line, s.lineno
                self.refuse(
                    s,
                    f"{name} is a view of {place or local.place} at line "
                    f"{other if place else seen} and a value of its own at line "
                    f"{seen if place else other}",
                    f"write {name}: T = ... at its first line, which copies the "
                    "value, or use two names",
                )
            if home != local.home:
                self.refuse(
                    s,
                    f"{name} is a view of {local.place} at line {local.line} and of "
                    f"{place}, another state, here",
                    "use two names",
                )
            if {kind, local.type} == {U32, F32}:
                self.refuse(
                    s,
                    f"{name} is {local.type.name} at line {local.line} and "
                    f"{kind.name} here",
                    f"write {name}: km.{spelling('fp32')} = ... at line {local.line}",
                )

    def taken_apart(self, s, typing):
        """Refuses a call's values under one name, or under more or fewer names."""
        value = getattr(s, "value", None)
        if not isinstance(value, ast.Call) or word_of(value) is not None:
            return
        kind, said = typing.of(value), ast.unparse(value)
        for target in s.targets if isinstance(s, ast.Assign) else [s.target]:
            if isinstance(target, ast.Tuple):
                have, names_ = len(parts_of(kind)), len(target.elts)
                if kind is None:
                    self.refuse(
                        s,
                        f"{ast.unparse(value.func)} does not say what it returns",
                        "write its type at its def: -> "
                        f"tuple[{', '.join(['T'] * names_)}], a T for each value",
                    )
                if have != names_:
                    self.refuse(
                        s,
                        f"{said} gives {have or 'one'} value{'s' * (have > 1)}, and "
                        f"{names_} names take them",
                        "give each value a name",
                    )
            elif isinstance(kind, Several):
                names_ = ", ".join("abcdefgh"[: len(kind.parts)])
                self.refuse(
                    s,
                    f"{ast.unparse(target)} would be the {len(kind.parts)} values of "
                    f"{said} in one name",
                    f"write {names_} = {said}",
                )

    # one array, one object under two names

    def one_array(self):
        """In Python `b = a` makes two names of one array; here b gets a's values. The
        two are the same until an element of one is set: refused where that is."""
        poking = {}
        for node in self.nodes:
            for name in poked(node.statement) if not node.role else ():
                poking.setdefault(name, node.statement)
        shared = {}  # a name -> the names of its array
        joined = []  # the lines that made two names one: (line, name, the other)
        for node in self.nodes:
            if isinstance(node.statement, SIMPLE):
                for name, value in given(node.statement):
                    if node.word is None:
                        self.shares(node.statement, name, value, shared, joined)
        for name, statement in poking.items():
            local = self.locals.get(name)
            if local is not None:
                self.may_poke(statement, local, joined)
        for node in self.nodes:
            self.stores(node)

    def shares(self, s, name, value, shared, joined):
        """Notes what `name = value` makes one array of, or refuses it."""
        kind = self.typing.of(value)
        local = self.locals[name]
        many = isinstance(s, ast.Assign) and len(s.targets) > 1
        if not isinstance(kind, Array | Object | Tiles) or (local.place and not many):
            return
        found = self.element(value)
        source = self.locals.get(value.id) if isinstance(value, ast.Name) else None
        if isinstance(kind, Object):
            if many or not isinstance(value, ast.Call):
                self.refuse(
                    s,
                    f"{ast.unparse(value)} would be one object under two names",
                    "use the one name it has",
                )
        elif found is not None:
            local.copied[found[0]] = ast.unparse(value)
        elif source is not None and source.place:
            local.copied[source.home] = source.place
        elif source is not None and value.id not in self.taken():
            both = shared.get(name, {name}) | shared.get(value.id, {value.id})
            shared.update(dict.fromkeys(both, both))
            joined.append((s, name, value.id))
            for each in both:
                self.locals[each].copied |= local.copied | source.copied
        elif many or not made(value):
            self.refuse(
                s,
                f"{name} and {ast.unparse(value)} are one array in Python",
                self.copy_of(name, kind, ast.unparse(value)),
            )

    def taken(self):
        """The names of the function's parameters."""
        return {argument.arg for argument in self.arguments()}

    @staticmethod
    def copy_of(name, kind, text):
        if isinstance(kind, Tiles):
            return "use one name for it"
        return f"write {name} = {kind.name}({text}), which copies it"

    def may_poke(self, s, local, joined):
        """Refuses `row[k] = v` where Python would change another array with it."""
        name, line = local.name, ast.unparse(s)
        if local.place:
            if self.owner.placed[local.home].kind != "home":
                self.read_only(s, local.home)
            return
        if name in self.taken() and isinstance(local.type, Array):
            gives = returned(self.function)
            parts = [getattr(gives, "name", "T"), local.type.name]
            self.refuse(
                s,
                f"{line} changes the caller's {name}",
                f"work on a copy, mine = {local.type.name}({name}), and return it "
                f"beside the value: -> tuple[{', '.join(parts)}], return value, mine",
            )
        for other, taker, giver in joined:
            if name in (taker, giver):
                both = giver if name == taker else taker
                self.refuse(
                    s,
                    f"{name} and {both} are one array in Python, by line "
                    f"{other.lineno}, and this line would change both",
                    self.copy_of(taker, local.type, giver) + ", on that line",
                )
        if local.copied:
            home, place = next(iter(local.copied.items()))
            self.refuse(
                s,
                f"{name} is {place} in Python, and this line would change it there",
                self.copy_of(name, local.type, place)
                + f", at its own line, or set {place} itself",
            )

    def read_only(self, s, name):
        self.refuse(
            s,
            f"self.{name} is a km.{spelling(self.owner.placed[name].kind)}: read only",
            f"declare it a km.{spelling('home')} to change it",
        )

    def stores(self, node):
        """Refuses a line that changes a state while an array copied out of it by a
        typed name is still read: Python's name would show the change."""
        if node.role or not isinstance(node.statement, SIMPLE):
            return
        changing = {self.locals[n].home for n in poked(node.statement) & self.stored}
        for item in ast.walk(node.statement):
            found = self.element(item)
            if found is None:
                continue
            if isinstance(item.ctx, ast.Store) or any(
                isinstance(part, ast.Subscript)
                and isinstance(part.ctx, ast.Store)
                and part.value is item
                for part in ast.walk(node.statement)
            ):
                changing.add(found[0])
        for name in sorted(node.after):
            local = self.locals[name]
            for home in changing & set(local.copied):
                self.refuse(
                    node.statement,
                    f"{name} (line {local.line}) is {local.copied[home]} in Python and "
                    f"may change with this line, and {name} is read later",
                    self.copy_of(name, local.type, local.copied[home])
                    + f", at line {local.line}",
                )

    # what is live

    def liveness(self):
        """What is live before and after each node, to a fixed point; a name read
        before any line gives it a value is refused."""
        moved = True
        while moved:
            moved = False
            for node in reversed(self.nodes):
                node.after = set().union(set(), *(n.before for n in node.next))
                before = node.uses | (node.after - node.defs)
                if before != node.before:
                    node.before, moved = before, True
        given = {argument.arg for argument in self.arguments()}
        for name in sorted(self.entry.before - given):
            self.unset(name)
        for node in self.nodes:
            if node.role != "head":
                continue
            turn = node.statement.turn
            if turn in node.next[-1].before:
                self.refuse(
                    node.statement,
                    f"the loop's {turn} is read after the loop, and ends with it",
                    "keep the value you need in a name of its own, inside the loop",
                )

    def unset(self, name):
        """Refuses the first line that may read `name` before a line sets it."""
        seen, queue = set(), [self.entry]
        while queue:
            node = queue.pop(0)
            if id(node) in seen:
                continue
            seen.add(id(node))
            if name in node.uses:
                self.refuse(
                    node.statement,
                    f"{name} may have no value here: a way through the lines above "
                    "does not set it",
                    f"give {name} a value before the if or the loop that sets it",
                )
            queue += [] if name in node.defs else node.next


def ways_on(node):
    """Every node the thread may come to after `node`."""
    seen, queue = set(), list(node.next)
    while queue:
        after = queue.pop()
        if after not in seen:
            seen.add(after)
            queue += after.next
    return seen
