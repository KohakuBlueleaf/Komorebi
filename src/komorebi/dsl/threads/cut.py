"""The cut of a thread: its method as a control-flow graph, each word that can stop it a
cut, what is live there its state. No device knowledge; what no lowering could make
right is refused here by line, cause and what to write instead."""

import ast
import inspect
from dataclasses import dataclass, field

from komorebi.dsl.compile.source import (
    Where,
    check_name,
    file_of,
    refuse,
    source_of,
)
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import (
    F32,
    NAME_OF,
    STOPS,
    U32,
    WORDS,
    Object,
    Scalar,
    Tiles,
    type_of,
)
from komorebi.dsl.threads.owner import Owner, Typing, element, km_name, self_name

TRAVELS_MOST = 4096  # bytes: a message's body, the most state a go carries


@dataclass
class Local:
    """A name of the thread: its type, the line that made it; `place`: it is a view of
    that place (its state the place's index, a word)."""

    name: str
    type: object = None
    line: int = 0
    annotated: bool = False
    place: str = ""

    @property
    def bytes(self):
        return U32.bytes if self.place else self.type.bytes

    @property
    def said(self):
        """The name as a report and a refusal say it."""
        kind, _, line = self.name.partition("@")
        return f"the loop's {kind} (line {line})" if line else self.name


@dataclass
class Word:
    """One of the five words at a statement: `name` the state, thread or method it
    names, `index` which, `values` what it gives, `result` the name its answer gets."""

    kind: str
    call: ast.Call
    name: str
    index: ast.expr
    values: list
    result: str | None = None
    number: int = 0  # its entry among the thread's cuts (0: the thread goes on at once)

    @property
    def place(self):
        return ast.unparse(self.call.args[0])


@dataclass(eq=False)
class Node:
    """A step of the graph: the names it reads and sets, where it goes on."""

    statement: ast.stmt
    uses: set = field(default_factory=set)
    defs: set = field(default_factory=set)
    word: Word | None = None
    role: str = ""  # a range loop's "start", "head" (its test) or "step"
    next: list = field(default_factory=list)
    before: set = field(default_factory=set)  # live at its start
    after: set = field(default_factory=set)  # live at its end
    here: frozenset | None = None  # the places the thread stands at, at its start

    @property
    def line(self):
        return self.statement.lineno


@dataclass
class Cut:
    """A word of the thread for the report: its line, the word, where to, the state
    [(Local)] live over it, or the types of what it gives."""

    line: int
    word: Word
    state: list
    gives: list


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


class Thread:
    """A thread cut: its graph, its names' types, its cuts, whether it is pinned."""

    def __init__(self, owner, method):
        self.owner, self.method, self.name = owner, method, method.name
        self.definition, lines, first = source_of(method.function)
        self.file = file_of(method.function)
        self.where = Where(owner.cls.__name__, self.name, lines, first, self.file)
        self.names = method.function.__globals__
        self.nodes, self.locals, self.loops = [], {}, []
        self.held_loops = {}  # a word's node -> the line of a loop that is no range's
        self.parameters()
        self.stored = stored_names(self.definition.body) | set(self.locals)
        self.end = Node(self.definition)
        self.entry = self.block(self.definition.body, self.end, None, None)
        self.reachable()
        self.types()
        self.liveness()
        self.places()
        self.why_moving = self.moving()
        self.cuts = self.cut()

    def refuse(self, node, why, instead):
        refuse(self.where, node, why, instead)

    # the graph

    def parameters(self):
        arguments = self.definition.args
        annotations = self.method.function.__annotations__
        if len(arguments.args) < 2 or arguments.defaults or arguments.vararg:
            self.refuse(
                self.definition,
                "a thread's first parameter is its own index, and none has a default",
                f"write def {self.name}(self, i: km.{spelling('u32')}, ...)",
            )
        for argument in arguments.args[1:]:
            check_name(self.where, argument, argument.arg)
            kind = type_of(annotations.get(argument.arg))
            tensor = km_name(argument.annotation) == spelling("tensor")
            if not tensor and not isinstance(kind, Scalar):
                self.refuse(
                    argument,
                    f"{argument.arg} has no type the host can give a thread",
                    f"write {argument.arg}: km.{spelling('u32')}, "
                    f"km.{spelling('fp32')} or km.{spelling('tensor')}",
                )
            self.locals[argument.arg] = Local(
                argument.arg, kind, argument.lineno, annotated=True
            )
        self.index = arguments.args[1].arg
        if self.locals[self.index].type is not U32:
            self.refuse(
                arguments.args[1],
                f"{self.index} is the thread's own index, a word",
                f"write {self.index}: km.{spelling('u32')}",
            )

    def add(self, statement, uses=(), defs=(), word=None, role=""):
        node = Node(statement, set(uses) & self.stored, set(defs), word, role)
        self.nodes.append(node)
        return node

    def loop_name(self, kind, node):
        """A loop's own turn or end, a name of the thread the author did not write."""
        name = f"{kind}@{node.lineno}"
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
            if s.value is not None:
                self.refuse(
                    s,
                    "a thread has no caller to return a value to",
                    f"give it to the state that keeps it, km.{spelling('word_emit')}"
                    "(self.X[i], value), then return",
                )
            node = self.add(s)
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
        for name in names(s, ast.Store):
            check_name(self.where, s, name)
        word = word_of(value)
        if word is None:
            self.no_word(s, s)
            uses = names(s, ast.Load)
            if isinstance(s, ast.AugAssign):
                uses |= names(s.target, ast.Store)
            node = self.add(s, uses, names(s, ast.Store))
            node.next = [after]
            return node
        for argument in value.args:
            self.no_word(s, argument)
        found = self.word(s, word, value)
        uses = names(value, ast.Load)
        if word not in ("wait", "ask"):
            if not isinstance(s, ast.Expr):
                self.refuse(
                    s,
                    f"km.{spelling(NAME_OF[word])} gives no value",
                    "write it on a line of its own",
                )
            node = self.add(s, uses, (), found)
            node.next = [after]
            self.note_loop(node)
            return node
        target = None
        if isinstance(s, ast.Assign) and len(s.targets) == 1:
            target = s.targets[0]
        elif isinstance(s, ast.AnnAssign | ast.AugAssign):
            target = s.target
        if not isinstance(target, ast.Name) and not isinstance(s, ast.Expr):
            self.refuse(
                s,
                "an answer arrives later, and gets a name of the thread",
                f"write value: T = {ast.unparse(value)}, then "
                f"{ast.unparse(s).split('=')[0].rstrip(' +-*/%&|^<>')} = value",
            )
        found.result = target.id if target is not None else None
        defs = {target.id} if target is not None else set()
        if isinstance(s, ast.AugAssign):  # the word, then the sum with its answer
            answer = self.loop_name("answer", s)
            found.result = answer
            use = self.add(s, {answer} | defs, defs)
            use.next, after, defs = [after], use, {answer}
        node = self.add(s, uses, defs, found)
        node.next = [after]
        self.note_loop(node)
        return node

    def note_loop(self, node):
        around = [line for line in self.loops if line is not None]
        if around:
            self.held_loops[node] = around[-1]

    def word(self, s, kind, call):
        """The Word of a call: its first argument names a state, a thread or a method
        of the class, and which."""
        said = f"km.{spelling(NAME_OF[kind])}"
        owner = self.owner
        homes = [n for n, p in owner.placed.items() if p.kind == "home"]
        gone = [n for n, p in owner.placed.items() if p.kind != "everywhere"]
        known, what = {
            "go": (gone, "a state of the class that lives somewhere"),
            "emit": (homes, f"a km.{spelling('home')} of the class"),
            "send": (owner.threads, "a thread of the class"),
            "wait": (owner.threads, "a thread of the class"),
            "ask": ([*owner.batches, *owner.helpers], "a method of the class"),
        }[kind]
        few = {"go": 1, "wait": 1}.get(kind, 2)
        shape = f"{said}(self.X[i]" + (", value)" if few == 2 else ")")
        place = call.args[0] if call.args else None
        name = self_name(place.value) if isinstance(place, ast.Subscript) else None
        if call.keywords or name is None:
            self.refuse(s, f"{said} names {what} and which", f"write {shape}")
        if name not in known:
            placed = owner.placed.get(name)
            if placed is not None and placed.kind == "everywhere" and kind == "go":
                self.refuse(
                    s, f"self.{name} is on every core", "read it where the thread is"
                )
            if placed is not None and kind == "emit":
                self.refuse(
                    s,
                    f"self.{name} is a km.{spelling(placed.kind)}: read only",
                    f"declare it {name}: km.{spelling('home')}[...], or emit to one",
                )
            self.refuse(
                s,
                f"self.{name} is not {what}",
                f"name one of {', '.join(known) or 'none: declare one'}",
            )
        if (kind != "ask" and len(call.args) != few) or len(call.args) < 1:
            self.refuse(s, f"{said} takes {few} argument(s)", f"write {shape}")
        if kind == "ask" and name in owner.helpers:
            takes = list(inspect.signature(owner.helpers[name]).parameters)[1:]
            if len(takes) != len(call.args) - 1:
                self.refuse(
                    s,
                    f"{name} takes {len(takes)} value(s) ({', '.join(takes)}), "
                    f"{len(call.args) - 1} given",
                    f"write {said}(self.{name}[i], {', '.join(takes)})",
                )
        return Word(kind, call, name, place.slice, call.args[1:])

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
        for node in reversed(self.nodes):  # a tuple's names, a stream loop's
            for name in node.defs - set(self.locals):
                self.locals[name] = Local(name, None, node.line)
        for node in self.nodes:  # `total += km.wait(...)`: the answer is as total is
            if isinstance(node.statement, ast.AugAssign) and node.word is not None:
                target = self.locals.get(getattr(node.statement.target, "id", None))
                self.locals[node.word.result].type = target.type
        for statement in pending:
            self.agreed(statement, types, typing)
        self.typing = typing

    def annotated(self, s, types):
        name, kind = s.target.id if isinstance(s.target, ast.Name) else None, None
        if name is None:
            self.refuse(s, "a type is a name's", "write name: T = value")
        try:
            given = eval(  # the annotation, as Python would evaluate it in the module
                compile(ast.Expression(s.annotation), self.file, "eval"), self.names
            )
            kind = type_of(given)
        except NameError:
            pass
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

    def view(self, value):
        """The place `value` is a view of: an element of a home or of copies, or a part
        of one, taken as it is; else ''."""
        node = value
        while isinstance(node, ast.Subscript | ast.Attribute):
            found = element(self.owner, node)
            if found is not None:
                everywhere = self.owner.placed[found[0]].kind == "everywhere"
                return "" if everywhere else ast.unparse(value)
            node = node.value
        return ""

    def inferred(self, s, types, typing):
        """A name's type where its line tells it (an annotated one keeps its own)."""
        for name, value in given(s):
            if word_of(value):
                continue
            local = self.locals.get(name)
            if local is None:
                local = Local(name, None, s.lineno, place=self.view(value))
                self.locals[name] = local
            if not local.annotated:
                local.type = types[name] = local.type or typing.of(value)
        if isinstance(s, ast.For) and getattr(s, "turn", None):
            if s.turn not in self.locals:
                self.locals[s.turn] = Local(s.turn, U32, s.lineno, annotated=True)
            types[s.turn] = U32

    def agreed(self, s, types, typing):
        """Refuses a name of two types, or a view in one line and a value in another."""
        for name, value in given(s):
            local = self.locals[name]
            if local.annotated:
                continue  # the lowering turns the value into the name's type
            if word_of(value):
                self.refuse(
                    s,
                    f"{name} is an answer, and this line does not say its type",
                    f"write {name}: T = {ast.unparse(value)}",
                )
            kind, place = typing.of(value), self.view(value)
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
            if {kind, local.type} == {U32, F32}:
                self.refuse(
                    s,
                    f"{name} is {local.type.name} at line {local.line} and "
                    f"{kind.name} here",
                    f"write {name}: km.{spelling('fp32')} = ... at line {local.line}",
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
        given = {argument.arg for argument in self.definition.args.args}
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

    # where the thread stands

    def places(self):
        """Which places the thread stands at before each node: the go's, until a name
        of its index changes; a read of a home anywhere else is refused."""
        self.entry.here = frozenset()
        queue = [self.entry]
        while queue:
            node = queue.pop()
            here = self.left(node)
            for after in node.next:
                met = here if after.here is None else after.here & here
                if met != after.here:
                    after.here = met
                    queue.append(after)
        for node in self.nodes:
            for expression in self.read_by(node):
                self.reads(node, expression)

    def left(self, node):
        """The places the thread stands at after `node`."""
        if node.word is not None and node.word.kind == "go":
            return frozenset({place_key(node.word.name, node.word.index)})
        kills = node.defs | (
            changed(node.statement) if isinstance(node.statement, SIMPLE) else set()
        )
        return frozenset(
            (name, index)
            for name, index in node.here
            if not kills & names(ast.parse(index, mode="eval"), ast.Load)
        )

    @staticmethod
    def read_by(node):
        """The expressions a node evaluates, a word's own place left out."""
        s = node.statement
        if node.word is not None:
            return [node.word.index, *node.word.values]
        if isinstance(s, ast.If | ast.While):
            return [s.test]
        if isinstance(s, ast.For):  # a range's ends are worked out once
            return [s.iter] if node.role in ("", "start") else []
        return [s] if isinstance(s, SIMPLE) and not word_of(s.value) else []

    def reads(self, node, expression):
        for item in ast.walk(expression):
            found = element(self.owner, item)
            if found is None:
                continue
            name, index = found
            placed = self.owner.placed[name]
            text = ast.unparse(item)
            if not isinstance(item.ctx, ast.Load) and placed.kind != "home":
                self.refuse(
                    node.statement,
                    f"self.{name} is a km.{spelling(placed.kind)}: read only",
                    f"declare it a km.{spelling('home')} to change it",
                )
            if placed.kind == "everywhere" or place_key(name, index) in node.here:
                continue
            there = sorted(f"self.{n}[{i}]" for n, i in node.here)
            self.refuse(
                node.statement,
                f"{text} is read where the thread does not stand"
                + (f": it went to {', '.join(there)}" if there else ""),
                f"write km.{spelling('word_go')}({text}) before this line (nothing "
                "happens when the thread is there already)",
            )

    # pinned or moving

    def moving(self):
        """Why the thread is no pinned one ('' when it is): a pinned thread stays on
        its core and its sends and waits name threads known from its index."""
        static = self.static_names()

        def known(expression):
            return all(
                not isinstance(item, ast.Subscript | ast.Call | ast.Attribute)
                or self_name(item) in self.owner.constants
                for item in ast.walk(expression)
            ) and not (names(expression, ast.Load) & (self.stored - static))

        words = [node for node in self.nodes if node.word is not None]
        for node in words:
            word, line = node.word, node.line
            said = f"km.{spelling(NAME_OF[word.kind])} at line {line}"
            if word.kind in ("go", "ask"):
                return said
            if word.kind != "emit" and word.name != self.name:
                return f"{said} meets another thread, {word.name}"
            if not known(word.index):
                return f"{said} names a place its data decide"
            if word.kind == "emit" and not isinstance(
                self.typing.of(word.values[0]), Tiles
            ):
                return f"{said} gives a value a message carries"
        for item in ast.walk(self.definition):
            if isinstance(item, ast.If | ast.While) and not known(item.test):
                inside = [n for part in item.body + item.orelse for n in ast.walk(part)]
                if any(word_of(n) or isinstance(n, LEAVES) for n in inside):
                    return f"its data decide which words run (line {item.lineno})"
        return "" if words else "it meets no other core"

    def static_names(self):
        """The names worked out from the parameters, constants and loops alone."""
        static = set(self.stored)
        while True:
            for node in self.nodes:
                s = node.statement
                fixed = isinstance(s, ast.For) and getattr(s, "turn", None)
                called = any(
                    isinstance(item, ast.Call | ast.Subscript) for item in ast.walk(s)
                )
                if not fixed and (called or node.uses - static):
                    static -= node.defs
                if fixed and names(s.iter, ast.Load) & (self.stored - static):
                    static -= node.defs
            if all(
                node.uses <= static or not (node.defs & static) for node in self.nodes
            ):
                return static

    # the cuts

    def cut(self):
        """The thread's words in the source's order, each stop with its state."""
        cuts, number = [], 0
        for node in self.nodes:
            word = node.word
            if word is None:
                continue
            gives = [self.typing.of(value) for value in word.values]
            state = []
            if word.kind in STOPS:
                number += 1
                word.number = number
                state = self.state(node)
            cuts.append(Cut(node.line, word, state, gives))
        return cuts

    def state(self, node):
        """The Locals live over a stop, in the order the source makes them; what
        cannot be there refused by name."""
        word = node.word
        live = node.after - ({word.result} if word.result else set())
        state = sorted(
            (self.locals[name] for name in live),
            key=lambda each: (each.line, each.name),
        )
        text = ast.unparse(word.call)
        if self.why_moving and node in self.held_loops:
            self.refuse(
                node.statement,
                f"{text} is inside the loop of line {self.held_loops[node]}, whose "
                "place in what it reads stays in the core",
                "loop over a range here, or read all of it before the thread stops",
            )
        for local in state:
            if local.type is None:
                self.refuse(
                    node.statement,
                    f"{local.name} (line {local.line}) is still in use after {text}, "
                    "and its line does not say its type",
                    f"write {local.name}: T = ... there",
                )
        if word.kind == "go":
            self.travels(node, state, text)
        return state

    def travels(self, node, state, text):
        """Refuses what cannot go on with the thread."""
        for local in state:
            if local.place:
                kind = local.type.name
                self.refuse(
                    node.statement,
                    f"{local.name} is a view of {local.place} (line {local.line}), "
                    f"and the thread leaves that place with {local.name} still in "
                    f"use at line {self.next_use(node, local.name)}",
                    f"copy the value, {local.name}: {kind} = {local.place}, or use it "
                    "before going",
                )
            if isinstance(local.type, Object | Tiles):
                self.refuse(
                    node.statement,
                    f"{local.name} ({local.type.name}, {local.bytes:,} B, line "
                    f"{local.line}) stays in the core's L1, and the thread leaves it "
                    f"with {local.name} still in use at line "
                    f"{self.next_use(node, local.name)}",
                    f"finish with {local.name} before going, or take out what is "
                    f"needed (value: km.{spelling('u32')} = ...); to have an answer "
                    f"from there and stay, km.{spelling('word_ask')}",
                )
        total = sum(local.bytes for local in state)
        if total > TRAVELS_MOST:
            largest = sorted(state, key=lambda each: -each.bytes)[:3]
            self.refuse(
                node.statement,
                f"{total:,} B would travel, {TRAVELS_MOST:,} at most: "
                + ", ".join(f"{each.said} {each.bytes:,}" for each in largest),
                f"keep the large value in a km.{spelling('home')} and go to it, or "
                f"km.{spelling('word_ask')} for what is needed from there",
            )

    def next_use(self, node, name):
        """The first line after `node` that reads `name`."""
        seen, queue = set(), list(node.next)
        while queue:
            after = queue.pop(0)
            if id(after) in seen:
                continue
            seen.add(id(after))
            if name in after.uses:
                return after.line
            queue += [] if name in after.defs else after.next
        return node.line


SIMPLE = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)
ASSIGNS = (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For)
SCOPES = (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
          ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)  # fmt: skip
LEAVES = (ast.Return, ast.Break, ast.Continue)


def given(s):
    """[(name, the expression it gets)] of an assignment's names (`a, b = x, y` two)."""
    found = []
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
    return found


def place_key(name, index):
    return name, ast.unparse(index)


def cut_class(cls, constants=None):
    """{thread's name: Thread} of a class, each cut."""
    owner = Owner(cls, constants)
    return {name: Thread(owner, method) for name, method in owner.threads.items()}
