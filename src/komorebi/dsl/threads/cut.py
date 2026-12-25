"""The cut of a thread: each word that can stop it a cut, what is live there its
state. No device knowledge; what no lowering could make right is refused here by line,
cause and what to write instead."""

import ast
import inspect
from dataclasses import dataclass

from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import (
    NAME_OF,
    STOPS,
    U32,
    Object,
    Scalar,
    Tiles,
    type_of,
)
from komorebi.dsl.threads.graph import (
    LEAVES,
    SIMPLE,
    Function,
    Local,
    changed,
    names,
    ways_on,
    word_of,
)
from komorebi.dsl.threads.moving import Moving, lowers
from komorebi.dsl.threads.owner import Owner, element, km_name, self_name

TRAVELS_MOST = 252  # bytes: a message's, the most state a go carries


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


@dataclass
class Cut:
    """A word of the thread for the report: its line, the word, where to, the state
    [(Local)] live over it, or the types of what it gives."""

    line: int
    word: Word
    state: list
    gives: list


class Thread(Function):
    """A thread cut: its cuts, whether it is pinned (`why_moving`: '')."""

    def __init__(self, owner, method):
        self.held_loops = {}  # a word's node -> the line of a loop that is no range's
        super().__init__(owner, method.function, owner.cls.__name__)
        self.places()
        set_here = set().union(*(node.defs for node in self.nodes))
        self.same = {
            argument.arg
            for argument in self.definition.args.args[2:]
            if argument.arg not in set_here
        }  # the arguments every thread and every core has alike
        self.parks = any(n.word and n.word.kind in ("wait", "ask") for n in self.nodes)
        self.index_stays = self.index not in set_here
        self.sends_in_order()
        self.why_moving = self.moving()
        self.cuts = self.cut()

    def parameters(self):
        arguments = self.definition.args
        annotations = self.function.__annotations__
        if len(arguments.args) < 2 or arguments.defaults or arguments.vararg:
            self.refuse(
                self.definition,
                "a thread's first parameter is its own index, and none has a default",
                f"write def {self.name}(self, i: km.{spelling('u32')}, ...)",
            )
        for argument in arguments.args[1:]:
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

    def returned(self, s):
        if s.value is not None:
            self.refuse(
                s,
                "a thread has no caller to return a value to",
                f"give it to the state that keeps it, km.{spelling('word_emit')}"
                "(self.X[i], value), then return",
            )

    def at_word(self, s, word, value, after):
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
                f"{ast.unparse(s).split('=')[0]}= value",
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
            if kind == "ask" and name in owner.threads:
                self.refuse(
                    s,
                    f"self.{name} is a thread, which gives no answer",
                    f"ask a method without @km.{spelling('thread')}, or send the "
                    "thread a value and wait for one of its",
                )
            self.refuse(
                s,
                f"self.{name} is not {what}",
                (
                    f"name one of {', '.join(known)}"
                    if known
                    else "the class has none; declare one"
                ),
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

    def answers(self):
        for node in self.nodes:  # `total += km.wait(...)`: the answer is as total is
            if isinstance(node.statement, ast.AugAssign) and node.word is not None:
                target = self.locals.get(getattr(node.statement.target, "id", None))
                self.locals[node.word.result].type = target.type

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

    @staticmethod
    def set_in(expression):
        """The arrays an element of which `expression` sets (`self.X[i][0] = 1`)."""
        return [
            item.value
            for item in ast.walk(expression)
            if isinstance(item, ast.Subscript) and isinstance(item.ctx, ast.Store)
        ]

    def reads(self, node, expression):
        for item in ast.walk(expression):
            found = element(self.owner, item)
            if found is None:
                continue
            name, index = found
            placed = self.owner.placed[name]
            text = ast.unparse(item)
            if placed.kind != "home" and (
                not isinstance(item.ctx, ast.Load) or item in self.set_in(expression)
            ):
                self.read_only(node.statement, name)
            if placed.kind == "everywhere" or place_key(name, index) in node.here:
                continue
            there = sorted(f"self.{n}[{i}]" for n, i in node.here)
            went = [
                other.line
                for other in self.nodes
                if other.word is not None
                and other.word.kind == "go"
                and place_key(other.word.name, other.word.index)
                == place_key(name, index)
            ]
            does = "read" if isinstance(item.ctx, ast.Load) else "set"
            why = f"{text} is {does} where the thread does not stand"
            if there:
                why += f": it went to {', '.join(there)}"
            elif went:
                why += (
                    " on every way to this line: one does not come from the "
                    f"km.{spelling('word_go')} at line {went[-1]}, or changes the "
                    "index after it"
                )
            self.refuse(
                node.statement,
                why,
                f"write km.{spelling('word_go')}({text}) before this line; it costs "
                "nothing when the thread is there already",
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

    def sends_in_order(self):
        """Refuses a thread that sends, goes and sends again: the second value may be
        there first. And one that waits when its index names another value."""
        words = [node for node in self.nodes if node.word is not None]
        for node in words:
            if node.word.kind == "wait" and not self.index_stays:
                self.refuse(
                    node.statement,
                    f"the thread is known by {self.index}, which another line sets",
                    f"leave {self.index} as it is, and count in another name",
                )
        for go in (node for node in words if node.word.kind == "go"):
            before = [n for n in words if n.word.kind == "send" and go in ways_on(n)]
            after = [n for n in ways_on(go) if n.word and n.word.kind == "send"]
            if before and after:
                self.refuse(
                    after[0].statement,
                    f"the value sent at line {before[0].line}, before "
                    f"{ast.unparse(go.word.call)}, may arrive after this one",
                    "send both from one core, or ask for them",
                )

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
        text = ast.unparse(word.call)
        if self.why_moving and node in self.held_loops:
            self.refuse(
                node.statement,
                f"{text} is inside the loop of line {self.held_loops[node]}, whose "
                "place in what it reads stays in the core",
                "loop over a range here, or read all of it before the thread stops",
            )
        state = self.kept(node, node.after - {word.result})
        if word.kind == "go":
            self.travels(node, state, text)
        return state

    def kept(self, node, live):
        """The Locals of the names `live` at `node`'s word, but the arguments every core
        has; each needs its type. A thread that waits is known by its index."""
        if self.parks and self.index_stays:
            live = live | {self.index}
        state = sorted(
            (self.locals[name] for name in live - self.same),
            key=lambda each: (each.line, each.name),
        )
        text = ast.unparse(node.word.call)
        for local in state:
            if local.type is None:
                self.refuse(
                    node.statement,
                    f"{local.name} (line {local.line}) is still in use after {text}, "
                    "and its line does not say its type",
                    f"write {local.name}: T = ... there",
                )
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


def place_key(name, index):
    return name, ast.unparse(index)


def cut_class(cls, constants=None):
    """{thread's name: Thread} of a class, each cut."""
    return cut_owner(Owner(cls, constants))


def cut_owner(owner):
    """The same of an Owner. The moving ones are lowered too: what a core cannot do in
    a line is refused here, before a program is made."""
    threads = {name: Thread(owner, method) for name, method in owner.threads.items()}
    Moving(owner, {name: each for name, each in threads.items() if lowers(each)})
    return threads
