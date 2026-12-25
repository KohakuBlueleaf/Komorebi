"""Moving threads as C++. A thread is one function, which a core enters at its start or
after a cut (a case label inside its loops): a go puts the live names in a message and
returns, an ask or a wait leaves them in a frame of the core's L1, an emit sends a value
to its owner's merge."""

import ast
import textwrap
from dataclasses import dataclass

from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.batch import Batch, Runtime
from komorebi.dsl.threads.front import MERGES, Merge, Object, Several, Tiles
from komorebi.dsl.threads.graph import ways_on
from komorebi.dsl.threads.lines import Lines, Unit, Value, cxx, state_cxx
from komorebi.errors import ProgramError

HEADER_WORDS = 1  # a message's word 0 is the runtime's
MESSAGE_WORDS = 64  # a message's most
FRAME_HEAD = 4  # km_threads.hpp kFrameHead, kBoxHead
BOX_HEAD = 4
QUESTION_WORDS = 3  # before a question's values: the runtime's, who asks, its frame
ANSWER_WORDS = 2  # before an answer: the runtime's, the thread's frame
ENTRIES_MOST = 255  # a handler's number is a byte
METHODS_MOST = 4  # thread methods of a class: a RUN command's handlers
FULL_BOX = 0  # a fault's site that is no line: a rank's box is full
STARTS_WORD = 9  # a RUN command's word: the methods that start; the count is word 0


@dataclass(frozen=True)
class Entry:
    """A way into the program for a message: its handler number, what it is for."""

    number: int
    said: str


def lowers(thread):
    """Whether a thread is one for pack's CPU: no tiles, no tensor."""
    typed = [thread.locals[a.arg].type for a in thread.definition.args.args[1:]]
    words = [node.word for node in thread.nodes if node.word is not None]
    kinds = [local.type for local in thread.locals.values()]
    kinds += [thread.typing.of(value) for word in words for value in word.values]
    return None not in typed and not any(isinstance(kind, Tiles) for kind in kinds)


def taken(kind, name, value):
    """The C++ line that names a value a word sends: a variable itself, which stays as
    it is while the word runs, or what an expression gives."""
    by = "&" if value.isidentifier() else ""
    return f"const {kind.cxx}{by} {name} = {value};"


class Moving:
    """A class's moving threads lowered, for any number of ranks: `entries`, the sites
    of the lines the card may stop at, the words of the longest message and of a frame.
    """

    def __init__(self, owner, threads):
        self.owner, self.unit = owner, Unit(owner)
        if len(threads) > METHODS_MOST:
            raise ProgramError(
                f"{owner.cls.__name__}: {len(threads)} thread methods, {METHODS_MOST} "
                "at most; make two classes"
            )
        self.entries = [Entry(n, name) for n, name in enumerate(threads, 1)]
        self.token = self.entry("the units' token")
        self.box = [self.entry("a value sent"), self.entry("a thread that waits")]
        self.words = HEADER_WORDS + 5  # the longest of these three, less the value
        self.value_words = 0  # of the longest answer or value sent
        self.state_words = 0  # of the largest state a frame keeps
        self.merges = {}  # a home -> (its merge's number, its C++)
        self.asked = {}  # a method -> (its questions' number, its Lines)
        self.batch = None  # (its questions' number, its Batch), a km.batch method
        self.pairs = {}  # (to, from), two thread methods -> (the type sent, its line)
        self.waits = any(
            node.word is not None and node.word.kind == "wait"
            for thread in threads.values()
            for node in thread.nodes
        )
        self.threads = [
            ThreadLines(thread, self, number)
            for number, thread in enumerate(threads.values(), 1)
        ]
        for lines in self.threads:
            lines.lower()
        self.held_words = max((lines.held_words for lines in self.threads), default=0)

    def entry(self, said):
        self.entries.append(Entry(len(self.entries) + 1, said))
        return self.entries[-1].number

    def message_bytes(self):
        return (4 * self.words + 63) // 64 * 64

    @property
    def frame_words(self):
        """Words of a frame; 0 when no thread of the class waits."""
        if not any(lines.framed for lines in self.threads):
            return 0
        return FRAME_HEAD + self.value_words + self.state_words + self.held_words

    @property
    def slot_words(self):
        """Words of a slot of the box; 0 when no value is sent to a thread."""
        return BOX_HEAD + max(self.value_words, 2) if self.pairs else 0

    def carries(self, lines, node, words, what, instead):
        """Notes a message of `words` words, refused when it is too long."""
        if words > MESSAGE_WORDS:
            lines.refuse(
                node,
                f"{what} and its message are {4 * words:,} B, {4 * MESSAGE_WORDS} at "
                "most",
                instead,
            )
        self.words = max(self.words, words)

    def merge(self, lines, node, name):
        """The entry of the messages that bring a value to home `name`."""
        if name not in self.merges:
            number = self.entry(f"a value for self.{name}")
            rule = self.owner.merges.get(name, MERGES["store"])
            at = f"{state_cxx(name)}(km_at)"
            if isinstance(rule, Merge):
                how = f"km::merge_{rule.name}({at}, km_value);"
            else:
                merged = self.unit.function(rule, lines, node)
                how = f"{at} = {merged.name}({at}, km_value);"
            kind = self.owner.placed[name].type
            if isinstance(kind, Tiles):
                lines.refuse(
                    node,
                    f"self.{name} holds tiles, and gets what is no tile",
                    "give it a tile of a state, or what a tile function makes",
                )
            self.carries(
                lines,
                node,
                HEADER_WORDS + 1 + kind.bytes // 4,
                f"an element of self.{name}",
                f"go to it, km.{spelling('word_go')}(self.{name}[i]), and set it",
            )
            self.merges[name] = (
                number,
                f"inline void merge_{name}(uint32_t km_at, const {kind.cxx}& km_value) "
                f"{{ {how} }}",
            )
        return self.merges[name][0]

    def question(self, lines, node, name):
        """(the entry of the questions to method `name`, the types it takes, its
        answer's, how it is called at the asking rank: None a batch method)."""
        if name in self.owner.batches:
            return self.batch_question(lines, node, name)
        if name not in self.asked:
            method = self.unit.function(self.owner.helpers[name], lines, node)
            if method.returns is None:
                lines.refuse(
                    node,
                    f"{name} gives no answer",
                    f"write def {name}(...) -> km.{spelling('u32')}, or its type",
                )
            if isinstance(method.returns, Several):
                lines.refuse(
                    node,
                    f"{name} answers with {len(method.returns.parts)} values",
                    f"an answer is one: write -> km.{spelling('words')}[n] or "
                    f"km.{spelling('floats')}[n], and the values in it",
                )
            kinds = [method.f.locals[a.arg].type for a in method.f.arguments()]
            what = f"{name}'s values"
            words = QUESTION_WORDS + sum(kind.bytes for kind in kinds) // 4
            self.carries(lines, node, words, what, "ask with less")
            self.answer(lines, node, name, method.returns)
            self.asked[name] = self.entry(f"a question to {name}"), method
        number, method = self.asked[name]
        kinds = [method.f.locals[a.arg].type for a in method.f.arguments()]
        return number, kinds, method.returns, method.name

    def batch_question(self, lines, node, name):
        if self.batch is None:
            batch = Batch(self.owner, name, self.unit)
            words = QUESTION_WORDS + batch.question.bytes // 4
            self.carries(lines, node, words, f"{name}'s values", "ask with less")
            self.answer(lines, node, name, batch.returns)
            self.batch = self.entry(f"a question to {name}"), batch
        number, batch = self.batch
        if batch.name != name:
            lines.refuse(
                node,
                f"a second batch method, {name} beside {batch.name}",
                "give one method both, or make two classes",
            )
        return number, [batch.question], batch.returns, None

    def answer(self, lines, node, name, kind):
        """Notes an answer of method `name`, a `kind`, that a frame takes."""
        words = kind.bytes // 4
        self.value_words = max(self.value_words, words)
        self.carries(
            lines, node, ANSWER_WORDS + words, f"{name}'s answer", "return less"
        )

    def value(self, lines, node, kind):
        """Notes a value of type `kind` that a frame or a slot of the box takes."""
        words = kind.bytes // 4
        self.value_words = max(self.value_words, words)
        self.carries(lines, node, BOX_HEAD + words, kind.name, "send less")

    def pair(self, lines, node, to, sender, kind):
        """The number of (method `to`, method `sender`): one type of value."""
        known, line = self.pairs.setdefault((to, sender), (kind, node.lineno))
        if known != kind:
            lines.refuse(
                node,
                f"{sender} gives {to} a {known.name} at line {line} and a {kind.name} "
                "here",
                "use one type",
            )
        names = [each.f.name for each in self.threads]
        return names.index(to) * METHODS_MOST + names.index(sender)

    # the files

    def batch_class(self, base, folder, addresses):
        """The class whose handler runs the threads and answers the batch method:
        `folder` threads.hpp's, `addresses` the names of the tensors compute is given.
        """
        begin = f"{BEGIN}\n"
        runtime = Runtime(
            f'#include "{(folder / "threads.hpp").as_posix()}"', begin, GATHER, END
        )
        words = self.message_bytes() // 4
        return self.batch[1].program_class(base, runtime, words, addresses)

    def header(self, name, ranks, places, frames, slots, spans, host=False):
        """threads.hpp for `ranks` ranks of `frames` frames and a box of `slots`:
        `places` {state: its Placement} in the order of their addresses, a table's own
        after its state's; `spans` {method: the range of ranks it runs on}, where not
        all; `host`: for ranks.cpp, which takes a question's row by itself."""
        runtime = "km_threads" if self.batch is None else "km_thread_batch"
        if host and self.batch is not None:
            runtime = "km_half"
        out = [
            f"// {name}, made by komorebi.dsl.threads for {ranks} ranks.",
            "#pragma once",
            "",
            f'#include "komorebi/device/messages/{runtime}.hpp"',
            "",
            "KM_FLOATS_BEGIN",
            "",
            "namespace km_program {",
            "",
        ]
        binds = []
        for state, place in places.items():
            kind = place.kind.cxx
            out.append(
                f"inline km::State<{kind}, {place.cxx}, {place.group}u, "
                f"{place.copies}u> {state_cxx(state)} = {{}};"
            )
            binds.append(
                f"{state_cxx(state)}.base = "
                f"reinterpret_cast<{kind}*>(at({len(binds)}));"
            )
            if place.cxx == "km::Table":
                binds.append(
                    f"{state_cxx(state)}.rule.words = reinterpret_cast<const uint32_t*>"
                    f"(at({len(binds)}));"
                )
        methods = [lines.f.name for lines in self.threads] + list(self.asked)
        methods += [self.batch[1].name] if self.batch else []
        spans = {each: spans.get(each, range(ranks)) for each in methods}
        spans = {each: f"{{{s.start}, {len(s)}}}" for each, s in spans.items()}
        for method, span in spans.items():
            out += [
                f"// The rank of index `at` of {method}.",
                f"inline uint32_t home_{method}(uint32_t at) {{",
                f"    return km::Span{span}.home(at);",
                "}",
            ]
        out += self.unit.source()
        out += self.batch[1].rows_function() if self.batch and not host else []
        out += ["", *(text for _, text in self.merges.values())]
        for lines in self.threads:
            out += ["", *lines.whole()]
        layout = [
            frames, self.frame_words, self.value_words,
            FRAME_HEAD + self.value_words + self.state_words,
            slots, self.token, *self.box, FULL_BOX,
            "{" + ", ".join(spans[lines.f.name] for lines in self.threads) + "}",
        ]  # fmt: skip
        out += [
            "",
            *self.program(binds, layout, host),
            "",
            "}  // namespace km_program",
        ]
        out += ["", "KM_FLOATS_END", ""]
        return "\n".join(out)

    def program(self, binds, layout, host):
        """The struct km::ThreadsRun runs."""
        units = ", ".join(str(lines.units) for lines in self.threads)
        framed = ", ".join("01"[lines.framed] for lines in self.threads)
        out = [
            "struct Program {",
            f"    static constexpr uint32_t kMethods = {len(self.threads)};",
            f"    static constexpr uint32_t kStarts = {STARTS_WORD};",
            f"    static constexpr uint32_t kBatch = "
            f"{self.batch[0] if self.batch else 0};",
            f"    static constexpr uint32_t kUnits[] = {{{units}}};",
            f"    static constexpr bool kFramed[] = {{{framed}}};",
            "    static constexpr km::ThreadLayout kLayout KM_IN_L1(layout) = {"
            + ", ".join(map(str, layout))
            + "};",
            "",
            *(self.batch[1].host_row() if self.batch and host else []),
            "    // The state's parts on this core: address `n` of the program's.",
            "    template <typename At>",
            "    static void bind(At at) {",
            *(f"        {line}" for line in binds or ["(void)at;"]),
            "    }",
            "",
            "    static void start(",
            "        km::Threads& km_t, uint32_t method, uint32_t index, "
            "const uint32_t* km_args",
            "    ) {",
            "        switch (method) {",
        ]
        for number, lines in enumerate(self.threads):
            out += [
                f"            case {number}:",
                f"                thread_{lines.f.name}"
                "(km_t, 0, index, nullptr, km_args);",
                "                return;",
            ]
        out += [
            "        }",
            "    }",
            "",
            "    // A frame's thread goes on at `entry` with the value it waited for.",
            "    static void resume(",
            "        km::Threads& km_t,",
            "        uint32_t entry,",
            "        const volatile uint32_t* in,",
            "        const uint32_t* km_args",
            "    ) {",
            "        switch (entry) {",
        ]
        for lines in self.threads:
            out += self.cases(lines, lines.resumes, "entry")
        out += [
            "        }",
            "    }",
            "",
            "    static void enter(",
            "        km::Threads& km_t,",
            "        uint32_t entry,",
            "        const volatile uint32_t* in,",
            "        const uint32_t* km_args",
            "    ) {",
            "        switch (entry) {",
        ]
        for name, (number, _) in self.merges.items():
            kind = self.owner.placed[name].type
            out += [
                f"            case {number}: {{",
                f"                {kind.cxx} value;",
                f"                km::Threads::get(in, {HEADER_WORDS + 1}, value);",
                f"                merge_{name}(in[{HEADER_WORDS}], value);",
                "                km_t.leave();",
                "                return;",
                "            }",
            ]
        for number, method in self.asked.values():
            out += [f"            case {number}: {{", *self.answered(method)]
            out += ["                return;", "            }"]
        for lines in self.threads:
            out += self.cases(lines, lines.cuts, "entry")
        out += [
            "            default:  // an answer: word 1 its thread's frame",
            "                if (km_t.answered(in)) {",
            "                    resume(km_t, entry, in + 2, km_args);",
            "                }",
        ]
        return [*out, "        }", "    }", "};"]

    @staticmethod
    def cases(lines, numbers, entry):
        if not numbers:
            return []
        return [
            *(f"            case {number}:" for number in numbers),
            f"                thread_{lines.f.name}(km_t, {entry}, 0, in, km_args);",
            "                return;",
        ]

    @staticmethod
    def answered(method):
        """The lines that answer a question at an asked method."""
        out, given, at = [], [], QUESTION_WORDS
        for argument in method.f.arguments():
            kind, name = method.f.locals[argument.arg].type, cxx(argument.arg)
            out.append(f"                {kind.cxx} {name};")
            out.append(f"                km::Threads::get(in, {at}, {name});")
            given.append(name)
            at += kind.bytes // 4
        call = f"{method.name}({', '.join(given)})"
        return [*out, f"                km_t.answer(in, {call});"]


class ThreadLines(Lines):
    """A thread's lines: `method` its number; `cuts` the entries it comes to in a
    message, `resumes` those it goes on at from its frame."""

    def __init__(self, thread, program, method):
        super().__init__(thread, program.unit)
        self.program, self.method = program, method
        self.words = {id(n.statement): n for n in thread.nodes if n.word is not None}
        self.cuts, self.resumes = [], []
        self.units = 1  # of the quota: its own message's, one more for a value emitted
        self.depth = 3
        self.held, self.held_words = {}, 0  # a held object's name -> its first word
        for name, local in thread.locals.items():
            if isinstance(local.type, Object):
                self.held[name] = self.held_words
                self.held_words += local.bytes // 4
        self.framed = bool(self.held) or thread.parks
        self.frame_site = self.no_frame(thread.definition) if self.framed else 0

    def stands(self):
        return True

    def lower(self):
        parameters = self.f.arguments()
        if len(parameters) > STARTS_WORD:
            self.refuse(
                self.f.definition,
                f"{len(parameters) - 1} arguments, {STARTS_WORD - 1} at most",
                "make some of them constants of the class",
            )
        self.block(self.f.definition.body)

    def return_(self, s):
        self.put("km_t.end();")
        self.put("return;")

    def make_object(self, s, target, value, text):
        """An object made in its place in the frame: every field 0, then __init__."""
        kind = self.f.locals[target.id].type
        if any(isinstance(n, ast.Name) and n.id == target.id for n in ast.walk(value)):
            self.refuse(
                s,
                f"{target.id} is made again in its own place, from its own fields",
                "take what is needed into a name first",
            )
        self.put(f"km::clear({text});")
        if kind.cls.__init__ is not object.__init__:
            lines = self.unit.function(kind.cls.__init__, self, value, kind)
            self.put(f"{self.called(value, lines, f'{text}.').text};")
        elif value.args:
            self.refuse(s, f"{kind.cls.__name__} takes no values", "give it none")

    def statement(self, s):
        node = self.words.get(id(s))
        if node is None:
            super().statement(s)
            return
        self.once(s)
        word = node.word
        self.put(f"// {ast.unparse(word.call)}")
        getattr(self, f"word_{word.kind}")(node, word)
        if isinstance(s, ast.AugAssign):  # the answer has a name: now the sum
            answer = ast.copy_location(ast.Name(word.result, ast.Load()), s)
            self.augmented(ast.copy_location(ast.AugAssign(s.target, s.op, answer), s))

    # a thread's state in a message and in its frame

    def entry(self, node, entries):
        """A new way into the thread, after or at `node`'s word."""
        said = f"{self.f.name}, line {node.line}, `{ast.unparse(node.word.call)}`"
        number = self.program.entry(said)
        if number > ENTRIES_MOST:
            self.refuse(
                node.statement,
                f"more than {ENTRIES_MOST} cuts in the class",
                "make two classes",
            )
        entries.append(number)
        return number

    def places(self, state, first):
        """[(word, C++ name)] of a state from word `first` on, and the word after it;
        held objects stay where they are."""
        places, at = [], first
        for local in state:
            if not isinstance(local.type, Object):
                places.append((at, cxx(local.name)))
                at += local.bytes // 4
        return places, at

    def message(self, to, places):
        """The lines that write a message to rank `to`: [(its word, C++ value)]."""
        if places:
            self.put(f"if (uint32_t* km_out = km_t.out({to})) {{")
            for at, value in places:
                self.put(f"    km::Threads::set(km_out, {at}, {value});")
            self.put("}")

    def put_state(self, node, state, to):
        """The lines that put a state in the message to send to rank `to`."""
        places, words = self.places(state, HEADER_WORDS)
        self.program.carries(
            self,
            node.statement,
            words,
            "what is in use here",
            f"keep the large value in a km.{spelling('home')}",
        )
        self.message(to, places)

    def enter(self, number, state):
        """The label a message's thread goes on at: its state taken back."""
        self.put("if (false) {")
        places = self.places(state, HEADER_WORDS)[0]
        self.put(f"    case {number}:" + (";" if not places else ""))
        for at, name in places:
            self.put(f"    km::Threads::get(km_in, {at}, {name});")
        self.put("}")

    def keep_state(self, node, state):
        """The lines that put a state in the thread's frame."""
        places, words = self.places(state, 0)
        self.program.state_words = max(self.program.state_words, words)
        site = self.no_frame(node.statement)
        self.put(f"uint32_t* km_saved = km_t.hold({site});")
        for at, name in places:
            self.put(f"km::Threads::set(km_saved, {at}, {name});")

    def go_on(self, node, number, state, took=()):
        """The label a thread goes on at from its frame, with the value it waited for:
        `took` the lines that take that."""
        self.put("if (false) {")
        self.put(f"    case {number}: {{")
        self.depth += 2
        self.put(f"const uint32_t* km_saved = km_t.hold({self.frame_site});")
        for at, name in self.places(state, 0)[0]:
            self.put(f"km::Threads::get(km_saved, {at}, {name});")
        for line in took:
            self.put(line)
        self.depth -= 2
        self.put("    }")
        self.put("}")

    def no_frame(self, node):
        return self.site(
            node,
            ProgramError,
            "no free frame: {seen} threads wait on this core already; make the program "
            "with more, frames=",
        )

    # the words

    def index_of(self, node, word):
        count = self.owner.count(word.name)
        return self.index(word.call, word.index, count if count is not None else 1)

    def opened(self, *lines):
        self.put("{")
        self.depth += 1
        for line in lines:
            self.put(line)

    def closed(self):
        self.depth -= 1
        self.put("}")

    def word_go(self, node, word):
        state = self.f.kept(node, node.after)
        number = self.entry(node, self.cuts)
        to = self.temporary()
        self.opened(
            f"const uint32_t {to} = {state_cxx(word.name)}.owner"
            f"({self.index_of(node, word)}, km_rank);",
            f"if ({to} != km_rank) {{",
        )
        self.depth += 1
        self.put_state(node, state, to)
        self.put(f"km_t.go({to}, {number});")
        self.put("return;")
        self.closed()
        self.closed()
        self.enter(number, state)

    def is_last(self, node):
        after = node.next[0]
        return after is self.f.end or isinstance(after.statement, ast.Return)

    def word_emit(self, node, word):
        kind = self.owner.placed[word.name].type
        merge = self.program.merge(self, node.statement, word.name)
        last = self.is_last(node)
        if not last:
            self.wait_unit(node)
        at, value, to = (self.temporary() for _ in range(3))
        given = self.fit(
            self.value(word.values[0]), kind, node.statement, f"self.{word.name}"
        )
        self.opened(
            f"const uint32_t {at} = {self.index_of(node, word)};",
            taken(kind, value, given),
            f"const uint32_t {to} = {state_cxx(word.name)}.owner({at}, km_rank);",
            f"if ({to} == km_rank) {{",
            f"    merge_{word.name}({at}, {value});",
        )
        self.given_away(last, to, merge, (at, value))

    def given_away(self, last, to, entry, words):
        """The rest of an emit or a send: done at this rank, else a message."""
        if last:
            self.put("    km_t.end();")
        self.put("} else {")
        self.depth += 1
        self.message(to, list(enumerate(words, HEADER_WORDS)))
        self.put(f"km_t.{'last' if last else 'emit'}({to}, {entry});")
        self.depth -= 1
        self.put("}")
        if last:
            self.put("return;")
        self.closed()

    def wait_unit(self, node):
        """A line that takes a unit of the quota: with none free the thread goes round
        its own core, or waits in its frame, and comes back to the line."""
        self.units = 2
        state = self.f.kept(node, node.before)
        if self.held:
            number = self.entry(node, self.resumes)
            self.go_on(node, number, state)
        else:
            number = self.entry(node, self.cuts)
            self.enter(number, state)
        self.put("if (!km_t.unit()) {")
        self.depth += 1
        if self.held:
            self.keep_state(node, state)
            self.put(f"km_t.later({number}, {self.own_index()});")
        else:
            self.put_state(node, state, "km_rank")
            self.put(f"km_t.again({number});")
        self.put("return;")
        self.closed()

    def own_index(self):
        """The thread's index, or 2^32 - 1 when its name holds another value."""
        return cxx(self.f.index) if self.f.index_stays else "0xFFFFFFFFu"

    def result(self, node, word, kind):
        """The lines that give the word's answer, a `kind` at `km_in`, its name."""
        if word.result is None:
            return []
        local = self.f.locals[word.result]
        if local.type == kind:
            return [f"km::Threads::get(km_in, 0, {cxx(word.result)});"]
        name = self.temporary()
        text = self.fit(Value(name, kind), local.type, node.statement, word.result)
        return [
            f"{kind.cxx} {name};",
            f"km::Threads::get(km_in, 0, {name});",
            f"{cxx(word.result)} = {text};",
        ]

    def comes_again(self, node):
        """The way back to an ask for a thread that came by a go and finds no frame: it
        goes round its core until an answer frees one. None: it has one, its state is
        too long for a message, or a thread of the class waits, maybe for ever."""
        came = any(
            other.word is not None
            and other.word.kind == "go"
            and node in ways_on(other)
            for other in self.f.nodes
        )
        state = self.f.kept(node, node.before)
        if self.held or not came or self.program.waits:
            return None
        if self.places(state, HEADER_WORDS)[1] > MESSAGE_WORDS:
            return None
        number = self.entry(node, self.cuts)
        self.enter(number, state)
        return number

    def word_ask(self, node, word):
        """The question: here when the method is asked at this rank, else a message, and
        the thread waits in its frame."""
        question, kinds, returns, local = self.program.question(
            self, node.statement, word.name
        )
        state = self.f.kept(node, node.after - {word.result})
        again = self.comes_again(node)
        number = self.entry(node, self.resumes)
        to = self.temporary()
        index = self.word(word.index, "an index")
        self.opened(f"const uint32_t {to} = home_{word.name}({index});")
        given = []
        for kind, argument in zip(kinds, word.values, strict=True):
            what = f"what {word.name} takes"
            text = self.fit(self.value(argument), kind, argument, what)
            given.append((self.temporary(), kind))
            self.put(taken(kind, given[-1][0], text))
        if local is not None:
            answer = f"{local}({', '.join(name for name, _ in given)})"
            self.put(f"if ({to} == km_rank) {{")
            if word.result is not None:
                kind = self.f.locals[word.result].type
                answer = self.fit(
                    Value(answer, returns), kind, node.statement, word.result
                )
                answer = f"{cxx(word.result)} = {answer}"
            self.put(f"    {answer};")
            self.put("} else {")
        else:
            self.put("{")
        self.depth += 1
        if again is not None:
            self.put("if (!km_t.room()) {")
            self.depth += 1
            self.put_state(node, self.f.kept(node, node.before), "km_rank")
            self.put(f"km_t.go(km_rank, {again});")
            self.put("return;")
            self.closed()
        self.keep_state(node, state)
        places, at = [], QUESTION_WORDS
        for name, kind in given:
            places.append((at, name))
            at += kind.bytes // 4
        self.message(to, places)
        self.put(f"km_t.ask({to}, {question}, {number}, {self.own_index()});")
        self.put("return;")
        self.closed()
        self.closed()
        self.go_on(node, number, state, self.result(node, word, returns))

    def word_send(self, node, word):
        kind = self.f.typing.of(word.values[0])
        s = node.statement
        self.program.value(self, s, kind)
        pair = self.program.pair(self, s, word.name, self.f.name, kind)
        self.wait_unit(node)
        at, value, to = (self.temporary() for _ in range(3))
        given = self.fit(self.value(word.values[0]), kind, s, "the value")
        self.opened(
            f"const uint32_t {at} = {self.word(word.index, 'an index')};",
            taken(kind, value, given),
            f"const uint32_t {to} = home_{word.name}({at});",
            f"if ({to} == km_rank) {{",
            f"    km_t.deliver({pair}, {at}, {self.own_index()}, {value});",
        )
        words = (f"km_t.numbered({pair}, {to})", at, self.own_index(), value)
        self.given_away(False, to, self.program.box[0], words)

    def word_wait(self, node, word):
        s = node.statement
        if word.result is None:
            self.refuse(
                s,
                "the value has no name, and its type is not told",
                f"write value: T = {ast.unparse(word.call)}",
            )
        kind = self.f.locals[word.result].type
        self.program.value(self, s, kind)
        pair = self.program.pair(self, s, self.f.name, word.name, kind)
        state = self.f.kept(node, node.after - {word.result})
        number = self.entry(node, self.resumes)
        source = self.temporary()
        me = self.own_index()
        self.opened(
            f"const uint32_t {source} = {self.word(word.index, 'an index')};",
            f"if (!km_t.take({pair}, {me}, {source}, {cxx(word.result)})) {{",
        )
        self.depth += 1
        self.keep_state(node, state)
        self.put(f"km_t.wait({pair}, {me}, {source}, {number});")
        self.put("return;")
        self.closed()
        self.closed()
        self.go_on(node, number, state, self.result(node, word, kind))

    def whole(self):
        thread = self.f
        index, *shared = thread.definition.args.args[1:]
        once = "KM_ONCE " if self.framed else ""  # it is entered from more places
        out = [
            f"// {thread.where.cls}.{thread.name}",
            f"{once}inline void thread_{thread.name}(",
            "    km::Threads& km_t,",
            "    uint32_t km_entry,",
            "    uint32_t km_index,",
            "    const volatile uint32_t* km_in,",
            "    const uint32_t* km_args",
            ") {",
            "    [[maybe_unused]] const uint32_t km_rank = km_t.rank();  // read once",
            *self.locals_(self.held),
        ]
        for at, argument in enumerate(shared, 1):
            out.append(f"    km::Threads::get(km_args, {at}, {cxx(argument.arg)});")
        if self.held:
            out.append(f"    km_t.hold({self.frame_site});")
        for name, word in self.held.items():
            kind = self.unit.cxx(self.f.locals[name].type)
            out.append(
                f"    {kind}& {cxx(name)} = *reinterpret_cast<{kind}*>"
                f"(km_t.held() + {word});"
            )
        out += [
            "    switch (km_entry) {",
            "        case 0:",
            f"            {cxx(index.arg)} = km_index;",
            *([f"            km_t.hold({self.frame_site});"] if self.framed else []),
            *self.body,
            "    }",
            "    km_t.end();",
            "}",
        ]
        return out


# The threads of a run, in its handler: what it begins with, a packet, its end.
BEGIN = """\
km_messages.seeded();
invalidate_l1_cache();  // the host wrote the state
const auto km_address = [&](uint32_t n) {
    return compute.arg(km::kMessagesCArgs + n);
};
km_program::Program::bind([&](uint32_t n) {
    return km_address(4 + n);
});
#if defined(TRISC_PACK)
const uint32_t km_args[] = {
    command.a0, command.a1, command.a2, command.a3, command.a4,
    command.a5, command.a6, command.a7, command.a8, command.a9
};
const km::ThreadMemory km_memory = {
    reinterpret_cast<uint32_t*>(km_address(0)),
    reinterpret_cast<uint32_t*>(km_address(1)),
    reinterpret_cast<uint32_t*>(km_address(2)),
    reinterpret_cast<uint32_t*>(km_address(3))
};
km::ThreadsRun<km_program::Program> km_threads(km_messages, km_memory, km_args);
if (!km_messages.counter()) {
    km_threads.begin();
}
#endif"""
PACKET = "PACK((km_threads.packet(km_packet)));"
END = """\
PACK((km_threads.close()));
__sync_synchronize();  // the host reads the state next"""
# A packet's questions to the batch method, on every compute CPU, then the others.
GATHER = """\
for (uint32_t km_arrived = 0; km_arrived < km_packet.count; km_arrived++) {
    (void)km_packet[km_arrived];
    if (km_messages.handler() == km_program::Program::kBatch) {
        km_batch[km_batched++] = km_arrived;
    }
}
""" + PACKET


def compute_source(name, methods):
    """The compute kernel of a program whose threads do no tile work."""
    return f"""\
// {name}'s compute kernel, made by komorebi.dsl.threads: pack's CPU runs the threads,
// unpack hands it the packets.
#include <stdint.h>

#include "api/compute/common.h"
#include "komorebi/device/messages/km_messages.hpp"
#include "komorebi/device/km_worker.hpp"
#include "threads.hpp"

void kernel_main() {{
    km::Compute compute;
    compute.run([&](const km_command_t& command) {{
        if (km::handler(command) - 1u >= {methods}u) {{
            return;  // not a RUN of the program's threads
        }}
        km::Messages km_messages(compute, command);
{textwrap.indent(BEGIN, " " * 8)}
        while (km::Packet km_packet = km_messages.next()) {{
            {PACKET}
            km_messages.done(km_packet);
        }}
{textwrap.indent(END, " " * 8)}
    }});
}}
"""
