"""Moving threads as C++. A thread is one function, which a core enters at its start or
after a cut (a case label inside its loops): a go puts the live names in a message and
returns, an emit sends a value to its owner's merge."""

import ast
from dataclasses import dataclass

from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import MERGES, NAME_OF, Merge, Tiles
from komorebi.dsl.threads.lines import Lines, Unit, cxx

HEADER_WORDS = 1  # a message's word 0 is the runtime's
MESSAGE_WORDS = 64  # a message's most
ENTRIES_MOST = 255  # a handler's number is a byte
ARGUMENTS_MOST = 9  # a RUN command's words less the count of threads


@dataclass(frozen=True)
class Entry:
    """A way into the program for a message: its handler number, what it is for."""

    number: int
    said: str


def lowers(thread):
    """Whether a thread is one for pack's CPU: no tiles, no tensor, no wait."""
    tiles = any(isinstance(local.type, Tiles) for local in thread.locals.values())
    words = {node.word.kind for node in thread.nodes if node.word is not None}
    return (
        not tiles
        and words <= {"go", "emit"}
        and all(
            thread.locals[a.arg].type is not None
            for a in thread.definition.args.args[1:]
        )
    )


class Moving:
    """A class's moving threads lowered, for any number of ranks: `entries`, the sites
    of the lines the card may stop at, the words of the longest message."""

    def __init__(self, owner, threads):
        self.owner, self.unit = owner, Unit(owner)
        self.entries = [Entry(n, name) for n, name in enumerate(threads, 1)]
        self.token = self.entry("the units' token")
        self.words = HEADER_WORDS + 3  # the token's, the least
        self.merges = {}  # a home -> (its merge's Entry, its C++)
        self.threads = [
            ThreadLines(thread, self, number)
            for number, thread in enumerate(threads.values(), 1)
        ]
        for lines in self.threads:
            lines.lower()

    def entry(self, said):
        self.entries.append(Entry(len(self.entries) + 1, said))
        return self.entries[-1].number

    def message_bytes(self):
        return (4 * self.words + 63) // 64 * 64

    def merge(self, lines, node, name):
        """The entry of the messages that bring a value to home `name`."""
        if name not in self.merges:
            number = self.entry(f"a value for self.{name}")
            rule = self.owner.merges.get(name, MERGES["store"])
            at = f"{cxx(name)}(km_at)"
            if isinstance(rule, Merge):
                how = f"km::merge_{rule.name}({at}, km_value);"
            else:
                merged = self.unit.function(rule, lines, node)
                how = f"{at} = {merged.name}({at}, km_value);"
            kind = self.owner.placed[name].type
            words = HEADER_WORDS + 1 + kind.bytes // 4
            if words > MESSAGE_WORDS:
                lines.refuse(
                    node,
                    f"an element of self.{name} is {kind.bytes:,} B, and a message "
                    f"carries {4 * (MESSAGE_WORDS - HEADER_WORDS - 1)}",
                    f"go to it, km.{spelling('word_go')}(self.{name}[i]), and set it",
                )
            self.words = max(self.words, words)
            self.merges[name] = (
                number,
                f"inline void merge_{name}(uint32_t km_at, const {kind.cxx}& km_value) "
                f"{{ {how} }}",
            )
        return self.merges[name][0]

    # the files

    def header(self, name, ranks, places):
        """threads.hpp for `ranks` ranks: `places` {state: its Placement} in the order
        of their addresses, a table's own after its state's."""
        out = [
            f"// {name}, made by komorebi.dsl.threads for {ranks} ranks.",
            "#pragma once",
            "",
            '#include "komorebi/device/messages/km_threads.hpp"',
            "",
            "namespace km_program {",
            "",
        ]
        binds = []
        for state, place in places.items():
            kind = place.kind.cxx
            out.append(
                f"inline km::State<{kind}, {place.cxx}, {place.group}u, "
                f"{place.copies}u> {cxx(state)} = {{}};"
            )
            binds.append(
                f"{cxx(state)}.base = reinterpret_cast<{kind}*>(at({len(binds)}));"
            )
            if place.cxx == "km::Table":
                binds.append(
                    f"{cxx(state)}.rule.words = reinterpret_cast<const uint32_t*>"
                    f"(at({len(binds)}));"
                )
        out += self.unit.source()
        out += ["", *(text for _, text in self.merges.values())]
        for lines in self.threads:
            out += ["", *lines.whole()]
        out += ["", *self.program(binds), "", "}  // namespace km_program", ""]
        return "\n".join(out)

    def program(self, binds):
        """The struct km::ThreadsRun runs."""
        out = [
            "struct Program {",
            f"    static constexpr uint32_t kMethods = {len(self.threads)};",
            f"    static constexpr uint32_t kToken = {self.token};",
            "",
            "    // The state's parts on this core: address `n` of the program's.",
            "    template <typename At>",
            "    static void bind(At at) {",
            *(f"        {line}" for line in binds),
            "    }",
            "",
            "    static uint32_t units(uint32_t method) {",
            "        static constexpr uint8_t kUnits[] = {"
            + ", ".join(str(lines.units) for lines in self.threads)
            + "};",
            "        return kUnits[method - 1];",
            "    }",
            "",
            "    static void start(",
            "        km::Threads& km_t, uint32_t method, uint32_t index, "
            "const uint32_t* km_args",
            "    ) {",
            "        switch (method) {",
        ]
        for lines in self.threads:
            out += [
                f"            case {lines.method}:",
                f"                thread_{lines.f.name}"
                "(km_t, 0, index, nullptr, km_args);",
                "                return;",
            ]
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
        for lines in self.threads:
            if lines.cuts:
                out += [f"            case {number}:" for number in lines.cuts]
                out += [
                    f"                thread_{lines.f.name}"
                    "(km_t, entry, 0, in, km_args);",
                    "                return;",
                ]
        return [*out, "        }", "    }", "};"]


class ThreadLines(Lines):
    """A thread's lines: `method` its number, `cuts` the entries after its cuts."""

    def __init__(self, thread, program, method):
        super().__init__(thread, program.unit)
        self.program, self.method = program, method
        self.words = {id(n.statement): n for n in thread.nodes if n.word is not None}
        self.cuts = []
        self.units = 1  # of the quota: its own message's, one more for a value emitted
        self.depth = 3

    def stands(self):
        return True

    def lower(self):
        parameters = self.f.arguments()
        if len(parameters) > ARGUMENTS_MOST + 1:
            self.refuse(
                self.f.definition,
                f"{len(parameters) - 1} arguments, {ARGUMENTS_MOST} at most",
                "make some of them constants of the class",
            )
        self.block(self.f.definition.body)

    def return_(self, s):
        self.put("km_t.end();")
        self.put("return;")

    def statement(self, s):
        node = self.words.get(id(s))
        if node is None:
            super().statement(s)
            return
        self.once(s)
        word = node.word
        self.put(f"// line {s.lineno}: {ast.unparse(word.call)}")
        method = getattr(self, f"word_{word.kind}", None)
        if method is None:
            self.refuse(s, f"km.{spelling(NAME_OF[word.kind])} is not lowered", "")
        method(node, word)

    # a message's words

    def entry(self, node):
        """A new way into the thread, after or at `node`'s word."""
        said = f"{self.f.name}, line {node.line}"
        number = self.program.entry(said)
        if number > ENTRIES_MOST:
            self.refuse(
                node.statement,
                f"more than {ENTRIES_MOST} cuts in the class",
                "two classes",
            )
        self.cuts.append(number)
        return number

    def moved(self, state):
        """[(word, C++ name)] of a state in a message, and the message's words."""
        places, at = [], HEADER_WORDS
        for local in state:
            places.append((at, cxx(local.name)))
            at += local.bytes // 4
        return places, at

    def put_state(self, node, state):
        places, words = self.moved(state)
        if words > MESSAGE_WORDS:
            self.refuse(
                node.statement,
                f"{4 * (words - HEADER_WORDS):,} B are in use here, and a message "
                f"carries {4 * (MESSAGE_WORDS - HEADER_WORDS)}",
                f"keep the large value in a km.{spelling('home')}",
            )
        self.program.words = max(self.program.words, words)
        for at, name in places:
            self.put(f"km_t.put({at}, {name});")

    def enter(self, number, state):
        """The label a message's thread goes on at: its state taken back."""
        self.put("if (false) {")
        self.put(f"    case {number}:")
        for at, name in self.moved(state)[0]:
            self.put(f"    km::Threads::get(km_in, {at}, {name});")
        self.put("}")

    # the words

    def index_of(self, node, word):
        count = self.owner.count(word.name)
        return self.index(word.call, word.index, count if count is not None else 1)

    def word_go(self, node, word):
        state = self.f.kept(node, node.after)
        number = self.entry(node)
        to = self.temporary()
        self.put("{")
        self.depth += 1
        self.put(
            f"const uint32_t {to} = {cxx(word.name)}.owner"
            f"({self.index_of(node, word)}, km_t.rank());"
        )
        self.put(f"if ({to} != km_t.rank()) {{")
        self.depth += 1
        self.put_state(node, state)
        self.put(f"km_t.go({to}, {number});")
        self.put("return;")
        self.depth -= 1
        self.put("}")
        self.depth -= 1
        self.put("}")
        self.enter(number, state)

    def word_emit(self, node, word):
        kind = self.owner.placed[word.name].type
        merge = self.program.merge(self, node.statement, word.name)
        after = node.next[0]
        last = after is self.f.end or isinstance(after.statement, ast.Return)
        if not last:
            self.wait_unit(node)
        at, value, to = (self.temporary() for _ in range(3))
        given = self.fit(
            self.value(word.values[0]), kind, node.statement, f"self.{word.name}"
        )
        self.put("{")
        self.depth += 1
        self.put(f"const uint32_t {at} = {self.index_of(node, word)};")
        self.put(f"const {kind.cxx} {value} = {given};")
        self.put(f"const uint32_t {to} = {cxx(word.name)}.owner({at}, km_t.rank());")
        self.put(f"if ({to} == km_t.rank()) {{")
        self.put(f"    merge_{word.name}({at}, {value});")
        if last:
            self.put("    km_t.end();")
        self.put("} else {")
        self.put(f"    km_t.put({HEADER_WORDS}, {at});")
        self.put(f"    km_t.put({HEADER_WORDS + 1}, {value});")
        self.put(f"    km_t.{'last' if last else 'emit'}({to}, {merge});")
        self.put("}")
        if last:
            self.put("return;")
        self.depth -= 1
        self.put("}")

    def wait_unit(self, node):
        """A line that takes a unit of the quota: with none free the thread goes round
        its own core and comes back to the line."""
        self.units = 2
        state = self.f.kept(node, node.before)
        number = self.entry(node)
        self.enter(number, state)
        self.put("if (!km_t.unit()) {")
        self.depth += 1
        self.put_state(node, state)
        self.put(f"km_t.again({number});")
        self.put("return;")
        self.depth -= 1
        self.put("}")

    def whole(self):
        thread = self.f
        index, *shared = thread.definition.args.args[1:]
        out = [
            f"// {thread.where.cls}.{thread.name}, line {thread.definition.lineno}",
            f"inline void thread_{thread.name}(",
            "    km::Threads& km_t,",
            "    uint32_t km_entry,",
            "    uint32_t km_index,",
            "    const volatile uint32_t* km_in,",
            "    const uint32_t* km_args",
            ") {",
            *self.locals_(),
        ]
        for at, argument in enumerate(shared, 1):
            out.append(f"    km::Threads::get(km_args, {at}, {cxx(argument.arg)});")
        out += [
            "    switch (km_entry) {",
            "        case 0:",
            f"            {cxx(index.arg)} = km_index;",
            *self.body,
            "    }",
            "    km_t.end();",
            "}",
        ]
        return out


COMPUTE = """\
// {name}'s compute kernel, made by komorebi.dsl.threads: pack's CPU runs the threads,
// unpack hands it the packets.
#include <stdint.h>

#include "api/compute/common.h"
#include "komorebi/device/messages/km_messages.hpp"
#include "komorebi/device/km_worker.hpp"

#if defined(TRISC_PACK)
#include "threads.hpp"
#endif

void kernel_main() {{
    km::Compute compute;
    compute.run([&](const km_command_t& command) {{
        if (km::handler(command) - 1u >= {methods}u) {{
            return;  // not a RUN of the program's threads
        }}
        km::Messages messages(compute, command);
        messages.seeded();
#if defined(TRISC_PACK)
        invalidate_l1_cache();  // the host wrote the state
        const auto address = [&](uint32_t n) {{
            return compute.arg(km::kMessagesCArgs + 1 + n);
        }};
        km_program::Program::bind(address);
        const uint32_t args[] = {{
            command.a0, command.a1, command.a2, command.a3, command.a4,
            command.a5, command.a6, command.a7, command.a8, command.a9
        }};
        km::ThreadsRun<km_program::Program> threads(
            messages,
            reinterpret_cast<uint32_t*>(compute.arg(km::kMessagesCArgs)),
            km::handler(command),
            args
        );
        if (!messages.counter()) {{
            threads.begin();
        }}
#endif
        while (km::Packet packet = messages.next()) {{
            PACK((threads.packet(packet)));
            messages.done(packet);
        }}
        PACK((threads.close()));
        __sync_synchronize();  // the host reads the state next
    }});
}}
"""
