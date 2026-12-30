"""The check of a build's compute code that the packer and the unpackers are set for the
format of each buffer they take. Set for another, a page is written or read as that one:
the numbers are wrong and nothing says so."""

import re

from komorebi.dsl.compile import shared
from komorebi.dsl.compile.records import Refused

# what sets a format: name -> the unit of each argument
SETS = {
    "KM_PACK_FORMAT": ("pack",),
    "pack_reconfig_data_format": ("pack",),
    "KM_UNPACK_FORMAT_A": ("a",),
    "reconfig_data_format_srca": ("a",),
    "KM_UNPACK_FORMATS": ("a", "b"),
    "reconfig_data_format": ("a", "b"),
    "km::tf32_formats": ("a", "b"),
}
# what takes a buffer in a format: name -> (argument, unit) of each
TAKES = {
    "pack_tile": ((1, "pack"),),
    "copy_tile": ((0, "a"),),
    "matmul_block": ((0, "b"), (1, "a")),
    "llk_unpack_AB_matmul": ((0, "b"), (1, "a")),
    "unary_bcast": ((0, "a"), (0, "b")),  # by its format one or the other
}
UNITS = {"pack": "the packer", "a": "unpack's source A", "b": "unpack's source B"}
START = "compute_kernel_hw_startup"
SITE = re.compile(r"Per\d+$")  # an arrival's, one a reduce of it
LOOPS = ("for", "while", "do")
TOKEN = re.compile(
    r"//(?: line (?P<line>\d+))?[^\n]*|(?P<open>\{)|(?P<close>\})|(?P<end>;)"
    r"|\busing namespace (?P<space>\w+)"
    r"|\b(?P<name>\w+) = (?:km::block_half\((?P<half>\w+),[^;]*"
    r"|(?:[^;?{}]*\? )?(?P<one>[\w.]+)(?: : (?P<other>[\w.]+))?)(?=;)"
    r"|km::pack_format<(?P<index>\w+)>"
    r"|\b(?P<call>[\w:]+)(?:<[^;(){}]*>)?\((?=(?P<rest>[^;{}]*))"
)


def arguments(text):
    """The arguments of a call, from the text after its parenthesis."""
    parts, depth, last = [], 0, 0
    for at, sign in enumerate(text):
        if sign in "([":
            depth += 1
        elif sign in ")]" and depth:
            depth -= 1
        elif sign == ")" or (sign == "," and not depth):
            parts.append(text[last:at].strip())
            last = at + 1
            if sign == ")":
                break
    return parts


def joined(one, other):
    return {unit: one[unit] | other[unit] for unit in one}


def named(buffers):
    """{name or index in the source: the formats of the buffers it may be}."""
    found = {}
    for buffer in buffers:
        for name in (buffer.name, buffer.index_a, buffer.index_b):
            if name is not None:
                known = found.setdefault(str(name), set())
                known.add(buffer.dtype)
    return found


class Walk:
    """A source walked in the order it runs, `held` the formats each unit may be set for
    there: a loop's lines twice (a lambda's too: the commands', an arrival's each), the
    ways of an if joined, and `every` format after an overlay's part, another source.
    A name not known, a hand-written line's, is passed over."""

    def __init__(self, text, formats, spaces, active, held, every):
        self.text, self.tokens = text, list(TOKEN.finditer(text))
        self.formats, self.spaces, self.active = formats, spaces, active
        self.every = every
        self.names, self.line, self.started = {}, "", held
        self.wrong = {}
        self.body(0, dict(held))

    def of(self, name):
        """The formats of a buffer's name or index at this place (None: not known)."""
        short = SITE.sub(
            "", name.partition(".")[0]
        )  # kWrite0.mover_a, kArrival0Per1.cb
        return self.names.get(name) or self.formats.get(short)

    def body(self, at, held):
        """Walks to the brace that closes this body: (the place after it, held)."""
        begin = self.tokens[at - 1].end() if at else 0
        before = None  # an if's formats before it, while an else may follow
        while at < len(self.tokens):
            token = self.tokens[at]
            at += 1
            if token["open"]:
                head = self.code(begin, token)
                words = re.findall(r"\w+", head)[:2] or [""]
                loop = words[0] in LOOPS or "[&]" in head
                if loop:
                    held = joined(held, self.body(at, dict(held))[1])
                entry = before if words[0] == "else" and before else held
                end, after = self.body(at, dict(entry))
                if words[0] == "else":
                    whole = words[1:] != ["if"]
                    held = joined(held, after if whole else joined(after, entry))
                    before = None if whole else entry
                elif words[0] == "if":
                    other = re.match(r"\s*else\b", self.text[self.ends(end) :])
                    before = held if other else None
                    held = after if other else joined(held, after)
                elif loop or words[0] in ("case", "default"):
                    held = joined(held, after)
                else:
                    held = after
                at, begin = end, self.ends(end)
            elif token["close"]:
                return at, held
            elif token["end"]:
                head = self.code(begin, token)
                if head.count("(") <= head.count(")"):  # not one of a for's own
                    begin = token.end()
            else:
                self.take(token, held)
        return at, held

    def code(self, begin, token):
        """The text from `begin` to `token` without its comments."""
        return re.sub(r"//[^\n]*", "", self.text[begin : token.start()])

    def ends(self, at):
        return self.tokens[at - 1].end()

    def take(self, token, held):
        """A line's number, a name, or a call that sets a format or takes a buffer."""
        self.line = token["line"] or self.line
        if token["space"] in self.spaces:
            self.formats = self.formats | self.spaces[token["space"]]
        elif token["name"]:
            ends = [
                self.of(token[end]) for end in ("half", "one", "other") if token[end]
            ]
            self.names.pop(token["name"], None)
            if all(ends):
                self.names[token["name"]] = set().union(*ends)
        elif token["index"]:
            held["pack"] = self.of(token["index"]) or {None}
        elif token["call"]:
            self.call(token["call"], arguments(token["rest"]), held)

    def call(self, name, given, held):
        if name == START and given:
            for unit, buffer in (("a", 0), ("b", -2), ("pack", -1)):
                held[unit] = self.of(given[max(buffer, -len(given))]) or {None}
            self.started = dict(held)
        elif name == "call":  # km_part.call(command)
            for unit in UNITS:
                held[unit] = self.every if self.active[unit == "pack"] else held[unit]
        elif name in SETS:
            units = SETS[name]
            if self.active["pack" in units] or not name.startswith("KM_"):
                for unit, buffer in zip(units, given, strict=False):
                    held[unit] = self.of(buffer) or {None}
        for at, unit in TAKES.get(name, ()):
            formats = self.of(given[at]) if at < len(given) else None
            if formats is not None and not held[unit] <= formats:
                others = held[unit] - formats
                self.wrong[name, given[at]] = (self.line, unit, formats, others)

    def refuse(self, title):
        """Raises the first buffer taken with its unit set for another format."""
        for (call, buffer), (line, unit, own, others) in self.wrong.items():
            told = " or ".join(sorted(each or "no buffer of tiles" for each in others))
            raise Refused(
                f"{title}, line {line or '?'}: {call} takes {buffer} "
                f"({' or '.join(sorted(own))}) where {UNITS[unit]} is set for {told}: "
                "its numbers would be wrong. This is a fault of Komorebi's compiler, "
                "not of the class: please report it with the class"
            )


def checked(compiled, files, active):
    """Refuses a build whose compute code takes a buffer with its unit set for another
    format: a fault of the compiler, never of the class. `active`: whether unpack's and
    the packer's setting lines are more than nothing (mixed_formats)."""
    buffers = [b for b in shared.format_buffers(compiled) if not b.raw]
    formats = named(buffers)
    held = compiled.shares
    spaces = {
        shared.namespace(name): named(b for b in own if not b.raw)
        for name, own in (held.buffers.items() if held is not None else ())
    }
    every = {b.dtype for b in buffers}
    start = {unit: set(every) for unit in UNITS}
    sources = [name for name in files if name.endswith("compute.cpp")]
    for name in sorted(sources, key=len):  # the resident's first: it has the start-up
        walk = Walk(files[name], formats, spaces, active, start, every)
        for unit in UNITS:
            if not active[unit == "pack"]:
                start[unit] = walk.started[unit]
        walk.refuse(compiled.name)


def checked_part(title, text, formats):
    """The same of lines that may run after any others, so set every format they take
    themselves; `formats`: {buffer name: its data type}."""
    known = {name: {dtype} for name, dtype in formats.items()}
    every = set(formats.values()) | {None}
    held = {unit: set(every) for unit in UNITS}
    Walk(text, known, {}, (True, True), held, every).refuse(title)
