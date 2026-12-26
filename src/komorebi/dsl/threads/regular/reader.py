"""Regular threads: a pinned thread whose waits are only its reads of tensors' tiles.
What each read's index leaves out is who shares it, and the threads of a core make their
loop's products together, as one product of blocks."""

import ast
import inspect
from dataclasses import dataclass, field
from pathlib import Path

from komorebi.dsl.compile.source import Where, file_of, refuse, source_of
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.owner import Owner, self_name
from komorebi.dsl.threads.regular import index
from komorebi.errors import ProgramError


@dataclass
class Access:
    """A read or the write of a tensor's tiles: `self.a.tiles[...]` at a line."""

    tensor: str
    index: ast.expr
    line: int
    text: str
    depends: set = field(default_factory=set)  # the thread's and the loop's names


@dataclass
class Regular:
    """A regular thread: `own` its two indices, `loop` its loop's name, `turns` that
    loop's bound, `left` @ `right` summed over it and stored at `write`."""

    owner: Owner
    where: Where
    definition: ast.FunctionDef
    names: dict
    own: list
    loop: str
    turns: int | None
    left: Access
    right: Access
    write: Access

    @property
    def name(self):
        return self.definition.name

    def shared(self, access):
        """The thread's indices a read's index leaves out: who shares its value."""
        return [name for name in self.own if name not in access.depends]


def tensors_of(cls):
    """The class's tensors: its annotations `x: km.Tensor`, its parents' first."""
    found = [
        name
        for klass in reversed(cls.__mro__)
        for name, annotation in inspect.get_annotations(klass).items()
        if annotation is front.Tensor
    ]
    return list(dict.fromkeys(found))  # one declared again: once


def read(cls, constants=None):
    """The class's thread as a Regular, or refused at the line it is not one."""
    owner = Owner(cls)
    owner.constants.update(constants or {})
    if len(owner.threads) != 1 or owner.placed:
        raise ProgramError(
            f"{cls.__name__}: a class whose thread reads tensors has one thread and no "
            f"other state (its threads: {', '.join(owner.threads)}; its state: "
            f"{', '.join(owner.placed) or 'none'}); write the others in another class"
        )
    (method,) = owner.threads.values()
    definition, lines, first = source_of(method.function)
    where = Where(cls.__name__, definition.name, lines, first, file_of(method.function))
    return Reader(owner, where, definition, method.function.__globals__).thread()


FORM = (
    "total = km.Held[km.fp32, 32, 32](), a loop `for k in range(self.K):` of "
    "`total += self.a.tiles[...] @ self.b.tiles[...]`, then "
    "self.y.tiles[i, j] = total"
)


class Reader:
    """Reads the lines of a regular thread."""

    def __init__(self, owner, where, definition, names):
        self.owner, self.where, self.definition = owner, where, definition
        self.names = names
        self.tensors = tensors_of(owner.cls)
        self.own = [each.arg for each in definition.args.args[1:]]

    def thread(self):
        """The thread's four parts, each at its line."""
        body = [line for line in self.definition.body if not docstring(line)]
        if len(self.own) != 2:
            self.refuse(
                self.definition,
                f"a regular thread makes one output tile, and this has "
                f"{len(self.own)} indices",
                "give it the tile's row and column, (self, i, j)",
            )
        if len(body) != 3 or not isinstance(body[1], ast.For):
            self.refuse(
                body[0], "a regular thread is one sum of products", f"write {FORM}"
            )
        made, loop, stored = body
        total = self.total(made)
        turn, turns = self.bound(loop)
        left, right = self.product(loop, total)
        write = self.store(stored, total)
        thread = Regular(
            self.owner,
            self.where,
            self.definition,
            self.names,
            self.own,
            turn,
            None,
            left,
            right,
            write,
        )
        names = {*self.own, turn}
        for access in (left, right, write):
            access.depends = index.depends(self.owner, access.index, names)
        self.sharing(thread, loop, turns)
        return thread

    def refuse(self, node, why, instead):
        refuse(self.where, node, why, instead)

    def total(self, line):
        """`total = km.Held[km.fp32, 32, 32]()`: the name of the sum."""
        written = f"km.{spelling('held')}[km.fp32, 32, 32]()"
        if (
            not isinstance(line, ast.Assign)
            or not isinstance(line.targets[0], ast.Name)
            or ast.unparse(line.value) != written
        ):
            self.refuse(
                line, "the sum starts as a tile of zeros", f"write total = {written}"
            )
        return line.targets[0].id

    def bound(self, loop):
        """`for k in range(n)`: its name and bound."""
        call = loop.iter
        if (
            not isinstance(loop.target, ast.Name)
            or not isinstance(call, ast.Call)
            or ast.unparse(call.func) != "range"
            or len(call.args) != 1
        ):
            self.refuse(
                loop,
                "the threads of a core run their loop together, turn by turn from 0",
                "write for k in range(self.K)",
            )
        return loop.target.id, call.args[0]

    def product(self, loop, total):
        """`total += self.a.tiles[...] @ self.b.tiles[...]`, a tile named on a line
        before it or written in it: the two reads."""
        named = {}
        *before, last = loop.body
        for line in before:
            tile = isinstance(line, ast.Assign) and self.tile(line, line.value)
            if not tile or not isinstance(line.targets[0], ast.Name):
                self.refuse(
                    line,
                    "a line that is no read of a tile",
                    f"write the loop as {FORM}",
                )
            named[line.targets[0].id] = tile
        if (
            not isinstance(last, ast.AugAssign)
            or not isinstance(last.op, ast.Add)
            or ast.unparse(last.target) != total
            or not isinstance(last.value, ast.BinOp)
            or not isinstance(last.value.op, ast.MatMult)
        ):
            self.refuse(
                last,
                "the loop's last line is no sum of a product of two tiles",
                f"write {total} += self.a.tiles[...] @ self.b.tiles[...]",
            )
        sides = []
        for side in (last.value.left, last.value.right):
            tile = named.get(getattr(side, "id", None)) or self.tile(last, side)
            if not tile:
                self.refuse(
                    last,
                    f"`{ast.unparse(side)}` is no tile of a tensor of the class",
                    f"read one, self.a.tiles[...], a declared a: km."
                    f"{spelling('tensor')}",
                )
            sides.append(tile)
        return sides

    def tile(self, line, node):
        """`self.a.tiles[index]` as an Access, else None."""
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == spelling("tiles")
            and self_name(node.value.value) in self.tensors
        ):
            return Access(
                self_name(node.value.value),
                node.slice,
                line.lineno,
                ast.unparse(node),
            )
        return None

    def store(self, line, total):
        """`self.y.tiles[i, j] = total`: a tile a thread."""
        write = isinstance(line, ast.Assign) and self.tile(line, line.targets[0])
        if not write or ast.unparse(line.value) != total:
            self.refuse(
                line,
                "the thread's last line stores its sum in a tile",
                f"write self.y.tiles[{', '.join(self.own)}] = {total}",
            )
        used = index.depends(self.owner, write.index, set(self.own))
        if len(used) < len(self.own):
            missing = next(name for name in self.own if name not in used)
            self.refuse(
                line,
                f"its index leaves out {missing}: every thread of one "
                f"{next(iter(used), 'tensor')} writes this same tile",
                f"write a tile a thread, self.{write.tensor}.tiles"
                f"[{', '.join(self.own)}], or sum over {missing} in the loop",
            )
        if ast.unparse(write.index) != f"({', '.join(self.own)})":
            self.refuse(
                line,
                "a core's threads write a block of neighbouring tiles",
                f"write self.{write.tensor}.tiles[{', '.join(self.own)}], and let the "
                "reads say which tiles make it",
            )
        return write

    def sharing(self, thread, loop, turns):
        """Refuses a product whose reads are not shared one along each index, and a
        loop that threads sharing a value do not run alike."""
        i, j = thread.own
        varying = index.depends(self.owner, turns, set(thread.own))
        if varying:
            one = min(varying)
            shared = [
                access.text
                for access in (thread.left, thread.right)
                if one in thread.shared(access)
            ]
            self.refuse(
                loop,
                f"threads of different {one} run it a different number of times"
                + (f", and they share {shared[0]}" if shared else ""),
                "give the loop one bound, and return "
                f"km.{spelling('no_row')} from the index where there is no tile",
            )
        for access, own, other, side in (
            (thread.left, i, j, "left"),
            (thread.right, j, i, "right"),
        ):
            if access.depends & {i, j} != {own}:
                has = sorted(access.depends & {i, j}) or ["neither index"]
                self.refuse(
                    loop.body[-1],
                    f"the {side} tile {access.text} depends on {' and '.join(has)}: "
                    f"a core's products are one product of blocks when the left tile "
                    f"depends on {i} and the right one on {j}",
                    f"leave {other} out of its index, or write the thread with "
                    f"km.{spelling('word_go')} and km.{spelling('word_emit')}",
                )
        thread.turns = self.owner_int(loop, turns)

    def owner_int(self, loop, bound):
        """The loop's bound (None: a constant the make gives)."""
        threads = index.Threads(self.owner, None)
        try:
            turns = eval(
                compile(ast.Expression(bound), self.where.file, "eval"),
                self.names | {"self": threads},
            )
        except index.RunTime as missing:
            if missing.args[0] in front.constants_of(self.owner.cls):
                return None
            index.at_run_time(self.where, loop, missing)
        if not isinstance(turns, int) or turns < 1:
            self.refuse(loop, f"the loop runs {turns!r} times", "give it 1 or more")
        return turns


def docstring(line):
    return isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant)


def report(thread):
    """What the thread's indices say, before any size is known."""
    i, j = thread.own
    head = (
        f"{thread.owner.cls.__name__}.{thread.name} ({Path(thread.where.file).name}:"
        f"{thread.definition.lineno}): pinned and regular, one thread a tile of "
        f"{thread.write.tensor}"
    )
    rows = []
    for access, own, other in ((thread.left, i, j), (thread.right, j, i)):
        rows.append(
            (
                access.line,
                "read",
                access.text,
                f"depends on {own}, {thread.loop}: one value for every {other}, read "
                f"once and cast along {other}",
            )
        )
    rows.append(
        (
            thread.left.line,
            "sum",
            f"{thread.left.tensor} @ {thread.right.tensor}",
            f"a core's threads run {thread.loop} together: a step is one product",
        )
    )
    rows.append((thread.write.line, "write", thread.write.text, "one thread a tile"))
    wide = max(len(text) for _, _, text, _ in rows)
    return "\n".join(
        [head]
        + [
            f"  line {n:<4} {what:<5} {text:<{wide}}  {says}"
            for n, what, text, says in rows
        ]
    )
