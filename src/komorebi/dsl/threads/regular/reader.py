"""Regular threads: a pinned thread whose waits are only its reads of tensors' tiles.
What each read's index leaves out is who shares it, and the threads of a core make their
loop's products together, each sum's as one product of blocks."""

import ast
import builtins
import copy
import inspect
from dataclasses import dataclass, field
from pathlib import Path

from komorebi.dsl.compile.source import Where, file_of, refuse, source_of
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.owner import Owner, self_name
from komorebi.dsl.threads.regular import index
from komorebi.errors import ProgramError

END_TILES = 4  # a tile function's operands: the tiles Dst holds for it


@dataclass
class Access:
    """A read or the write of a tensor's tiles: `self.a.tiles[...]` at a line."""

    tensor: str
    index: ast.expr
    line: int
    text: str
    depends: set = field(default_factory=set)  # the thread's and the loop's names
    name: str = ""  # a read after the loop: its name in the end


@dataclass
class Product:
    """`total += left @ right` at a line of the loop: numbers of the thread's reads."""

    total: str
    left: int
    right: int
    line: int


@dataclass
class Regular:
    """A regular thread: its `own` two indices, its `loop`, the names of its `sums`
    and the `products` added to them, of the reads `lefts` and `rights`, each once.
    Each of `ends` is stored at that of `writes`: an expression of the sums, of the
    reads `after` the loop and of the class's tile `functions`, or a sum's name."""

    owner: Owner
    where: Where
    definition: ast.FunctionDef
    names: dict
    own: list
    loop: str
    turns: int | None
    sums: list
    products: list
    lefts: list
    rights: list
    after: list
    ends: list
    functions: dict
    writes: list

    @property
    def name(self):
        return self.definition.name

    def shared(self, access):
        """The thread's indices a read's index leaves out: who shares its value."""
        return [name for name in self.own if name not in access.depends]

    def reads_after(self, way):
        """The reads after the loop that go one `way`: "left" (every j shares them, or
        every thread), "right" (every i does), "own" (a thread's alone)."""
        i, j = self.own
        ways = {(): "own", (i,): "right"}
        return [a for a in self.after if ways.get((*self.shared(a),), "left") == way]

    def taken(self, access):
        """How the end takes a tile: {"row"}, {"col"} by .row() or .col() alone, None
        in it where it is taken whole."""
        nodes = [n for end in self.ends for n in ast.walk(end)]
        calls = {
            id(n.func.value): n.func.attr
            for n in nodes
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        }
        names = [n for n in nodes if isinstance(n, ast.Name)]
        return {calls.get(id(n)) for n in names if n.id == access.name}

    def steps(self):
        """(tiles, functions) of the ends: those they take for a tile of each, and those
        they call; none for the one sum as it is."""
        if len(self.ends) == 1 and isinstance(self.ends[0], ast.Name):
            return 0, 0
        calls = [
            n for end in self.ends for n in ast.walk(end) if isinstance(n, ast.Call)
        ]
        whole = [n for n in calls if getattr(n.func, "attr", "") not in ("row", "col")]
        tiles = {*self.sums, *(access.name for access in self.after)}
        return sum(len(tiles & names_in(end)) for end in self.ends), len(whole)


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
    "self.y.tiles[i, j] = total, or a tile function of the sums"
)


class Reader:
    """Reads the lines of a regular thread."""

    def __init__(self, owner, where, definition, names):
        self.owner, self.where, self.definition = owner, where, definition
        self.names = names
        self.tensors = tensors_of(owner.cls)
        self.own = [each.arg for each in definition.args.args[1:]]

    def thread(self):
        """The thread's parts, each at its line: its sums, the loop, the end."""
        body = [line for line in self.definition.body if not docstring(line)]
        if len(self.own) != 2:
            self.refuse(
                self.definition,
                f"a regular thread makes one output tile, and this has "
                f"{len(self.own)} indices",
                "give it the tile's row and column, (self, i, j)",
            )
        at = next((n for n, line in enumerate(body) if isinstance(line, ast.For)), 0)
        if at == 0 or at == len(body) - 1:
            self.refuse(
                body[0],
                "a regular thread is sums of products over one loop, then what it "
                "stores",
                f"write {FORM}",
            )
        sums = {self.total(line): line for line in body[:at]}
        loop = body[at]
        turn, turns = self.bound(loop)
        products, lefts, rights = self.products(loop, sums)
        after = Ending(self, sums, turn)
        ends = after.read(body[at + 1 :])
        thread = Regular(
            self.owner,
            self.where,
            self.definition,
            self.names,
            self.own,
            turn,
            None,
            list(sums),
            products,
            lefts,
            rights,
            after.reads,
            ends,
            after.functions,
            after.writes,
        )
        names = {*self.own, turn}
        for access in (*lefts, *rights, *after.writes):
            access.depends = index.depends(self.owner, access.index, names)
        self.sharing(thread, loop, turns)
        return thread

    def refuse(self, node, why, instead):
        refuse(self.where, node, why, instead)

    def total(self, line):
        """`total = km.Held[km.fp32, 32, 32]()`: the name of a sum."""
        written = f"km.{spelling('held')}[km.fp32, 32, 32]()"
        if (
            not isinstance(line, ast.Assign)
            or not isinstance(line.targets[0], ast.Name)
            or ast.unparse(line.value) != written
        ):
            self.refuse(
                line, "a sum starts as a tile of zeros", f"write total = {written}"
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

    def products(self, loop, sums):
        """The loop's lines, `total += self.a.tiles[...] @ self.b.tiles[...]`, a tile
        named on a line before it or written in it: the products, and the left and
        the right reads, those of one tensor and index once."""
        named, products, lefts, rights = {}, [], [], []
        for line in loop.body:
            if isinstance(line, ast.Assign):
                tile = self.tile(line, line.value)
                if not tile or not isinstance(line.targets[0], ast.Name):
                    self.refuse(
                        line,
                        "a line that is no read of a tile",
                        f"write the loop as {FORM}",
                    )
                named[line.targets[0].id] = tile
                continue
            total = getattr(getattr(line, "target", None), "id", None)
            if (
                not isinstance(line, ast.AugAssign)
                or not isinstance(line.op, ast.Add)
                or total not in sums
                or not isinstance(line.value, ast.BinOp)
                or not isinstance(line.value.op, ast.MatMult)
            ):
                self.refuse(
                    line,
                    "a line of the loop that is no sum of a product of two tiles",
                    f"write {next(iter(sums))} += self.a.tiles[...] @ "
                    "self.b.tiles[...]",
                )
            sides = []
            for side in (line.value.left, line.value.right):
                tile = named.get(getattr(side, "id", None)) or self.tile(line, side)
                if not tile:
                    self.refuse(
                        line,
                        f"`{ast.unparse(side)}` is no tile of a tensor of the class",
                        f"read one, self.a.tiles[...], a declared a: km."
                        f"{spelling('tensor')}",
                    )
                sides.append(tile)
            left, right = map(once, (lefts, rights), sides)
            products.append(Product(total, left, right, line.lineno))
        for total, line in sums.items():
            if total not in {product.total for product in products}:
                self.refuse(
                    line,
                    f"nothing is added to {total} in the loop",
                    f"write {total} += self.a.tiles[...] @ self.b.tiles[...] there, or "
                    "drop it",
                )
        return products, lefts, rights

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

    def stored(self, line):
        """`self.y.tiles[i, j] = ...`: a tile a thread."""
        write = isinstance(line, ast.Assign) and self.tile(line, line.targets[0])
        if not write:
            self.refuse(
                line,
                "the thread's last line stores a tile, of its sums and of tiles read "
                "after the loop",
                f"write self.y.tiles[{', '.join(self.own)}] = ...",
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
                for access in (*thread.lefts, *thread.rights)
                if one in thread.shared(access)
            ]
            self.refuse(
                loop,
                f"threads of different {one} run it a different number of times"
                + (f", and they share {shared[0]}" if shared else ""),
                "give the loop one bound, and return "
                f"km.{spelling('no_row')} from the index where there is no tile",
            )
        for product in thread.products:
            for access, own, other, side in (
                (thread.lefts[product.left], i, j, "left"),
                (thread.rights[product.right], j, i, "right"),
            ):
                if access.depends & {i, j} != {own}:
                    has = sorted(access.depends & {i, j}) or ["neither index"]
                    line = next(n for n in loop.body if n.lineno == product.line)
                    self.refuse(
                        line,
                        f"the {side} tile {access.text} depends on "
                        f"{' and '.join(has)}: a core's products are one product of "
                        f"blocks when the left tile depends on {i} and the right one "
                        f"on {j}",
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


class Ending(ast.NodeTransformer):
    """The lines after the loop: tiles read there, names of them and of expressions,
    and the stores; each made one expression of the sums and the reads, by name."""

    def __init__(self, reader, sums, loop):
        self.reader, self.sums, self.loop = reader, sums, loop
        self.reads, self.functions, self.known = [], {}, {}
        self.line, self.writes = None, []

    def read(self, lines):
        """What each store stores; the last line is one."""
        ends = []
        for line in lines:
            self.line = line
            if line is lines[-1] or self.is_store(line):
                ends.append(self.store(line))
                continue
            if not isinstance(line, ast.Assign) or not isinstance(
                line.targets[0], ast.Name
            ):
                self.reader.refuse(
                    line,
                    "a line after the loop that names no tile",
                    "write r = self.r.tiles[i, j], or name an expression of tiles, or "
                    "store one, on the last line at the latest",
                )
            self.known[line.targets[0].id] = self.visit(copy.deepcopy(line.value))
        used = set().union(*map(names_in, ends))
        for total, line in self.sums.items():
            if total not in used:
                self.reader.refuse(
                    line,
                    f"{total} is summed and not stored",
                    "use it in what is stored after the loop, or drop it",
                )
        self.reads = [access for access in self.reads if access.name in used]
        return ends

    def is_store(self, line):
        """`self.y.tiles[...] = ...`"""
        return isinstance(line, ast.Assign) and self.reader.tile(line, line.targets[0])

    def store(self, line):
        """A line that stores a tile: what it stores."""
        write = self.reader.stored(line)
        if write.tensor in {each.tensor for each in self.writes}:
            self.reader.refuse(
                line,
                f"{write.tensor} is stored above already",
                "store each result once, a tensor for each",
            )
        self.writes.append(write)
        end = self.visit(copy.deepcopy(line.value))
        taken = {*self.sums, *(access.name for access in self.reads)}
        tiles = len(taken & names_in(end))
        if not names_in(end) & {*self.sums}:
            self.reader.refuse(
                line,
                "what it stores has no sum of the loop in it",
                "store it by another class or a formula",
            )
        if tiles > END_TILES:
            self.reader.refuse(
                line,
                f"what it stores is made of {tiles} tiles, and the vector unit's "
                f"registers hold {END_TILES}",
                f"use at most {END_TILES} sums and tiles read after the loop, and do "
                "the rest in another class or a formula",
            )
        return end

    def visit_Subscript(self, node):
        access = self.reader.tile(self.line, node)
        if access is None:
            self.reader.refuse(
                self.line,
                f"`{ast.unparse(node)}` is no tile of a tensor of the class",
                f"read one, self.r.tiles[...], r declared r: km.{spelling('tensor')}",
            )
        names = {*self.reader.own, self.loop}
        access.depends = index.depends(self.reader.owner, access.index, names)
        if self.loop in access.depends:
            self.reader.refuse(
                self.line,
                f"{access.text} is read after the loop over {self.loop}, and its index "
                f"names {self.loop}",
                "read it in the loop, as a side of a product, or give another index",
            )
        access = self.reads[once(self.reads, access)]
        taken = {*self.sums, *(each.name for each in self.reads)}
        number = 1
        while not access.name:
            name = access.tensor + ("" if number == 1 else f"_{number}")
            access.name = "" if name in taken else name
            number += 1
        return ast.copy_location(ast.Name(access.name, ast.Load()), node)

    def visit_Name(self, node):
        if node.id in self.known:
            return copy.deepcopy(self.known[node.id])
        index_ = node.id in {*self.reader.own, self.loop}
        given = node.id in self.reader.names or hasattr(builtins, node.id)
        if node.id not in self.sums and (index_ or not given):
            self.reader.refuse(
                self.line,
                (
                    f"{node.id} is an index, and what is stored is made of tiles"
                    if index_
                    else f"{node.id} is no sum, no tile read after the loop and no "
                    "name of the module"
                ),
                "use the sums, tiles read after the loop, numbers and tile functions",
            )
        return node

    def visit_Attribute(self, node):
        """`self.f` a tile function of the class, `self.N` a constant; km.silu."""
        name, owner = self_name(node), self.reader.owner
        if name is None:
            return self.generic_visit(node)
        found = inspect.getattr_static(owner.cls, name, None)
        if isinstance(found, front.TileFunction):
            self.functions[name] = found
            return ast.copy_location(ast.Name(name, ast.Load()), node)
        value = owner.constants.get(name, found)
        if name in front.constants_of(owner.cls) and not isinstance(value, int | float):
            value = 1  # the make gives it: the class is read again then
        if not isinstance(value, int | float):
            self.reader.refuse(
                self.line,
                f"self.{name} is no tile function and no number of the class",
                f"read a tensor's tile, self.{name}.tiles[...], or declare a constant",
            )
        return ast.copy_location(ast.Constant(value), node)


def once(reads, access):
    """The number of `access` in `reads`, where one of the same tile is the same."""
    for number, each in enumerate(reads):
        if (each.tensor, ast.dump(each.index)) == (
            access.tensor,
            ast.dump(access.index),
        ):
            return number
    reads.append(access)
    return len(reads) - 1


def names_in(expression):
    return {n.id for n in ast.walk(expression) if isinstance(n, ast.Name)}


def docstring(line):
    return isinstance(line, ast.Expr) and isinstance(line.value, ast.Constant)


def report(thread):
    """What the thread's indices say, before any size is known."""
    i, j = thread.own
    head = (
        f"{thread.owner.cls.__name__}.{thread.name} ({Path(thread.where.file).name}:"
        f"{thread.definition.lineno}): pinned and regular, one thread a tile of "
        f"{' and '.join(write.tensor for write in thread.writes)}"
    )
    rows = []
    for reads, own, other in ((thread.lefts, i, j), (thread.rights, j, i)):
        told = (
            f"depends on {own}, {thread.loop}: one value for every {other}, read once "
            f"and cast along {other}"
        )
        rows += [(access.line, "read", access.text, told) for access in reads]
    for product in thread.products:
        sides = thread.lefts[product.left], thread.rights[product.right]
        told = f"a core's threads run {thread.loop} together: a step is one product"
        if len(thread.sums) > 1:
            told += f" into {product.total}"
        rows.append((product.line, "sum", " @ ".join(a.tensor for a in sides), told))
    ways = {
        (): "a thread's own: read by its core",
        (i, j): f"one value for every thread: read once a line and cast along {j}",
        **{
            (other,): f"one value for every {other}, read once and cast along {other}"
            for other in (i, j)
        },
    }
    rows += [
        (access.line, "read", access.text, ways[(*thread.shared(access),)])
        for access in thread.after
    ]
    for write, end in zip(thread.writes, thread.ends, strict=True):
        if len(thread.ends) > 1 or not isinstance(end, ast.Name):
            told = "on each tile, once its sums are whole"
            rows.append((write.line, "end", ast.unparse(end), told))
        rows.append((write.line, "write", write.text, "one thread a tile"))
    wide = max(len(text) for _, _, text, _ in rows)
    return "\n".join(
        [head]
        + [
            f"  line {n:<4} {what:<5} {text:<{wide}}  {says}"
            for n, what, text, says in rows
        ]
    )
