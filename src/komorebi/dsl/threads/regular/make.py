"""A class with a regular thread made a program: its plan on the session's cores,
written as a class of one handler (casts in turns, products of blocks, the end) and
compiled."""

import ast
import copy
import inspect
import math
import re
from pathlib import Path

import numpy as np

from komorebi.dsl import padding
from komorebi.dsl.compile.records import Refused, Unfit
from komorebi.dsl.files import builds, camel, put, text_key
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.program import constants_given
from komorebi.dsl.threads.owner import constants_known, no_host
from komorebi.dsl.threads.regular import index, reader
from komorebi.dsl.threads.regular.plan import MHZ, ROWS, WINDOW, Operand, Plan, Work
from komorebi.dsl.tile.ir import HANDLER_WAYS
from komorebi.errors import L1RoomError, ProgramError

SPARE = 64 * 1024  # of a core's L1, left for the plan's words and the output's rows
ROWS_LEFT = 1024  # of an added class's area, left for its cores' rows of arguments


def prepare(cls):
    """Checks a class whose thread reads tensors and gives it its make, `run()` and
    `report()`; False for any other class."""
    if not reader.tensors_of(cls) or not reader.Owner(cls).threads:
        return False
    reader.read(cls)
    cls.__init__ = make
    cls.run = run
    cls.on_host = classmethod(no_host)
    cls.group = property(lambda self: self.lowered.rectangle["group"])
    cls.report = classmethod(lambda cls: reader.report(reader.read(cls)))
    return True


def make(
    self,
    session,
    cores=None,
    step=None,
    fidelity="HiFi4",
    chain=False,
    log=None,
    form="kernel",
    compute=None,
    ranks=None,
    **given,
):
    """Makes the class for its tensors and constants (`given`) on `session`: `cores`
    ((columns, rows), or the most) and `step`, a cast's turns of the loop, else the
    plan's choice; `chain`: it may stand in one. To join a run of others: `form` and
    `compute` as a class's, `ranks`, the card's first cores it may be laid on."""
    cls = type(self)
    tensors = {name: given.pop(name, None) for name in reader.tensors_of(cls)}
    missing = [name for name, tensor in tensors.items() if tensor is None]
    if missing:
        raise ProgramError(f"{cls.__name__}: give its tensors, {', '.join(missing)}=")
    constants, left_over = constants_given(cls, {}, given)
    if left_over:
        raise ProgramError(
            f"{cls.__name__} has no tensor or constant {', '.join(left_over)}"
        )
    constants_known(cls, constants)
    self.thread = thread = reader.read(cls, constants)
    room = session.l1()[1] - SPARE
    if form == "runtime" and session.run is not None:  # it joins that run
        room = session.run.added_l1() - ROWS_LEFT
    grid = session.grid
    self.plan = plan = Plan(
        work(thread, tensors),
        grid,
        session.nocs(),
        fidelity,
        room,
        cores,
        step,
        ranks or ranks_of(session),
    )
    self.source = source(thread, plan, tensors, fidelity, compute)
    folder = builds(Path(thread.where.file)) / f"{thread.name}-{text_key(self.source)}"
    ((file, text),) = self.source.items()
    put(folder / file, text)
    # its end reads the names the thread's own lines read, and its tile functions
    space = {n: v for n, v in thread.names.items() if not n.startswith("__")}
    space |= {f"{class_name(thread)}{n}": f for n, f in thread.functions.items()}
    exec(compile(text, str(folder / file), "exec"), space)
    lowered = space[class_name(thread)]
    try:
        self.lowered = lowered(
            session=session,
            rect=(0, 0, *plan.shape.cores),
            log=log or (lambda line: None),
            chain=chain,
            form=form,
            **{name: tensors[name] for name in parameters(thread)},
        )
    except Unfit:
        raise
    except Refused as refused:  # its line is of the class made here
        said, made, why = (refused.why or "").partition(" cannot be compiled: ")
        if not made:
            raise
        if f" of {file})" not in said:  # a function of the thread's: by its name
            why = said + made + why
        end = re.match(r"end_(\d+) ", said)
        stored = line_at(thread, thread.writes[int(end[1]) if end else 0])
        way = refused.instead
        if way in HANDLER_WAYS:
            way = "store less here, and do the rest in a class with a km.handler"
        reader.refuse(thread.where, stored, why, way)
    padded(thread, getattr(lowered, thread.name), tensors)
    self.tables = {}  # last: a make refused before leaves no L1 taken
    try:
        for name in plan.sides:
            self.tables[name] = session.tensor(
                plan.tables(name), "uint32", shard_grid=plan.shape.cores
            )
    except L1RoomError:
        for table in self.tables.values():
            table.free()
        raise
    self.session, self.folder = session, folder
    self.handler = getattr(lowered, thread.name)
    self.arguments = tuple(tensors[name] for name in parameters(thread)) + tuple(
        table.address for table in self.tables.values()
    )
    self.report = lambda: made_report(self)
    self.free = lambda: [table.free() for table in self.tables.values()]


def padded(thread, method, tensors):
    """Refuses an end that reads along a padded axis, whatever the padding holds. The
    loop's products are kept from it by edges(), but for block float weights: a submit
    looks at the marks of those."""
    if method.padding is None:
        return
    blocks = any(tensors[a.tensor].dtype.startswith("bfp") for a in thread.rights)
    products, method.padding.products = method.padding.products, []
    anything = {}
    for name, tensor in tensors.items():
        anything[name] = held = copy.copy(tensor)
        held.padding, held.padding_by = "dirty", "whatever made it"
    padding.checked(method.name, method.padding, anything)
    if blocks:
        method.padding.products = products


def ranks_of(session):
    """How many of a card's cores, from its first on, run classes: not those that serve
    the links to other cards."""
    if hasattr(session, "graph"):  # over islands: the same rectangle on any of them
        graph = session.graph
        return min(graph.count(island) for island in range(len(graph.islands)))
    if session.island is not None:  # one island's own session
        graph, island = session.island
        return graph.count(island)
    return session.ranks


def work(thread, tensors):
    """The thread's reads as the plan's operands: their tiles for every own index and
    turn of the loop."""
    output = same_shape(thread, tensors)
    i, j = thread.own
    counts = {i: math.prod(output.shape[:-1]) // 32, j: output.shape[-1] // 32}

    def operands(reads, *names):
        return [operand(thread, a, names, counts, tensors, output) for a in reads]

    loop = thread.loop
    made = Work(
        operands(thread.lefts, i, loop),
        operands(thread.rights, j, loop),
        [
            each
            for access in thread.reads_after("left")
            for each in operands(
                [access], *(name for name in (i,) if name in access.depends)
            )
        ],
        operands(thread.reads_after("right"), j),
        operands(thread.reads_after("own"), i, j),
        len(thread.sums),
        len(thread.products),
        *thread.steps(),
        len(thread.ends),
    )
    edges(thread, made, output)
    for ways, other in (
        (made.left + made.left_end, j),
        (made.right + made.right_end, i),
    ):
        formats = {each.tensor.dtype: each.name for each in ways}
        if len(formats) > 1:
            told = " and ".join(f"{name} is {kind}" for kind, name in formats.items())
            raise ProgramError(
                f"{thread.where.cls}.{thread.name}: {told}: they are cast along "
                f"{other} in one block, which has one format; make them of one format"
            )
    return made


def same_shape(thread, tensors):
    """The first result: the others are of its shape, a tile of each a thread."""
    first, *others = thread.writes
    shapes = {
        each.tensor: tuple(tensors[each.tensor].logical or tensors[each.tensor].shape)
        for each in thread.writes
    }
    for other in others:
        if shapes[other.tensor] != shapes[first.tensor]:
            reader.refuse(
                thread.where,
                line_at(thread, other),
                f"{other.tensor} is {shapes[other.tensor]} and {first.tensor} "
                f"{shapes[first.tensor]}: a thread makes the same tile of each",
                "give the results one shape, or write a class for each",
            )
    return tensors[first.tensor]


def line_at(thread, access):
    """The statement of a read or a store."""
    return next(
        n
        for n in ast.walk(thread.definition)
        if isinstance(n, ast.stmt)
        and n.lineno == access.line
        and not isinstance(n, ast.For)
    )


def operand(thread, access, names, counts, tensors, output):
    """A read's tiles for every value of `names`: an own index and the loop's turn, for
    one after the loop its own indices (one of them, both, or neither)."""
    tensor = tensors[access.tensor]
    if tensor.layout != "tile":
        raise ProgramError(
            f"{thread.where.cls}: {access.tensor} is a tensor of rows; "
            f'{access.text} reads tiles: make it with layout "tile"'
        )
    node = next(
        line
        for line in thread.definition.body
        if line.lineno <= access.line <= line.end_lineno
    )
    node = next((n for n in getattr(node, "body", []) if n.lineno == access.line), node)
    given = {name: counts.get(name, thread.turns) for name in names}
    rows, columns = index.values(
        thread.owner,
        thread.where,
        node,
        access.index,
        thread.names,
        given,
    )
    # an axis of one for the own index or the turn that it does not name
    sides = (*given.values(), 1, 1)[:2]
    rows, columns = (each.reshape(*sides, -1) for each in (rows, columns))
    past = False  # rows past the output's own
    if thread.own[0] in names and rows.shape[-1] > 1:
        side, valid = output.shape[-2], (output.logical or output.shape)[-2]
        if side < math.prod(output.shape[:-1]) and side != valid:
            reader.refuse(
                thread.where,
                node,
                f"it is asked for rows, and {thread.writes[0].tensor}'s matrices of "
                f"{valid} rows each end inside a tile",
                "index the tile, (i, k), or give matrices of whole tiles",
            )
        past = np.arange(sides[0] * ROWS).reshape(sides[0], 1, -1) >= valid
        rows = np.where(past, -1, rows)

    def refuse(at, row, column, height, pitch):
        kind = "row" if rows.shape[-1] > 1 else "tile row"
        height = height if rows.shape[-1] > 1 else height // 32
        thread_ = ", ".join(f"{n} = {v}" for n, v in zip(names, at)) or "every thread"
        reader.refuse(
            thread.where,
            node,
            f"at {thread_} it is {kind} {row}, tile column {column} of "
            f"{access.tensor}, which has {height} and {pitch}",
            f"return km.{spelling('no_row')} where there is none, or make the loop's "
            "bound the tensor's",
        )

    return Operand(access.tensor, tensor, rows, columns, refuse, past)


def edges(thread, made, output):
    """What the tensors' last tiles hold past their edges is kept out of the output:
    rows of the loop's tiles are cleared, and a read whose padding would be a value of
    the output is refused."""
    i, j = (np.full(n, ROWS) for n in made.threads)  # the output's own, of each tile
    side, across = output.shape[-2:]
    high, wide = (output.logical or output.shape)[-2:]
    i[side // ROWS - 1 :: side // ROWS] = high - side + ROWS
    j[-1] = wide - across + ROWS

    def refused(access, why, instead):
        reader.refuse(thread.where, line_at(thread, access), why, instead)

    result, known = thread.writes[0].tensor, {}
    for product in thread.products:
        left, right = made.left[product.left], made.right[product.right]
        access = thread.lefts[product.left]
        width = (access.tensor, (left.tensor.logical or left.tensor.shape)[-1])
        met = np.where(left.row_tile >= 0, left.wide, ROWS).min(0)
        if ((left.wide != met) & (left.row_tile >= 0)).any():
            refused(
                access,
                f"at one turn of {thread.loop} some of its tiles end inside, the last "
                f"of {width[0]}'s {width[1]} columns, and others do not",
                f"let {thread.loop} alone say the column, or give whole tiles",
            )
        if (
            met.min() == ROWS
            and width[1] % ROWS
            and left.column.max() == left.pitch - 2
        ):
            refused(
                access,
                f"the loop's {thread.turns} turns leave out the last {width[1] % ROWS} "
                f"of {width[0]}'s {width[1]} columns",
                "count the tiles begun, -(-columns // 32)",
            )
        if (known.setdefault(product.right, met) != met).any():
            refused(
                thread.rights[product.right],
                "it meets tiles that end at different columns",
                "give the left tensors one width",
            )
        clear = np.minimum(np.minimum(right.high, met), right.clear)
        if not right.tensor.dtype.startswith("bfp"):  # see padded()
            right.clear = np.where(right.row_tile >= 0, clear, ROWS)
    short = "give the output as many {} as that"
    for access, each in zip(thread.lefts, made.left, strict=True):
        if (each.high < i[:, None]).any():
            rows = each.tensor.logical[-2]
            refused(
                access,
                f"{access.tensor} has {rows} rows, and {result} {high}",
                short.format("rows"),
            )
    for access, each in zip(thread.rights, made.right, strict=True):
        if (each.wide < j[:, None]).any():
            columns = each.tensor.logical[-1]
            refused(
                access,
                f"{access.tensor} has {columns} columns, and {result} " f"{wide}",
                short.format("columns"),
            )
    ends = (("left", made.left_end), ("right", made.right_end), ("own", made.own))
    reads = [*zip(thread.lefts, made.left, strict=True)]
    reads += zip(thread.rights, made.right, strict=True)
    reads += [
        pair
        for way, some in ends
        for pair in zip(thread.reads_after(way), some, strict=True)
    ]
    for access, each in reads:
        *batch, side_, _ = each.tensor.shape
        reached = each.row_tile.max() // (side_ // ROWS) + 1
        if reached < math.prod(batch):
            refused(
                access,
                f"it reads {reached} of the {math.prod(batch)} matrices of "
                f"{access.tensor}: tiles[row, column] counts the rows of all of them",
                "give it without its leading dims, or let the row reach them all",
            )
    for way, operands in ends:
        for access, each in zip(thread.reads_after(way), operands, strict=True):
            rows = i[:, None] if way != "right" else i.max()
            columns = {"left": j.max(), "right": j[:, None], "own": j[None, :]}[way]
            if way == "left" and len(each.whole) == 1:
                rows = i.max()
            taken = thread.taken(access)
            for given, needed, name, call in (
                (each.high, rows, "rows", "row"),
                (each.wide, columns, "columns", "col"),
            ):
                if taken != {call} and (given < needed).any():
                    size = each.tensor.logical[-2 if call == "row" else -1]
                    refused(
                        access,
                        f"{access.tensor} has {size} {name}, and {result} "
                        f"has values past them",
                        f"take its first one for all, {access.text}.{call}(), or give "
                        f"it as many {name}",
                    )


def parameters(thread):
    """The tensors the handler takes, each once."""
    reads = (*thread.lefts, *thread.rights, *thread.after, *thread.writes)
    return list(dict.fromkeys(each.tensor for each in reads))


def class_name(thread):
    return f"{thread.where.cls}{camel(thread.name)}"


FORMATS = {made.dtype: name for name, made in front.FORMATS.items()}


PROGRAM = '''"""{cls}.{thread} on {columns} x {rows} cores, made by
komorebi.dsl.threads from {file}."""

import komorebi as km


class {name}(km.Program{compute}):
    """{block[0]} x {block[1]} threads ({own[0]}, {own[1]}) a core{at_once}; a step is
    {step} of the loop's {turns} turns of {loop}."""

{fields}

    @km.tile_function(fidelity="{fidelity}")
    def product(left, right):
        return left @ right
{end}
    @km.handler
    def {thread}(self, {takes}, left_plan: int, right_plan: int):
{lines}
'''


def source(thread, plan, tensors, fidelity, compute=None):
    """{file: the program as a class of one handler}: what a person would write."""
    shape = plan.shape
    high, wide = shape.block
    several = {  # a way whose blocks have parts, or are of two kinds
        name: len(side.loop) > 1 or bool(side.end) for name, side in plan.sides.items()
    }
    fields = [
        f"    {total}: km.L1[km.fp32, {high}, {wide}, 32, 32]" for total in thread.sums
    ]
    lines, takings, ending, given = [], [], [], {}
    for mover, (name, side) in zip("AB", plan.sides.items()):
        kind = FORMATS[side.loop[0].tensor.dtype]
        own = {f"{name}_made": side.made}
        if side.staged:
            own[f"{name}_rows"] = side.staged
        fields += [
            f"    {field}: km.L1[km.{kind}, {tiles}, 32, 32] = km.own(push=None)"
            for field, tiles in own.items()
        ]
        lines.append(
            f'{name}_line = km.Broadcast(self, along="{side.along}", '
            f'window={WINDOW}, mover="{mover}", turns={name}_plan)'
        )
        buffers = ", ".join(f"self.{field}" for field in own)
        block = (high, shape.step) if name == "left" else (shape.step, wide)
        takings.append(
            f"{name}_block = {name}_line.turn({listed(side.loop)}, {buffers}"
            + (f", shape={block})" if several[name] else ")")
        )
        if side.end:
            parts = tuple(
                (
                    (1, 1)
                    if len(e.whole) == 1
                    else (high, 1) if name == "left" else (1, wide)
                )
                for e in side.end
            )
            ending.append(
                f"{name}_end = {name}_line.turn({listed(side.end)}, {buffers}, "
                f"shape={parts})"
            )
            for n, access in enumerate(thread.reads_after(name)):
                given[access.name] = f"{name}_end[{n}]"
        if side.own:
            names = [f"own_{n}" for n in range(len(side.own))]
            fields += [
                f"    {field}: km.L1[km.{FORMATS[each.tensor.dtype]}, {plan.own_rows}, "
                f'{wide}, 32, 32] = km.own(push="mover_a")'
                for field, each in zip(names, side.own, strict=True)
            ]
            ending.append(
                f"{name}_line.own_tiles({listed(side.own)}, "
                + ", ".join(f"self.{field}" for field in names)
                + ")"
            )
            for field, access in zip(names, thread.reads_after("own"), strict=True):
                given[access.name] = f"self.{field}"
    for product in thread.products:
        sides = ", ".join(
            f"{name}_block" + (f"[{n}]" if several[name] else "")
            for name, n in (("left", product.left), ("right", product.right))
        )
        takings.append(f"self.{product.total} += self.product({sides})")
    at = ("x", "y") if shape.along == "i" else ("y", "x")
    write, functions = [], []
    several_ends = len(thread.ends) > 1
    for n, (result, end) in enumerate(zip(thread.writes, thread.ends, strict=True)):
        stored, function = end_of(
            thread, end, given, f"end_{n}" if several_ends else "end"
        )
        functions.append(function)
        write += [
            f"{result.tensor}.tiles[",
            f"    top : min(top + {high}, {plan.threads[0]}),",
            f"    first : min(first + {wide}, {plan.threads[1]}),",
            f"].write({stored})" + ("," if several_ends else ""),
        ]
    if several_ends:  # one line: what several of them take is freed after the last
        write = ["(", *indented(write), ")"]
    steps = [f"for step in range({plan.blocks}):", *indented(takings)]
    if ending or plan.rounds > 1:
        down, _ = shape.rounds
        tops = (f"lap % {down}", f"lap // {down}") if plan.rounds > 1 else ("0", "0")
        begins = [
            f"{name} = min(({top} * {cores} + self.{place}) * {side}, {threads})"
            for name, top, cores, place, side, threads in zip(
                ("top", "first"), tops, shape.counts, at, shape.block, plan.threads
            )
        ]
        body = [*begins, *steps, *ending, *write]
        lines += [f"for lap in range({plan.rounds}):", *indented(body)]
    else:
        lines += [f"top = self.{at[0]} * {high}", f"first = self.{at[1]} * {wide}"]
        lines += [*steps, *write]
    text = PROGRAM.format(
        cls=thread.where.cls,
        thread=thread.name,
        name=class_name(thread),
        compute=f", compute={dict(compute)}" if compute else "",
        file=Path(thread.where.file).name,
        columns=shape.cores[0],
        rows=shape.cores[1],
        own=thread.own,
        loop=thread.loop,
        block=shape.block,
        at_once=f", {plan.rounds} rounds" if plan.rounds > 1 else "",
        step=shape.step,
        turns=plan.turns,
        fidelity=fidelity,
        takes=", ".join(f"{each}: km.Tensor" for each in parameters(thread)),
        fields="\n".join(fields),
        end="".join(functions),
        lines="\n".join(indented(lines, 2)),
    )
    return {f"{thread.name}.py": text}


def listed(operands):
    """A turn's tensors: `x`, or `(a, b)`."""
    names = [each.name for each in operands]
    return names[0] if len(names) == 1 else f"({', '.join(names)})"


def indented(lines, by=1):
    return ["    " * by + line for line in lines]


def end_of(thread, end, given, named):
    """(what a write stores, the lines of the tile function it calls): a sum, a tile
    function of the module as the thread calls it, or one `named` of the thread's
    expression `end`; `given` {a read after the loop: its tiles in the handler}."""
    given = {total: f"self.{total}" for total in thread.sums} | given
    if isinstance(end, ast.Name):
        return given[end.id], ""
    end = copy.deepcopy(end)
    for node in ast.walk(end):  # the class's own tile functions, by their names there
        if isinstance(node, ast.Name) and node.id in thread.functions:
            node.id = f"{class_name(thread)}{node.id}"
    names = [node.id for node in ast.walk(end) if isinstance(node, ast.Name)]
    used = [name for name in given if name in names]
    if isinstance(end, ast.Call) and isinstance(end.func, ast.Name):
        args = [arg.id if isinstance(arg, ast.Name) else None for arg in end.args]
        called = thread.names.get(end.func.id) or thread.functions.get(
            end.func.id.removeprefix(class_name(thread))
        )
        if (
            isinstance(called, front.TileFunction)
            and sorted(map(str, args)) == sorted(used)
            and len(inspect.signature(called.function).parameters) == len(args)
        ):  # called as it is: with its own tolerance
            return f"{end.func.id}({', '.join(given[name] for name in args)})", ""
    text = (
        f"\n    @km.tile_function\n    def {named}({', '.join(used)}):\n"
        f"        return {ast.unparse(end)}\n"
    )
    return f"self.{named}({', '.join(given[name] for name in used)})", text


def run(self):
    """Runs every thread of the class once; returns the command's event
    (`.microseconds`)."""
    loaded, _ = self.session.load_kept(self.lowered)
    event = loaded.wait(loaded.submit(self.handler, self.group, args=self.arguments))
    if event.kind != "done":
        loaded.stop()
        raise ProgramError(f"{type(self).__name__}.{self.thread.name}: {event}")
    self.session.keep(loaded)
    return event


def made_report(self):
    """The thread's report with its plan: the cores, a step, the rounds, the most a core
    reads, makes and receives, and what the time is expected to go to."""
    thread, plan = self.thread, self.plan
    shape, own = plan.shape, thread.own
    lines = [
        reader.report(thread),
        f"  {plan.threads[0]} x {plan.threads[1]} threads on {shape.cores[0]} x "
        f"{shape.cores[1]} cores, {shape.block[0]} of {own[0]} by {shape.block[1]} of "
        f"{own[1]} a core; {own[0 if shape.along == 'i' else 1]} along the rows of "
        "cores",
        f"  a step is {shape.step} of {plan.turns} turns of {thread.loop}, "
        f"{plan.blocks} steps: {shape.block[0]} x {shape.step} tiles by {shape.step} x "
        f"{shape.block[1]}",
    ]
    if plan.rounds > 1:
        down, across = shape.rounds
        lines.append(
            f"  {plan.rounds} rounds, {down} of {own[0]} by {across} of {own[1]}: the "
            f"sums of one take {len(thread.sums) * math.prod(shape.block) * 4096:,} B "
            "of a core's L1"
        )
    for side in plan.sides.values():
        tile = side.loop[0].tile_bytes
        turns = side.turns.values()
        reads = [sum(len(t.pages) + len(t.staged) for t in ts) for ts in turns]
        makes = [sum(len(t.tiles) for t in ts) for ts in turns]
        copies = [sum(len(t.copies(1)) for t in ts) for ts in turns]
        total = plan.rounds * plan.blocks * tile
        total *= plan.cast_tiles(shape, side is plan.sides["left"])[0]
        step = total // (plan.rounds * plan.blocks)
        lines.append(
            f"  {' and '.join(each.name for each in side.loop)}: cast along each "
            f"{side.along} of {side.ranks} cores, in turns, {step:,} B a step; a core "
            f"reads at most {max(reads) * tile:,} B, makes {max(makes) * tile:,} B of "
            f"it from rows ({max(copies):,} runs of rows) and receives "
            f"{total - total // side.ranks:,} B"
        )
        if side.end:
            tiles = plan.cast_tiles(shape, side is plan.sides["left"])[1]
            lines.append(
                f"  {' and '.join(each.name for each in side.end)}: the last block of "
                f"a round along each {side.along}, {tiles * tile:,} B"
            )
        if side.own:
            lines.append(
                f"  {' and '.join(each.name for each in side.own)}: read by each core "
                f"for its own threads, {plan.own_rows} rows of {shape.block[1]} tiles "
                "in its L1 at once"
            )
    terms = ", ".join(
        f"{name} {cycles / MHZ:.1f}" for name, cycles in shape.terms.items()
    )
    lines.append(f"  expected, us: {terms}; the {shape.limit} is the longest")
    lines.append(f"  written as a class: {self.folder / (thread.name + '.py')}")
    return "\n".join(lines)
