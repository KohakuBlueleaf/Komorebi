"""A regular thread on a card's cores: which threads a core holds, in how many rounds,
how much of the loop a step is, and for each core the tiles it reads, makes and casts in
its turns, as the words km_turns.hpp follows."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from komorebi import layout
from komorebi.errors import ProgramError

ROWS = 32  # of a tile
FACE = 16  # rows and columns of a tile's face
RANKS = 16  # km_turns.hpp: the words of a plan's core indices
HEAD = 6 + RANKS  # ... and all words before its jobs
STAGED, ZEROS = 1 << 31, 1 << 31  # a read into the staged rows; a copy of zeros
TENSOR = 28  # the bit from which a read names its tensor of the line's
CLEARED = 1 << 31  # a job's tiles: some of its whole ones have rows to clear
ZEROS_BYTES = 512  # what a core has of zeros to copy
STEP_MOST = 2047  # rows between two of a copy's
WINDOW = 2  # blocks of a cast in flight
OWN_ROWS = 4  # rows of a core's own tiles in its L1, at most

AHEAD = 3  # blocks of a line that are being made at once, where they are only read

# In cycles, fitted to about 160 timed plans of products and convolutions on one card.
PRODUCT, PACK, STEP = 16.5, 47, 860  # a tile product a phase, a sum's tile, a step
CAST_BYTES, CAST_START = 31, 1930  # a cast's bytes a cycle, and its hand-shake
CAST_ROWS = 1160  # ... of a block that was made of rows, more
MAKE, READ, COPY = 2940, 335, 27  # a block a core makes; its tiles read, rows copied
DRAM_BYTES, BANKS = 260, 8  # a cycle, by all cores of all banks
LINE = 69  # bytes a cycle to the cores of one line, over the NoC link they share
WRITE, END_TILE, END_FUNCTION = 320, 135, 1315  # a tile's way out, and through an end
ROUND, START = 1130, 1480  # a round's turn-round, and a command's
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
MHZ = 1350


class Operand:
    """A read of the thread: its tile (own, k), for each own index and turn k of the
    loop (one after it; of a thread's own tile, own is i and k is j), is a whole tile of
    its tensor (`whole`, its page) or made of rows. Of a tile, `high` rows and `wide`
    columns are the tensor's; it is made zeros from row `clear` on."""

    # `free`: the rows that no one looks at, past the output's own.
    def __init__(self, name, tensor, rows, columns, refuse, free=False):
        self.name, self.tensor, self.known = name, tensor, {}
        self.pitch = tensor.shape[-1] // ROWS  # tiles a row of the tensor
        self.tile_bytes = tensor.page_bytes
        first = rows[..., 0]
        height = math.prod(tensor.shape[:-1])
        side = tensor.shape[-2]  # a matrix, padded to whole tiles as each of a batch is
        valid, wide = (tensor.logical or tensor.shape)[-2:]
        if rows.shape[-1] == 1:  # an index of whole tiles
            self.whole = first >= 0
            self.row_tile = first
            self.rows = None
            inside = rows * ROWS < height
            last = first % (side // ROWS) == side // ROWS - 1
            self.high = np.where(last & self.whole, valid - side + ROWS, ROWS)
            self.clear = np.full(first.shape, ROWS)
        else:
            inside = rows < height
            rows = np.where(rows % side < valid, rows, -1)  # none past its own rows
            first = rows[..., 0]
            aligned = np.where(first >= 0, first, 0)[..., None] + np.arange(ROWS)
            zeros = (rows < 0) & ~np.broadcast_to(free, rows.shape)
            padded = (rows < 0) & ~(zeros & (aligned % side < valid))
            self.whole = (first >= 0) & (first % ROWS == 0)
            self.whole &= ((rows == aligned) | padded).all(-1)
            self.row_tile = np.where(first >= 0, first // ROWS, -1)
            self.rows = rows
            self.high = np.full(first.shape, ROWS)
            some = self.whole & zeros.any(-1)
            self.clear = np.where(some, zeros.argmax(-1), ROWS)
        self.column = columns.max(-1)
        last = (self.column == self.pitch - 1) & (first >= 0)
        self.wide = np.where(last, wide - (self.pitch - 1) * ROWS, ROWS)
        inside &= columns < self.pitch
        if not inside.all():
            at = tuple(int(n) for n in np.argwhere(~inside)[0])
            refuse(at, int(rows[at]), int(columns[at]), height, self.pitch)
        mixed = (columns != self.column[..., None]) & (rows >= 0)
        if mixed.any():
            several = sorted({int(c) for c in columns[mixed.any(-1)][0]})
            raise ProgramError(
                f"{name}: a tile's rows come from several columns of tiles, {several}; "
                "give one column for all rows of a tile"
            )
        if not self.whole.all() and tensor.dtype != "bfloat16":
            raise ProgramError(
                f"{name} is {tensor.dtype}: some of its tiles are made of rows of "
                "others, which only bfloat16 rows can be copied into; make it bfloat16"
            )

    @cached_property
    def made(self):
        """The tiles that are not whole ones: made of rows, or zeros."""
        return ~self.whole

    @cached_property
    def sources(self):
        """(own, k, row tile, column) of every tile of the tensor a made tile needs."""
        own, k = np.nonzero(self.made)
        if self.rows is None:
            return np.empty((0, 4), np.int64)
        tiles = np.where(self.rows[own, k] >= 0, self.rows[own, k] // ROWS, -1)
        flat = np.stack(
            [np.repeat(part, ROWS) for part in (own, k)]
            + [tiles.ravel(), np.repeat(self.column[own, k], ROWS)],
            axis=1,
        )
        return np.unique(flat[flat[:, 2] >= 0], axis=0)

    @cached_property
    def copies(self):
        """The copies that make each tile, 0 for a whole one with no row cleared."""
        counts = np.zeros(self.whole.shape, np.int64)
        for clear in np.unique(self.clear[self.whole]):
            cleared = self.whole & (self.clear == clear)
            counts[cleared] = 2 * len(zeros_from(clear, self.tile_bytes))
        for own, k in np.argwhere(self.made):
            rows = np.full(ROWS, -1) if self.rows is None else self.rows[own, k]
            counts[own, k] = sum(2 * copies_of(run) for run in runs(rows))
        return counts

    def reads(self, block, step):
        """The DRAM tiles read, `block` own indices a line, `step` turns a cast."""
        if (block, step) not in self.known:
            self.known[block, step] = self.counted(block, step)
        return self.known[block, step]

    def pages(self, turns):
        """A page for every tile of the first `turns` turns: where it is read from."""
        rows, columns = self.row_tile[:, :turns], self.column[:, :turns]
        if self.rows is not None:
            rows = self.rows[:, :turns].max(-1) // ROWS
        return (rows * self.pitch + columns)[rows >= 0]

    def counted(self, block, step):
        own, k = np.nonzero(self.whole)
        whole = np.column_stack([own, k, self.row_tile[own, k], self.column[own, k]])
        need = np.concatenate([self.sources, whole])
        if not len(self.sources):
            return len(whole)
        keys = np.column_stack([need[:, 0] // block, need[:, 1] // step, need[:, 2:]])
        return len(np.unique(keys, axis=0))


def zeros_from(row, tile_bytes):
    """(first row, rows) of the runs that make a tile zeros from `row` on: each inside a
    face, and no longer than the zeros there are to copy."""
    most = min(FACE, ZEROS_BYTES * 2 * ROWS // tile_bytes)
    runs_ = []
    while row < ROWS:
        runs_.append((row, most - row % most))
        row += most - row % most
    return runs_


KNOWN_RUNS = {}


def runs(rows):
    """The copies that fill a tile's rows from `rows` (-1: zeros): (first row, rows,
    first source, step), each inside a face."""
    offset = max(int(rows.max()), 0)
    key = np.where(rows < 0, 1 << 40, rows - offset).tobytes()
    if key not in KNOWN_RUNS:
        KNOWN_RUNS[key] = found = []
        row = 0
        while row < ROWS:
            end = (row // FACE + 1) * FACE
            source, last = int(rows[row]), row + 1
            step = int(rows[last]) - source if last < end else 1
            if source < 0:
                step = 0
                while last < end and rows[last] < 0:
                    last += 1
            elif last < end and rows[last] >= 0 and abs(step) <= STEP_MOST:
                while (
                    last < end
                    and rows[last] >= 0
                    and rows[last] - rows[last - 1] == step
                ):
                    last += 1
                if step != 1 and last == row + 2:  # its second starts a better one
                    last = row + 1
            if last == row + 1:
                step = 1
            found.append(
                (row, last - row, None if source < 0 else source - offset, step)
            )
            row = last
    return [
        (row, count, None if source is None else source + offset, step)
        for row, count, source, step in KNOWN_RUNS[key]
    ]


def copies_of(run):
    """The NoC copies of a run, a half of the tile's columns."""
    _, count, source, step = run
    return 1 if source is None or step == 1 else count


@dataclass
class Work:
    """What the threads need: the reads of the loop that go the left way (their index
    names i) and the right way, those after the loop that do and `own`, a thread's own
    tiles; `sums` a thread and the `products` of a turn; the tiles its end takes and the
    functions it calls."""

    left: list
    right: list
    left_end: list
    right_end: list
    own: list
    sums: int
    products: int
    end_tiles: int
    end_functions: int
    results: int = 1

    @property
    def own_rows(self):
        """The rows of a thread's own tiles in a core's L1 at once, at most: all, where
        one result's go out before the next's begin."""
        return OWN_ROWS if self.results == 1 else 1 << 20

    @cached_property
    def threads(self):
        return len(self.left[0].whole), len(self.right[0].whole)

    @cached_property
    def turns(self):
        return self.left[0].whole.shape[1]


@dataclass
class Shape:
    """A way to put the threads on cores: `along` the own index that goes along the
    rows of cores ("i" or "j"), `cores` (columns, rows), `block` (threads of i, of j) a
    core and round, `step` turns of the loop a step, `rounds` (of i, of j)."""

    along: str
    cores: tuple
    block: tuple
    step: int
    rounds: tuple = (1, 1)
    terms: dict = None  # cycles by what they go to

    @property
    def cycles(self):
        waits = [v for k, v in self.terms.items() if k in self.SERIAL]
        return max(self.beside().values()) + sum(waits)

    SERIAL = ("first blocks", "write")  # terms that nothing goes beside

    def beside(self):
        """The terms that go beside each other: the longest is what the steps take."""
        return {k: v for k, v in self.terms.items() if k not in self.SERIAL}

    @property
    def limit(self):
        """What takes the longest."""
        return max((v, k) for k, v in self.beside().items())[1]

    @property
    def counts(self):
        """The cores that divide i, and those that divide j."""
        return self.cores if self.along == "i" else self.cores[::-1]

    def lines(self, left):
        """How the left (or right) operand's blocks are cast: "row" or "column"."""
        return "column" if (self.along == "i") == left else "row"

    def tops(self):
        """Each round's first block of i and of j: the cores' blocks before it."""
        down, across = self.rounds
        return [
            (n % down * self.counts[0], n // down * self.counts[1])
            for n in range(down * across)
        ]


class Plan:
    """The chosen Shape and every core's words for both ways of cast."""

    def __init__(
        self, work, grid, nocs, fidelity, room, cores=None, step=None, ranks=None
    ):
        self.work, self.nocs = work, nocs
        self.threads, self.turns = work.threads, work.turns
        self.phases, self.known = PHASES[fidelity], {}
        self.ranks = ranks or grid[0] * grid[1]  # its first cores, those a class has
        self.shape = self.choose(grid, room, cores, step)
        self.blocks = self.turns // self.shape.step
        self.rounds = math.prod(self.shape.rounds)
        self.own_rows = min(self.shape.block[0], self.work.own_rows)
        self.sides = {"left": self.side(True), "right": self.side(False)}

    def choose(self, grid, room, cores, step):
        """The Shape of the least estimated time that fits a core's L1: on `cores`
        (columns, rows), or on at most `cores` of them."""
        most = cores if isinstance(cores, int) else grid[0] * grid[1]
        only = None if cores is None or isinstance(cores, int) else tuple(cores)
        steps = [n for n in range(1, self.turns + 1) if self.turns % n == 0]
        if step is not None:
            if step not in steps:
                raise ProgramError(
                    f"step={step}: the loop's {self.turns} turns are not whole "
                    f"steps of it; one of {', '.join(map(str, steps))}"
                )
            steps = [step]
        best, allowed = None, False
        for along in ("i", "j"):
            sides = self.threads if along == "i" else self.threads[::-1]
            for columns in distinct(sides[0], grid[0]):
                for rows in distinct(sides[1], grid[1]):
                    if (columns, rows) != (
                        only or (columns, rows)
                    ) or columns * rows > most:
                        continue
                    if (rows - 1) * grid[0] + columns > self.ranks:
                        continue  # its last core is a link's, or a dispatcher's
                    allowed = True
                    for each in steps:
                        for shape in self.rounded(along, (columns, rows), each, room):
                            self.estimate(shape, best)
                            if shape.terms and (
                                best is None or shape.cycles < best.cycles
                            ):
                                best = shape
        if not allowed:
            raise ProgramError(
                f"cores={cores}: {self.threads[0]} x {self.threads[1]} threads "
                f"do not go in equal blocks on it, or it is past the {self.ranks} "
                f"cores of the {grid[0]} x {grid[1]} grid that run classes; leave "
                "cores out for the plan's own choice"
            )
        if best is None:
            least = self.l1(Shape("i", (1, 1), (1, 1), min(steps)))
            raise ProgramError(
                f"one thread and a step of {min(steps)} turn(s) need {least:,} B of a "
                f"core's L1, and {room:,} B are left: read fewer tensors, or a smaller "
                "format"
            )
        return best

    def rounded(self, along, cores, step, room):
        """The Shapes on `cores` that fit `room`: the one of a single round, or those
        with no round more than they need, of i, of j or of both."""
        counts = cores if along == "i" else cores[::-1]
        before = 0
        for down in range(1, math.ceil(self.threads[0] / counts[0]) + 1):
            high = math.ceil(self.threads[0] / (counts[0] * down))
            if high == before:
                continue  # as many rounds, no smaller
            before = high

            def needs(wide, high=high):
                return self.l1(Shape(along, cores, (high, wide), step))

            column = needs(2) - needs(1)  # each column of tiles takes as much
            most = (room - needs(1)) // column + 1 if needs(1) <= room else 0
            if most < 1:
                continue
            across = math.ceil(self.threads[1] / (counts[1] * most))
            wide = math.ceil(self.threads[1] / (counts[1] * across))
            yield Shape(along, cores, (high, wide), step, (down, across))
            if across == 1:
                return

    def cast_tiles(self, shape, left):
        """The tiles of a step's block of one way, and of a round's last one: what the
        end shares that way."""
        work = self.work
        block = shape.block[0 if left else 1]
        loop, end = (work.left, work.left_end) if left else (work.right, work.right_end)
        last = sum(block if len(each.whole) > 1 else 1 for each in end)
        return len(loop) * block * shape.step, last

    def l1(self, shape):
        """The bytes of a core's buffers: sums, casts in flight, a block being made with
        its source rows, a core's own tiles, a row of tiles going out."""
        i, j = shape.block
        left, right = (
            max(self.cast_tiles(shape, way)) * side[0].tile_bytes
            for way, side in ((True, self.work.left), (False, self.work.right))
        )
        tile = self.work.left[0].tile_bytes
        own = (
            min(i, self.work.own_rows)
            * j
            * sum(each.tile_bytes for each in self.work.own)
        )
        sums = self.work.sums * i * j * 4096
        rows = sum(  # a block of rows has their tiles beside it
            2 * bytes_
            for bytes_, side in ((left, self.work.left), (right, self.work.right))
            if not all(each.whole.all() for each in side)
        )
        return sums + (WINDOW + 1) * (left + right) + rows + own + 2 * j * tile

    def estimate(self, shape, best):
        """The shape's cycles by term; none when its products alone pass `best`: those
        that go beside each other in the steps, the first blocks' way here before them
        and the result's way out after them."""
        i, j = shape.block
        blocks, work = self.turns // shape.step, self.work
        rounds = math.prod(shape.rounds)
        tiles = i * j * max(shape.step * PRODUCT * self.phases, PACK) + STEP
        terms = {"products": tiles * blocks * work.products * rounds}
        if best is not None and terms["products"] >= best.cycles:
            return
        out = math.prod(self.threads) * work.results * work.left[0].tile_bytes
        dram, links, first, alone = 0, 0, 0, 0
        for way, side, end in (
            (True, work.left, work.left_end),
            (False, work.right, work.right_end),
        ):
            block, again = shape.block[not way], shape.rounds[way]
            lines = shape.counts[not way]
            ranks = shape.cores[0 if shape.lines(way) == "row" else 1]
            name = " + ".join(dict.fromkeys(each.name for each in side))
            tiles, last = self.cast_tiles(shape, way)
            sizes = [tiles * side[0].tile_bytes] * blocks
            sizes += [last * side[0].tile_bytes] * (last > 0)
            rows = 0 if all(each.whole.all() for each in side) else CAST_ROWS
            cast = sum(sizes) / CAST_BYTES + len(sizes) * (CAST_START + rows)
            terms[f"cast of {name}"] = (cast if ranks > 1 else sum(sizes) / 64) * rounds
            made = len(sizes) * again  # the blocks of a line
            making, bytes_ = made * lines * MAKE, 0
            for each in side + end:
                reads = each.reads(block, shape.step) * again
                making += each.copies.sum() * again * COPY + reads * READ
                bytes_ += reads * each.tile_bytes
            making /= lines * made  # one of them; a core's first is no step's
            terms[f"making {name}"] = making * (math.ceil(made / ranks) - 1)
            alone = max(alone, making)
            # NoC0 comes to a core down its column, NoC1 along its row
            links = max(links, bytes_ / shape.cores[0 if way else 1])
            ahead = min(self.ahead(side + end, ranks), blocks)
            bytes_ /= self.evenly(side, ahead * shape.step)
            dram += bytes_
            first += bytes_ * ahead / made
        if work.own:
            tiles = sum(each.whole.size for each in work.own)
            out += sum(each.whole.size * each.tile_bytes for each in work.own)
            terms["own tiles"] = tiles * READ / math.prod(shape.cores)
        terms["DRAM"] = max(dram / DRAM_BYTES, links / LINE)
        terms["first blocks"] = max(first / DRAM_BYTES, alone)
        each = WRITE * work.results + END_TILE * work.end_tiles
        each += END_FUNCTION * work.end_functions
        terms["write"] = max(rounds * i * j * each, out / DRAM_BYTES)
        terms["write"] += rounds * ROUND + START
        shape.terms = terms

    def evenly(self, reads, turns):
        """How evenly the DRAM's banks serve what is read at once, the tiles of `turns`
        turns: 1, or less where one bank has more of them than its share."""
        key = (turns, *(each.name for each in reads))
        if key not in self.known:
            pages = np.concatenate([each.pages(turns) for each in reads])
            banks = np.bincount(pages % BANKS, minlength=BANKS)
            self.known[key] = banks.mean() / banks.max()
        return self.known[key]

    def ahead(self, reads, ranks):
        """The blocks of a line of `ranks` cores that are being made at once: few, so
        that the first of them have the DRAM to themselves; blocks of rows take their
        cores longer than so many steps, and every core begins its next one at once."""
        return min(ranks, AHEAD) if all(e.whole.all() for e in reads) else ranks

    def side(self, left):
        """One way's part of the program: `made` tiles a block, `staged` tiles of
        source rows, and each core's words."""
        work, shape = self.work, self.shape
        loop, end = (work.left, work.left_end) if left else (work.right, work.right_end)
        own = work.own if left else []  # a core's own tiles are mover A's to bring
        along, block = shape.lines(left), shape.block[not left]
        rect = (0, 0, *shape.cores)
        noc = 0 if left else 1  # the left is cast by mover A, the right by mover B
        # a row is one line over the grid's panels: a caster inside a line goes round
        # the whole row, and would meet another line on it (hazards.md)
        lines = layout.broadcasts(self.nocs.grid, self.nocs.whole, rect, along, noc)
        names = dict.fromkeys(each.name for each in (*loop, *end, *own))
        number = {name: n for n, name in enumerate(names)}
        known = {}

        def made(parts, tiles, given=0):
            """The Block of `parts` (operand, first own index, own indices, first turn,
            turns, whether its rows are own indices), each once."""
            key = (*((id(part[0]), *part[1:]) for part in parts), given)
            if key not in known:
                placed, first = [], 0
                for operand, *rest in parts:
                    placed.append(Part(operand, number[operand.name], first, *rest))
                    first += rest[1] * rest[3]
                known[key] = Block(placed, tiles, given)
            return known[key]

        def cast_blocks(place):
            """The blocks cast to the cores at `place` of the other way, by round."""
            for top in shape.tops():
                first = (top[not left] + place) * block
                tiles = len(loop) * block * shape.step
                blocks = [
                    made(
                        [
                            (e, first, block, n * shape.step, shape.step, left)
                            for e in loop
                        ],
                        tiles,
                    )
                    for n in range(self.blocks)
                ]
                if end:
                    parts = [
                        (
                            (e, first, block, 0, 1, left)
                            if len(e.whole) > 1
                            else (e, 0, 1, 0, 1, left)
                        )
                        for e in end
                    ]
                    blocks.append(made(parts, sum(part[2] for part in parts)))
                yield blocks

        def own_blocks(top, x, y):
            """A core's own tiles of a round, a Block for each row of each tensor."""
            i, j = (x, y) if shape.along == "i" else (y, x)
            high, wide = shape.block
            row, column = (top[0] + i) * high, (top[1] + j) * wide
            return [
                made([(each, row + n, 1, column, wide, True)], wide, 1 + at)
                for n in range(high)
                for at, each in enumerate(own)
            ]

        jobs, cast = {}, {}
        for line in lines:
            x, y = line.cores[0]
            ids = [cy * self.nocs.grid[0] + cx for cx, cy in line.cores]
            for core in ids:
                jobs[core], cast[core] = [], []
            count = 0
            rounds = cast_blocks(x if along == "column" else y)
            for top, blocks in zip(shape.tops(), rounds, strict=True):
                for each in blocks:
                    core = ids[count % len(ids)]
                    jobs[core].append(each)
                    cast[core].append(each)
                    count += 1
                for core, place in zip(ids, line.cores, strict=True):
                    jobs[core] += own_blocks(top, *place)
        plane = max(len(each.row_tiles) for each in known.values())
        staged = max(len(each.columns) for each in known.values())
        size = plane * ROWS * loop[0].tile_bytes // (4 * FACE)
        words = {}
        for line in lines:
            corners = [self.nocs.noc_xy[line.cores[at]] for at in (0, -1)]
            ids = [cy * self.nocs.grid[0] + cx for cx, cy in line.cores]
            for core in ids:
                head = [cx | cy << 16 for cx, cy in corners]
                head += [size, len(jobs[core]), shape.block[0] * len(own)]
                head += ids + [0] * (RANKS - len(ids))
                head.append(self.ahead(loop + end, len(ids)))
                words[core] = packed(head, jobs[core], plane)
        return Side(
            loop, end, own, along, len(lines[0].cores),
            max(self.cast_tiles(shape, left)), plane * staged, words, cast, jobs,
        )  # fmt: skip

    def tables(self, name):
        """The words of the class's cores for the "left" or the "right" way, a row a
        core."""
        words, (columns, rows) = self.sides[name].words, self.shape.cores
        wide = max(len(each) for each in words.values())
        table = np.zeros((columns * rows, wide), np.uint32)
        for core, each in words.items():
            y, x = divmod(core, self.nocs.grid[0])
            table[y * columns + x, : len(each)] = each
        return table


@dataclass
class Side:
    """One way of cast in the plan: the reads of its steps, of a round's last block and
    of its cores' own tiles; cast `along` lines of `ranks` cores in blocks of at most
    `made` tiles, `staged` tiles of source rows a block, and by core its words, the
    blocks it casts and all its jobs in their order."""

    loop: list
    end: list
    own: list
    along: str
    ranks: int
    made: int
    staged: int
    words: dict
    turns: dict
    jobs: dict


@dataclass(frozen=True)
class Part:
    """A rectangle of an operand's tiles in a Block, from tile `first` of it on: `count`
    own indices from `own` and `step` turns from `k`; its rows the own indices (`left`)
    or the turns; `tensor` the operand's number among the line's."""

    operand: Operand
    tensor: int
    first: int
    own: int
    count: int
    k: int
    step: int
    left: bool

    def tiles(self):
        """(its tile of the block, own index, turn) of every tile there is."""
        owns, turns = self.operand.whole.shape
        across = self.step if self.left else self.count  # tiles a row of it
        for o in range(self.own, min(self.own + self.count, owns)):
            for n in range(self.k, min(self.k + self.step, turns)):
                row, column = (o - self.own, n - self.k)[:: 1 if self.left else -1]
                yield self.first + row * across + column, o, n

    def sources(self):
        """(tensor, row tile, column) of every tile whose rows it is made of."""
        need = self.operand.sources
        mine = need[
            (need[:, 0] >= self.own) & (need[:, 0] < self.own + self.count)
            & (need[:, 1] >= self.k) & (need[:, 1] < self.k + self.step)
        ]  # fmt: skip
        return {
            (self.tensor, *map(int, pair)) for pair in np.unique(mine[:, 2:], axis=0)
        }


class Block:
    """`count` tiles that one core makes at once: a cast's, or (`own` n) a row of its
    own n-th tensor. A page that rows are taken from is staged once and every tile that
    needs it is copied from there; the other pages are read whole into their tiles."""

    def __init__(self, parts, count, own=0):
        self.count, self.own = count, own
        self.staged = sorted(set().union(*(part.sources() for part in parts)))
        self.row_tiles = sorted({row for _, row, _ in self.staged})
        self.columns = sorted({(tensor, column) for tensor, _, column in self.staged})
        self.pitch = {part.tensor: part.operand.pitch for part in parts}
        self.pages, self.tiles, self.clears = [], [], []
        staged = set(self.staged)
        for part in parts:
            operand = part.operand
            for at, o, n in part.tiles():
                source = int(operand.row_tile[o, n]), int(operand.column[o, n])
                if operand.whole[o, n] and (part.tensor, *source) not in staged:
                    page = source[0] * operand.pitch + source[1]
                    self.pages.append((page, part.tensor << TENSOR | at))
                    if operand.clear[o, n] < ROWS:
                        self.clears.append((at, operand, int(operand.clear[o, n])))
                else:
                    self.tiles.append((at, part, o, n))

    def reads(self, plane):
        """(page, its tile, or its place among the staged rows, the copies that need no
        later page) of every read, the staged rows' first."""
        out, copies = [], self.copies_after(plane)
        for number, (tensor, row, column) in enumerate(self.staged):
            place = 2 * self.columns.index((tensor, column)) << 16
            place |= self.row_tiles.index(row) | tensor << TENSOR
            ready = sum(after <= number for after, _ in copies)
            out.append((row * self.pitch[tensor] + column, STAGED | place, ready))
        return out + [(*each, 0) for each in self.pages]

    def copies(self, plane):
        """(where, from) of every copy, in rows of a face, as its rows land."""
        return [copy for _, copy in self.copies_after(plane)]

    def copies_after(self, plane):
        """(the last read it needs, the copy) of every copy, in the reads' order and
        those of one length together."""
        out, numbers = [], {page: n for n, page in enumerate(self.staged)}
        places = np.full(max(self.row_tiles, default=0) + 1, -1)
        places[self.row_tiles] = np.arange(len(self.row_tiles))
        for at, part, own, k in self.tiles:
            operand = part.operand
            if operand.whole[own, k]:
                rows = operand.row_tile[own, k] * ROWS + np.arange(ROWS)
            elif operand.rows is None:
                rows = np.full(ROWS, -1)
            else:
                rows = operand.rows[own, k]
            rows = np.where(np.arange(ROWS) < operand.clear[own, k], rows, -1)
            start, column = 0, (part.tensor, int(operand.column[own, k]))
            if rows.max() >= 0:
                start = 2 * self.columns.index(column) * plane * ROWS
            tiles = np.where(rows >= 0, rows // ROWS, 0)
            rows = np.where(rows >= 0, places[tiles] * ROWS + rows % ROWS, -1)
            for row, count, source, step in runs(rows):
                # a tile is 4 faces of 16 rows: rows 16 up are in its third
                where = at * 4 * FACE + row + row // FACE * FACE | count << 16
                if source is None:
                    out.append((0, (where | ZEROS, 0)))
                    continue
                ends = {source // ROWS, (source + (count - 1) * step) // ROWS}
                tensor, column_ = column
                after = max(
                    numbers[tensor, self.row_tiles[at_], column_] for at_ in ends
                )
                out.append((after, (where, start + source | (step & 0xFFF) << 20)))

        def length(copy):
            where, source = copy
            return 1 if source >> 20 > 1 else where >> 16 & 31

        out.sort(key=lambda each: (each[0], length(each[1])))
        for at, operand, clear in self.clears:  # once every read has landed
            for row, count in zeros_from(clear, operand.tile_bytes):
                where = at * 4 * FACE + row + row // FACE * FACE | count << 16
                out.append((len(self.staged) + len(self.pages), (where | ZEROS, 0)))
        return out


def packed(head, jobs, plane):
    """A core's words: the line, then each of its jobs' reads and copies; jobs with the
    same ones (the same rows of other columns, a round's blocks again) share them."""
    words = list(head) + [0] * (6 * len(jobs))
    shared, known = {}, {}
    for number, job in enumerate(jobs):
        if id(job) not in known:
            known[id(job)] = made = []
            for pairs in (job.reads(plane), job.copies(plane)):
                key = tuple(pairs)
                if key not in shared:
                    shared[key] = len(words)
                    words += [word for pair in pairs for word in pair]
                made += [shared[key], len(pairs)]
        at = len(head) + 6 * number
        tiles = job.count | (CLEARED if job.clears else 0)
        words[at : at + 6] = *known[id(job)], tiles, job.own
    return words


def distinct(threads, most):
    """The core counts up to `most` that give different blocks, none left empty."""
    counts = {math.ceil(threads / count) for count in range(1, most + 1)}
    return sorted(math.ceil(threads / block) for block in counts)
