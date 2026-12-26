"""A regular thread on a card's cores: which threads a core holds, how much of the loop
a step is, and for each core the tiles it reads, makes and casts in its turns, as the
words km_turns.hpp follows."""

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from komorebi import layout
from komorebi.errors import ProgramError

ROWS = 32  # of a tile
FACE = 16  # rows and columns of a tile's face
RANKS = 16  # km_turns.hpp: the words of a plan's core indices
STAGED, ZEROS = 1 << 31, 1 << 31  # a read into the staged rows; a copy of zeros
STEP_MOST = 2047  # rows between two of a copy's
WINDOW = 2  # blocks of a cast in flight

# In cycles: a tile product a fidelity phase, a cast's bytes a cycle and hand-shake, a
# copy of a face's rows, a DRAM read's issue, the card's DRAM bytes, a tile's way out.
PRODUCT, CAST_BYTES, CAST_START = 19, 34, 1500
COPY, READ, DRAM_BYTES, WRITE = 45, 90, 300, 150
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
MHZ = 1350


class Operand:
    """One side of the product: its tile (own, k), for each own index and turn k of
    the loop, is a whole tile of its tensor (`whole`, its page) or made of rows."""

    def __init__(self, name, tensor, rows, columns, refuse):
        self.name, self.tensor = name, tensor
        self.pitch = tensor.shape[-1] // ROWS  # tiles a row of the tensor
        self.tile_bytes = tensor.page_bytes
        first = rows[..., 0]
        height = math.prod(tensor.shape[:-1])
        valid = (tensor.logical or tensor.shape)[-2]
        if rows.shape[-1] == 1:  # an index of whole tiles
            self.whole = first >= 0
            self.row_tile = first
            self.rows = None
            inside = rows * ROWS < height
        else:
            aligned = np.where(first >= 0, first, 0)[..., None] + np.arange(ROWS)
            padded = (rows < 0) & (aligned >= valid)  # past the tensor's rows: zeros
            self.whole = (first >= 0) & (first % ROWS == 0)
            self.whole &= ((rows == aligned) | padded).all(-1)
            self.row_tile = np.where(first >= 0, first // ROWS, -1)
            self.rows = rows
            inside = rows < height
        self.column = columns.max(-1)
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
        """The copies that make each tile, 0 for a whole one."""
        counts = np.zeros(self.whole.shape, np.int64)
        for own, k in np.argwhere(self.made):
            rows = np.full(ROWS, -1) if self.rows is None else self.rows[own, k]
            counts[own, k] = sum(2 * copies_of(run) for run in runs(rows))
        return counts

    def reads(self, block, step):
        """The DRAM tiles read, `block` own indices a line, `step` turns a cast."""
        own, k = np.nonzero(self.whole)
        whole = np.column_stack([own, k, self.row_tile[own, k], self.column[own, k]])
        need = np.concatenate([self.sources, whole])
        if not len(self.sources):
            return len(whole)
        keys = np.column_stack([need[:, 0] // block, need[:, 1] // step, need[:, 2:]])
        return len(np.unique(keys, axis=0))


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
class Shape:
    """A way to put the threads on cores: `along` the own index that goes along the
    rows of cores ("i" or "j"), `cores` (columns, rows), `block` (threads of i, of j) a
    core, `step` turns of the loop a step."""

    along: str
    cores: tuple
    block: tuple
    step: int
    terms: dict = None  # cycles by what they go to

    @property
    def cycles(self):
        return (
            max(v for k, v in self.terms.items() if k != "write") + self.terms["write"]
        )

    @property
    def limit(self):
        """What takes the longest."""
        return max((v, k) for k, v in self.terms.items() if k != "write")[1]

    def lines(self, left):
        """How the left (or right) operand's blocks are cast: "row" or "column"."""
        return "column" if (self.along == "i") == left else "row"


class Plan:
    """The chosen Shape and every core's words for both operands."""

    def __init__(
        self,
        left,
        right,
        grid,
        nocs,
        fidelity,
        room,
        cores=None,
        step=None,
        ranks=None,
    ):
        self.left, self.right, self.nocs = left, right, nocs
        self.threads = left.whole.shape[0], right.whole.shape[0]
        self.turns = left.whole.shape[1]
        self.phases = PHASES[fidelity]
        self.ranks = ranks or grid[0] * grid[1]  # its first cores, those a class has
        self.shape = self.choose(grid, room, cores, step)
        self.blocks = self.turns // self.shape.step
        self.sides = {
            "left": self.side(left, True),
            "right": self.side(right, False),
        }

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
        best, least = None, None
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
                    counts = (columns, rows) if along == "i" else (rows, columns)
                    block = tuple(
                        math.ceil(n / c) for n, c in zip(self.threads, counts)
                    )
                    for each in steps:
                        shape = Shape(along, (columns, rows), block, each)
                        needs = self.l1(shape)
                        least = min(needs, least or needs)
                        if needs > room:
                            continue
                        self.estimate(shape, best)
                        if shape.terms and (best is None or shape.cycles < best.cycles):
                            best = shape
        if best is None and least is None:
            raise ProgramError(
                f"cores={cores}: {self.threads[0]} x {self.threads[1]} threads "
                f"do not go in equal blocks on it, or it is past the {self.ranks} "
                f"cores of the {grid[0]} x {grid[1]} grid that run classes; leave "
                "cores out for the plan's own choice"
            )
        if best is None:
            raise ProgramError(
                f"{self.threads[0]} x {self.threads[1]} threads need {least:,} B of a "
                f"core's L1 for their sums and one step, and {room:,} B are left: the "
                "sums of a core's threads are kept whole; store a part of the output's "
                "rows or columns a run, or give the program more cores"
            )
        return best

    def l1(self, shape):
        """The bytes of a core's buffers: sums, casts in flight, a block being made with
        its source rows, a row of tiles going out."""
        i, j = shape.block
        left, right = (
            count * shape.step * side.tile_bytes
            for count, side in ((i, self.left), (j, self.right))
        )
        out = 2 * j * self.left.tile_bytes
        return i * j * 4096 + (WINDOW + 1) * (left + right) + 2 * left + out

    def estimate(self, shape, best):
        """The shape's cycles by term; none when its products alone pass `best`."""
        i, j = shape.block
        blocks = self.turns // shape.step
        terms = {"products": i * j * self.turns * PRODUCT * self.phases}
        if best is not None and terms["products"] >= best.cycles:
            return
        dram = self.threads[0] * self.threads[1] * self.left.tile_bytes
        for side, block, left in ((self.left, i, True), (self.right, j, False)):
            ranks = shape.cores[0 if shape.lines(left) == "row" else 1]
            lines = math.ceil(len(side.whole) / block)
            size = block * shape.step * side.tile_bytes
            cast = blocks * (size / CAST_BYTES + CAST_START)
            terms[f"cast of {side.name}"] = cast if ranks > 1 else size * blocks / 64
            reads = side.reads(block, shape.step)
            making = side.copies.sum() * COPY + reads * READ
            terms[f"making {side.name}"] = making / lines / ranks
            dram += reads * side.tile_bytes
        terms["DRAM"] = dram / DRAM_BYTES
        terms["write"] = i * j * WRITE + 3000
        shape.terms = terms

    def side(self, operand, left):
        """The operand's part of the program: `made` tiles a block, `staged` tiles of
        source rows, and each core's words."""
        shape = self.shape
        along = shape.lines(left)
        block = shape.block[0 if left else 1]
        rect = (0, 0, *shape.cores)
        noc = 0 if left else 1  # the left is cast by mover A, the right by mover B
        # a row is one line over the grid's panels: a caster inside a line goes round
        # the whole row, and would meet another line on it (hazards.md)
        lines = layout.broadcasts(self.nocs.grid, self.nocs.whole, rect, along, noc)
        blocks = {}  # own block: the (reads, copies) of each block of the loop
        staged, plane = 0, 0
        for number in range(math.ceil(len(operand.whole) / block)):
            made = [
                Block(operand, number * block, block, n * shape.step, shape.step, left)
                for n in range(self.blocks)
            ]
            blocks[number] = made
            plane = max([plane] + [len(each.row_tiles) for each in made])
            staged = max([staged] + [len(each.columns) for each in made])
        size = plane * ROWS * operand.tile_bytes // (4 * FACE)
        words, cast = {}, {}
        for line in lines:
            x, y = line.cores[0]
            mine = blocks[x if along == "column" else y]
            corners = [self.nocs.noc_xy[line.cores[at]] for at in (0, -1)]
            ids = [cy * self.nocs.grid[0] + cx for cx, cy in line.cores]
            head = [cx | cy << 16 for cx, cy in corners] + [size, self.blocks]
            head += ids + [0] * (RANKS - len(ids))
            for rank, core in enumerate(ids):
                turns = mine[rank :: len(ids)]
                words[core] = packed(head, turns, plane)
                cast[core] = turns
        return Side(
            operand, along, len(lines[0].cores), block * shape.step, plane * staged,
            words, cast,
        )  # fmt: skip

    def tables(self, name):
        """The words of the class's cores for operand `name`, a row a core."""
        words, (columns, rows) = self.sides[name].words, self.shape.cores
        wide = max(len(each) for each in words.values())
        table = np.zeros((columns * rows, wide), np.uint32)
        for core, each in words.items():
            y, x = divmod(core, self.nocs.grid[0])
            table[y * columns + x, : len(each)] = each
        return table


@dataclass
class Side:
    """An operand in the plan: cast `along` lines of `ranks` cores in blocks of `made`
    tiles, `staged` tiles of source rows a block, and by core its words and turns."""

    operand: Operand
    along: str
    ranks: int
    made: int
    staged: int
    words: dict
    turns: dict


class Block:
    """One cast of an operand: own indices from `own`, turns of the loop from `k`. A
    page that rows are taken from is staged once and every tile that needs it is copied
    from there; the other pages are read whole into their tiles."""

    def __init__(self, operand, own, count, k, step, left):
        across = step if left else count  # tiles a row of the block
        stop = min(own + count, len(operand.whole))
        need = operand.sources
        mine = need[
            (need[:, 0] >= own) & (need[:, 0] < stop)
            & (need[:, 1] >= k) & (need[:, 1] < k + step)
        ]  # fmt: skip
        self.staged = [tuple(map(int, pair)) for pair in np.unique(mine[:, 2:], axis=0)]
        self.row_tiles = sorted({row for row, _ in self.staged})
        self.columns = sorted({column for _, column in self.staged})
        self.operand = operand
        self.pages, self.tiles = [], []
        staged = set(self.staged)
        for o in range(own, stop):
            for n in range(k, k + step):
                at = (o - own) * across + n - k if left else (n - k) * across + o - own
                source = int(operand.row_tile[o, n]), int(operand.column[o, n])
                if operand.whole[o, n] and source not in staged:
                    self.pages.append((source[0] * operand.pitch + source[1], at))
                else:
                    self.tiles.append((at, o, n))

    def reads(self, plane):
        """(page, its tile, or its place among the staged rows, the copies that need no
        later page) of every read, the staged rows' first."""
        out, copies = [], self.copies_after(plane)
        for number, (row, column) in enumerate(self.staged):
            place = 2 * self.columns.index(column) << 16 | self.row_tiles.index(row)
            ready = sum(after <= number for after, _ in copies)
            out.append((row * self.operand.pitch + column, STAGED | place, ready))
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
        for at, own, k in self.tiles:
            if self.operand.whole[own, k]:
                rows = self.operand.row_tile[own, k] * ROWS + np.arange(ROWS)
            elif self.operand.rows is None:
                rows = np.full(ROWS, -1)
            else:
                rows = self.operand.rows[own, k]
            start = 0
            if rows.max() >= 0:
                start = (
                    2 * self.columns.index(self.operand.column[own, k]) * plane * ROWS
                )
            tiles = np.where(rows >= 0, rows // ROWS, 0)
            rows = np.where(rows >= 0, places[tiles] * ROWS + rows % ROWS, -1)
            for row, count, source, step in runs(rows):
                # a tile is 4 faces of 16 rows: rows 16 up are in its third
                where = at * 4 * FACE + row + row // FACE * FACE | count << 16
                if source is None:
                    out.append((0, (where | ZEROS, 0)))
                    continue
                ends = {source // ROWS, (source + (count - 1) * step) // ROWS}
                column = int(self.operand.column[own, k])
                after = max(numbers[self.row_tiles[at_], column] for at_ in ends)
                out.append((after, (where, start + source | (step & 0xFFF) << 20)))

        def length(copy):
            where, source = copy
            return 1 if source >> 20 > 1 else where >> 16 & 31

        return sorted(out, key=lambda each: (each[0], length(each[1])))


def packed(head, turns, plane):
    """A core's words: the line, then each of its blocks' reads and copies; blocks with
    the same copies (the same rows of other columns) share them."""
    words = list(head) + [0] * (4 * len(turns))
    shared = {}
    for number, turn in enumerate(turns):
        for part, pairs in enumerate((turn.reads(plane), turn.copies(plane))):
            key = tuple(pairs)
            if key not in shared:
                shared[key] = len(words)
                words += [word for pair in pairs for word in pair]
            at = len(head) + 4 * number + 2 * part
            words[at : at + 2] = shared[key], len(pairs)
    return words


def distinct(threads, most):
    """The core counts up to `most` that give different blocks, none left empty."""
    counts = {math.ceil(threads / count) for count in range(1, most + 1)}
    return sorted(math.ceil(threads / block) for block in counts)
