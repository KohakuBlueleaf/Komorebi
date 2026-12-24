"""Each core's list of steps as the words its CPUs follow: the reads and arrivals of
mover A, compute's entries on slots of its L1, the sends and writes of mover B."""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from komorebi.dsl.threads.pinned.record import Element, Value
from komorebi.errors import ProgramError

HEAD = 6  # words: how many reads, where; entries, where; outs, where
READ_WORDS, ENTRY_WORDS, OUT_WORDS = 5, 8, 6
TAKE, GIVE = 1 << 16, 1 << 17  # of an entry: a token taken before it, given after it
ARRIVED, SENT = 0, 0  # a read's and an out's first case
RING = 4  # items a ring holds


@dataclass(frozen=True)
class Ring:
    """A buffer mover A fills for one operand's place: items of `tiles` tiles."""

    dtype: str
    tiles: int
    place: int


@dataclass(frozen=True)
class Case:
    """What an entry's code depends on: its kind, the tile function's key, its
    operands' (a Ring, or None for slots), a product's columns."""

    kind: str
    function: object = None
    takes: tuple = ()
    columns: int = 0


@dataclass
class Core:
    """One core's lists, as they are made."""

    reads: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    outs: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)  # {id of a value: its first slot}
    arrivals: dict = field(default_factory=dict)  # {id of a send: (slot, flag)}
    most: int = 0  # slots in use at once
    tokens: int = 0  # given and not yet taken, at most


def root(value):
    """The value a core holds for a wait's: the one sent, when that was here too."""
    while value.same is not None:
        value = value.same
    return value


class Placed:
    """Every core's words for the lists of `order`, and what they need: `rings`, the
    compute `cases`, the reads' (tensor, ring) and the outs' states, by number.
    `direct`: a value leaves from its own slots, which nothing else takes any more;
    else a copy of it leaves."""

    def __init__(self, lists, rank_of, dtypes, direct=True):
        self.rank_of, self.dtypes, self.direct = rank_of, dtypes, direct
        self.rings, self.cases = [], [Case("came")]
        self.sources, self.sinks = [], []
        self.functions = {}  # a case's function key: the function
        self.most_out = self.sent = self.sent_bytes = 0
        self.cores = {rank: Core() for rank in lists}
        for rank, steps in lists.items():
            self.slots_of(self.cores[rank], steps)
        for rank, steps in lists.items():
            self.words_of(self.cores[rank], steps)

    @staticmethod
    def number(items, item):
        if item not in items:
            items.append(item)
        return items.index(item)

    def across(self, thread, step):
        """Whether a send or a wait meets a thread of another rank."""
        return self.rank_of(thread) != self.rank_of(step.to)

    def slots_of(self, core, steps):
        """A run of slots for each value the core holds, from its first line to its
        last use; one that comes from another core has its own from the start."""
        last = {}
        for at, (thread, step) in enumerate(steps):
            if step.kind == "send" and not self.across(thread, step):
                continue  # the same value goes on in the other thread
            for value in (*step.takes, step.base):
                if isinstance(value, Value):
                    leaves = self.direct and step.kind in ("send", "emit")
                    until = len(steps) if leaves else at
                    last[id(root(value))] = max(until, last.get(id(root(value)), 0))
        free, ends = [], defaultdict(list)

        def take(value, at):
            count = value.count
            for k, (first, length) in enumerate(free):
                if length >= count:
                    free[k : k + 1] = [(first + count, length - count)] * (
                        length > count
                    )
                    break
            else:
                first = core.most
                core.most += count
            core.slots[id(value)] = first
            ends[last.get(id(value), at)].append((first, count))

        for thread, step in steps:
            if step.kind == "wait" and self.across(thread, step):
                take(step.out, 0)
                core.arrivals[id(step.sender)] = (
                    core.slots[id(step.out)],
                    len(core.arrivals) + 1,  # flag 0 is the mark this core sends
                )
        for at, (_, step) in enumerate(steps):
            base = None if step.base is None else root(step.base)
            if step.out is not None and step.kind != "wait":
                if base is not None and last[id(base)] == at:  # added in place
                    first = core.slots[id(base)]
                    core.slots[id(step.out)] = first
                    ends[at].remove((first, base.count))
                    ends[last.get(id(step.out), at)].append((first, base.count))
                else:
                    take(step.out, at)
            for first, count in ends.pop(at, ()):
                self.give(free, first, count)

    @staticmethod
    def give(free, first, count):
        """Slots free again, joined with their neighbours'."""
        free.append((first, count))
        free.sort()
        joined = []
        for start, length in free:
            if joined and sum(joined[-1]) == start:
                joined[-1] = (joined[-1][0], joined[-1][1] + length)
            else:
                joined.append((start, length))
        free[:] = joined

    def words_of(self, core, steps):
        """The core's reads, entries and outs in order."""
        written = {}  # {id of a value: the entry that packs it last}
        known, given = -1, []  # entries whose tokens unpack has taken
        for thread, step in steps:
            if step.kind == "wait":
                if self.across(thread, step):
                    core.reads.append([ARRIVED, core.arrivals[id(step.sender)][1]])
                    core.entries.append([0])
                continue
            if step.kind == "send" and not self.across(thread, step):
                continue
            leaves = self.direct and step.kind in ("send", "emit")
            if leaves and isinstance(step.takes[0], Value):
                core.entries.append([self.number(self.cases, Case("ready"))])
                slot = core.slots[id(root(step.takes[0]))]
                self.leaves(core, step, slot + 1)
                continue
            takes, places, after = [], [], known
            for place, operand in enumerate(step.takes):
                if isinstance(operand, Value):
                    held = id(root(operand))
                    takes.append(None)
                    places.append(core.slots[held])
                    after = max(after, written.get(held, -1))
                    continue
                ring, read = self.read(operand, place)
                core.reads.append(read)
                takes.append(ring)
                places.append(0)
            base = None if step.base is None else root(step.base)
            moved = base is not None and core.slots[id(base)] != self.out(core, step)
            if moved:  # the sums before go on elsewhere: copied, then added to
                after = max(after, written.get(id(base), -1))
            flags = 0
            if after > known:
                core.entries[after][0] |= GIVE
                given.append((after, len(core.entries)))
                flags, known = TAKE, after
            if moved:
                case = self.number(self.cases, Case("add", None, (None,)))
                slot, to = core.slots[id(base)], self.out(core, step)
                core.entries.append([case | flags, to, base.count, 0, slot])
                flags = 0
            self.entry(core, step, tuple(takes), places, flags)
            if step.out is not None:
                written[id(step.out)] = len(core.entries) - 1
        core.tokens = max(
            (sum(a <= at < b for a, b in given) for at, _ in given), default=0
        )

    @staticmethod
    def out(core, step):
        return core.slots[id(step.out)] if step.out is not None else -1

    def read(self, operand, place):
        """(its ring, mover A's words) of tiles an entry takes from DRAM."""
        if isinstance(operand, Element):
            ring = Ring(self.dtypes[operand.state], operand.count, place)
            source = self.number(self.sources, (operand.state, self.ring(ring)))
            return ring, [source + 1, operand.page, operand.count, 1, 0]
        held = operand.range
        ring = Ring(self.dtypes[held.tensor], operand.most, place)
        source = self.number(self.sources, (held.tensor, self.ring(ring)))
        first = operand.row * held.width + operand.column
        return ring, [source + 1, first, operand.columns, operand.rows, held.width]

    def ring(self, ring):
        return self.number(self.rings, ring)

    def entry(self, core, step, takes, places, flags):
        """Compute's words of a step, and mover B's of a value that leaves."""
        if step.kind in ("send", "emit"):
            count = step.takes[0].count
            case = self.number(self.cases, Case("out", None, takes))
            core.entries.append([case | flags, 0, count, 0, *places])
            self.most_out = max(self.most_out, count)
            self.leaves(core, step, 0)
            return
        key, columns, turns = None, 0, 0
        if step.function is not None:
            key = getattr(step.function, "key", step.function)
            self.functions[key] = step.function
        if step.kind == "product":
            left, right = step.takes
            columns, turns = right.columns, right.rows
            self.product_fits(step, left, right)
        case = self.number(self.cases, Case(step.kind, key, takes, columns))
        words = [case | flags, self.out(core, step), step.out.count]
        core.entries.append([*words, int(step.base is not None), *places, turns])

    def leaves(self, core, step, source):
        """Mover B's words of a send or an emit: `source`, a slot + 1 or 0, the copy."""
        count = step.takes[0].count
        if step.kind == "emit":
            sink = self.number(self.sinks, step.to.state)
            core.outs.append([sink + 1, step.to.page, count, 0, 0, source])
            return
        to = self.rank_of(step.to)
        slot, flag = self.cores[to].arrivals[id(step)]
        core.outs.append([SENT, to, slot, count, flag, source])
        self.sent, self.sent_bytes = self.sent + 1, self.sent_bytes + count * 4096

    @staticmethod
    def product_fits(step, left, right):
        """Refuses blocks that are no product of one row's tiles by as many rows."""
        made = left.rows, left.columns, right.rows, right.columns
        if (
            left.rows != 1
            or left.columns != right.rows
            or step.out.count != right.columns
        ):
            raise ProgramError(
                f"line {step.line}: a product of {made[0]} x {made[1]} by {made[2]} x "
                f"{made[3]} tiles added to {step.out.count}: give a row of tiles, a "
                "block of as many rows, and sums of as many tiles as its columns"
            )

    def table(self, cores):
        """[cores, words] uint32: each core's three lists after their places."""
        rows = {rank: self.row(core) for rank, core in self.cores.items()}
        wide = max(len(row) for row in rows.values())
        table = np.zeros((cores, wide), np.uint32)
        for rank, row in rows.items():
            table[rank, : len(row)] = row
        return table

    @staticmethod
    def row(core):
        head, body = [], []
        for items, words in (
            (core.reads, READ_WORDS),
            (core.entries, ENTRY_WORDS),
            (core.outs, OUT_WORDS),
        ):
            head += [len(items), HEAD + len(body)]
            for item in items:
                body += [*item, *[0] * (words - len(item))]
        return head + body
