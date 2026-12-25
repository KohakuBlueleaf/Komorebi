"""A class whose threads are pinned and work on tiles made a program: its state of tiles
in DRAM, and a run of its threads as lists of steps, one a core."""

import ast
import secrets
from pathlib import Path

import numpy as np

from komorebi import formats
from komorebi.dsl.files import builds, put, text_key
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.program import constants_given
from komorebi.dsl.threads import report as reports
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.front import NAME_OF, Tiles
from komorebi.dsl.threads.making.running import spans_of, whole
from komorebi.dsl.threads.owner import (
    Owner,
    constants_known,
    km_name,
    names_known,
    no_host,
)
from komorebi.dsl.threads.pinned.order import order
from komorebi.dsl.threads.pinned.place import RING, Placed
from komorebi.dsl.threads.pinned.record import Tensor, record, recording
from komorebi.dsl.threads.pinned.source import Source, field, rounded
from komorebi.dsl.threads.program import read
from komorebi.errors import ProgramError

SPARE = 96 * 1024  # of a core's L1, left for its lists and small buffers
TILE = 4096  # bytes of a value's tile


def prepare(cls):
    """Gives a class whose threads work on tiles and never go or ask its make, `run()`
    and `report()`; False for any other class."""
    owner = Owner(cls)
    if not owner.threads or not takes(owner):
        return False
    cls.__init__ = make
    cls.run = run
    cls.rank_of = rank_of
    cls.on_host = classmethod(no_host)
    cls.report = classmethod(lambda cls: report(cut_owner(Owner(cls))))
    return True


def takes(owner):
    """Whether every thread stays on its core, and one of them works on tiles."""
    tiles = any(isinstance(each.type, Tiles) for each in owner.placed.values())
    moves = {spelling(NAME_OF[word]) for word in ("go", "ask")}
    for thread in owner.threads.values():
        function = thread.function
        given = function.__annotations__.values()
        tiles = tiles or any(each is front.Tensor for each in given)
        if moves & set(function.__code__.co_names):
            return False
    return tiles


def report(threads):
    """The report of the class's threads."""
    for thread in threads.values():
        thread.why_moving = None  # a thread of another method is met where it is
    return reports.report(threads)


class State:
    """A state of tiles in DRAM: read and written whole, between two runs."""

    def __init__(self, session, name, count, tiles):
        self.name, self.count, self.tiles = name, count, tiles
        self.shape = (count, tiles, 32, 32)
        self.tensor = session.empty((count * 32, tiles * 32), "float32", "tile")
        self.session = session

    def write(self, values):
        values = np.asarray(values, np.float32)
        if values.size != np.prod(self.shape):
            raise ProgramError(
                f"{self.name}: values of shape {values.shape}; it holds "
                f"{self.count} of {self.tiles} tiles, {self.shape}"
            )
        # a row of the tensor's tiles an element
        rows = values.reshape(self.shape).transpose(0, 2, 1, 3)
        rows = rows.reshape(self.count * 32, self.tiles * 32)
        raw, _ = formats.to_bytes(rows, "float32", "tile", False)
        self.session.write(self.tensor, raw.reshape(self.tensor.pages, -1))

    def read(self):
        rows = read(self.session, self.tensor)
        rows = rows.reshape(self.count, 32, self.tiles, 32)
        return rows.transpose(0, 2, 1, 3)


def make(self, session, ranks=None, place=None, deadline=30.0, log=None, **given):
    """Makes the class for `ranks` cores of `session` (default: every one), `given` its
    constants and states by name; `place`: {method: the range of ranks its threads run
    on}; `deadline`: seconds a run may take."""
    cls = type(self)
    names_known(Owner(cls), given)
    constants, values = constants_given(cls, {}, given)
    constants_known(cls, constants)
    self.owner = owner = Owner(cls, constants)
    self.session, self.deadline, self.log = session, deadline, log
    self.ranks = session.ranks if ranks is None else ranks
    if not whole(self.ranks) or not 1 <= self.ranks <= session.ranks:
        raise ProgramError(
            f"{cls.__name__}: ranks={ranks!r}; give an int from 1 to {session.ranks}, "
            "the session's cores"
        )
    self.methods, self.made = cut_owner(owner), {}
    place = dict(place or {})
    self.spans = spans_of(owner, self.ranks, place)
    if place:
        raise ProgramError(
            f"{cls.__name__}: place of {', '.join(place)}: a state of tiles is in "
            f"DRAM; place the threads, {', '.join(self.methods)}"
        )
    self.states = {}
    for name, placed in owner.placed.items():
        if not isinstance(placed.type, Tiles):
            raise ProgramError(
                f"{cls.__name__}.{name}: a state of {placed.type.name} beside threads "
                f"of tiles; give what they read as an argument or a "
                f"km.{spelling('constant')}, or make it "
                f"km.{spelling('tile_values')}[n]"
            )
        if name in owner.merges and owner.merges[name].name != "store":
            raise ProgramError(
                f"{cls.__name__}.{name}: tiles emitted are stored, not merged; send "
                "them to one thread that adds them"
            )
        state = State(session, name, owner.count(name), placed.type.count)
        self.states[name] = state
        if name not in values and placed.kind != "home":
            raise ProgramError(
                f"{cls.__name__}: {name} is read only; give its values, {name}="
            )
        state.write(values.get(name, np.zeros(state.shape, np.float32)))
        setattr(self, name, state)
    self.report = lambda: made_report(self)


def rank_of(self, thread):
    """The rank thread (method, number) runs on: its number mod its method's ranks."""
    span = self.spans.get(thread[0], range(self.ranks))
    return span[thread[1] % len(span)]


def run(self, threads, count, *args):
    """Runs threads 0 to count - 1 of a thread method, or of each of a list of them, all
    with `args`, to their end; returns the run's event (`.microseconds`)."""
    given = threads if isinstance(threads, list | tuple) else [threads]
    names = tuple(getattr(each, "name", each) for each in given)
    for name in names:
        if name not in self.methods:
            raise ProgramError(
                f"{type(self).__name__} has no thread {name!r}: "
                f"{', '.join(self.methods)}"
            )
    if not whole(count):
        raise ProgramError(f"{count!r} threads: how many is an int of 0 or more")
    key = (names, count, args)
    if key not in self.made:
        self.made[key] = Run(self, names, count, args)
    self.last = made = self.made[key]
    loaded, _ = self.session.load_kept(made.lowered, deadline=self.deadline)
    mark = secrets.randbits(31) + 1  # no flag of a run before says this one's
    event = loaded.wait(
        loaded.submit(
            type(made.lowered).threads,
            (0, self.ranks),
            args=(*made.tensors, made.table.address, mark),
            exclusive=True,
        )
    )
    if event.kind != "done":
        loaded.stop()
        raise ProgramError(f"{type(self).__name__}: {event}")
    self.session.keep(loaded)
    return event


class Run:
    """The threads of one run, `names` 0 to `count` - 1 with `args`, as a program."""

    def __init__(self, program, names, count, args):
        owner, session = program.owner, program.session
        tensors = {name: state.tensor for name, state in program.states.items()}
        steps = {}
        with recording():
            for name in names:
                thread = program.methods[name]
                given = arguments(thread, args, tensors)
                for number in range(count):
                    steps[name, number] = record(owner, thread, number, given)
        dtypes = {name: tensor.dtype for name, tensor in tensors.items()}
        lists = order(owner, steps, program.rank_of)
        self.threads = len(steps)
        for direct in (True, False):  # a value's slots kept until it left, or a copy
            self.placed = placed = Placed(lists, program.rank_of, dtypes, direct)
            room = self.room(session)
            if self.slots * TILE <= room:
                break
        used = [name for name, _ in placed.sources] + placed.sinks
        used = [name for name in tensors if name in used]
        self.tensors = tuple(tensors[name] for name in used)
        if self.slots * TILE > room:
            raise ProgramError(
                f"{owner.cls.__name__}: {count} threads on {program.ranks} cores hold "
                f"{self.slots} tiles of values on one core at once, "
                f"{self.slots * TILE:,} B, and its L1 has {max(room, 0):,} B for them; "
                "run fewer threads at a time, or give the program more cores"
            )
        slots = min(rounded(self.slots), room // TILE)
        file = Path(program.methods[names[0]].file)
        source = Source(owner, placed, used, slots, file.name)
        folder = builds(file) / f"{owner.cls.__name__.lower()}-{text_key(source.files)}"
        for name, text in source.files.items():
            put(folder / name, text)
        space = {}
        path = folder / "threads.py"
        exec(compile(source.files["threads.py"], str(path), "exec"), space)
        grid = session.grid
        self.table = session.tensor(
            placed.table(grid[0] * grid[1]), "uint32", shard_grid=grid
        )
        self.lowered = space[source.name](
            session=session,
            log=program.log or (lambda line: None),
            **dict(zip(map(field, used), self.tensors)),
        )
        self.folder = folder

    def room(self, session):
        """The bytes of a core's L1 left for values, `slots` tiles of them."""
        placed = self.placed
        self.slots = max(1, *(core.most for core in placed.cores.values()))
        rings = RING * sum(ring.tiles for ring in placed.rings) * TILE
        return session.l1()[1] - SPARE - rings - 2 * placed.most_out * TILE


def arguments(thread, args, tensors):
    """The thread's arguments after its index: a tensor (kept in `tensors` by its
    parameter's name) or a number."""
    parameters = thread.definition.args.args[2:]
    if len(args) != len(parameters):
        raise ProgramError(
            f"{thread.where.cls}.{thread.name} takes {len(parameters)} argument(s) "
            f"after the count ({', '.join(each.arg for each in parameters) or 'none'})"
            f", {len(args)} given"
        )
    given = []
    for parameter, value in zip(parameters, args, strict=True):
        name = parameter.arg
        tensor = isinstance(parameter.annotation, ast.expr) and (
            km_name(parameter.annotation) == spelling("tensor")
        )
        if not tensor:
            given.append(value)
            continue
        if getattr(value, "layout", None) != "tile":
            raise ProgramError(
                f"{thread.where.cls}.{thread.name}: {name} is a km."
                f"{spelling('tensor')} of tiles; give one of session.tensor(..., "
                'layout="tile")'
            )
        if tensors.setdefault(name, value) is not value:
            raise ProgramError(
                f"{thread.where.cls}.{thread.name}: two tensors are named {name}; "
                "name the parameter otherwise"
            )
        given.append(Tensor(name, value.shape))
    return given


def made_report(self):
    """The threads' report, and the last run's: its cores, what they hold and send."""
    lines = [report(cut_owner(self.owner))]
    made = getattr(self, "last", None)
    if made is None:
        return lines[0]
    cores = made.placed.cores.values()
    entries = [len(core.entries) for core in cores]
    lines.append(
        f"  {made.threads} threads on {len(made.placed.cores)} cores: at most "
        f"{max(entries)} steps a core and {made.slots} tiles of values, "
        f"{made.slots * TILE:,} B of L1; {made.placed.sent} values sent from core to "
        f"core, {made.placed.sent_bytes:,} B"
    )
    lines.append(f"  written as a class: {made.folder / 'threads.py'}")
    return "\n".join(lines)
