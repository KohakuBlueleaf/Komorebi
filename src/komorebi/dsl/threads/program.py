"""A class with threads made a program: checked when it is written, its report; made for
a session's ranks, its state in their L1, run, a fault named by the line it is at."""

import dis
import math
import struct
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from komorebi import formats
from komorebi.device import mock
from komorebi.dsl import program as made
from komorebi.dsl.compile.records import Unfit
from komorebi.dsl.files import builds, put, text_key
from komorebi.dsl.front.names import spelling
from komorebi.dsl.program import constants_given, runtime_kernels
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.front import F32
from komorebi.dsl.threads.moving import STARTS_WORD, Moving, compute_source, lowers
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.placement import placements
from komorebi.dsl.threads.report import report
from komorebi.errors import L1BudgetError, MessagesGaveUp, ProgramError
from komorebi.program import description
from komorebi.session.session import Session

# A program's own names, which no state takes.
TAKEN = {"report", "run", "busy", "batch", *dir(description.Program)}
TAKEN |= {
    step.argval
    for step in dis.get_instructions(description.Program.__init__)
    if step.opname == "STORE_ATTR"
}
# km_threads.hpp kThreads*
ENDED, LEFT, UNREAD, BUSY, CYCLES, BATCHES, QUESTIONS = range(7)
STATUS_WORDS = 8
WAITS, FRAME_ENTRY, FRAME_THREAD = 2, 1, 2  # km_threads.hpp kFrame*
UNITS = 8  # messages a core may have alive, at least: at 4 a value waits for a token
COUNTERS = 2  # tiles that count messages, after the ranks


def prepare(cls):
    """Checks the class's state; gives a class with threads its make, `run()` and
    `report()`."""
    owner = Owner(cls)
    if not owner.threads:
        return
    for name in (*owner.placed, *owner.matrices):
        if name in TAKEN:
            raise ProgramError(
                f"{cls.__name__}.{name}: program.{name} is the program's own; give the "
                "state another name"
            )
    cls.__init__ = make
    cls.run = run
    cls.report = classmethod(lambda cls: report(cut_owner(Owner(cls))))


def read(session, tensor):
    """A tensor's values, its program kept on the cards."""
    (pages,) = session.read(tensor)
    return formats.from_bytes(
        pages.reshape(-1), tensor.shape, tensor.dtype, tensor.layout
    )


class State:
    """A state of a made program: read and written whole, between two runs."""

    def __init__(self, session, placement):
        self.session, self.placement = session, placement
        cores = session.grid[0] * session.grid[1]
        rows = np.zeros((cores, placement.part * placement.width), np.uint32)
        grid = session.grid
        self.tensor = session.tensor(rows, "uint32", shard_grid=grid)
        self.table = None
        if placement.cxx == "km::Table":
            words = np.tile(placement.table(), (cores, 1))
            self.table = session.tensor(words, "uint32", shard_grid=grid)

    def tensors(self):
        return [each for each in (self.tensor, self.table) if each is not None]

    def write(self, values):
        rows = np.zeros(self.tensor.shape, np.uint32)
        rows[: self.placement.ranks] = self.placement.rows(values)
        raw, _ = formats.to_bytes(rows, "uint32", "row")
        self.session.write(self.tensor, raw.reshape(self.tensor.pages, -1))

    def read(self):
        rows = read(self.session, self.tensor)[: self.placement.ranks]
        return self.placement.values(rows)


class Weights:
    """A matrix of a made program: read and written whole, between two runs; its values
    as its format keeps them. `every`: its one row is each row of its tiles (a bias)."""

    def __init__(self, session, name, matrix, every):
        self.session = session
        self.name, self.matrix, self.every = name, matrix, every
        zeros = np.zeros([32 * n for n in matrix.tiles], np.float32)
        self.tensor = session.tensor(zeros, matrix.format.dtype, "tile")

    def write(self, values):
        values = np.asarray(values, np.float32)
        if values.shape != self.matrix.shape:
            raise ProgramError(
                f"{self.name}: an array of shape {self.matrix.shape}, got "
                f"{values.shape}"
            )
        values = values.reshape(self.matrix.rows, -1)
        if self.matrix.format.dtype == "bfloat16":  # half to even
            values = formats.bf16_values(formats.bf16_bits(values))
        padded = np.zeros([32 * n for n in self.matrix.tiles], np.float32)
        rows = 32 if self.every else self.matrix.rows
        padded[:rows, : self.matrix.columns] = values
        self.tensor.write(padded)  # which unloads the program: a load reads them

    def read(self):
        rows, columns = self.matrix.rows, self.matrix.columns
        values = read(self.session, self.tensor)
        return values[:rows, :columns].reshape(self.matrix.shape)


def make(
    self,
    session,
    ranks=None,
    place=None,
    copies=None,
    live=1 << 14,
    frames=8,
    slots=64,
    deadline=30.0,
    **given,
):
    """Makes the class for `ranks` cores of `session` (default: every core), `given`
    its constants and states by name; the other keywords are
    docs/reference/thread-programs.md's (Making and running it)."""
    cls = type(self)
    constants, values = constants_given(cls, {}, given)
    owner = Owner(cls, constants)
    self.name, self.session, self.deadline = cls.__name__, session, deadline
    if not isinstance(session, Session):
        raise ProgramError(
            f"{self.name}: threads run on one card; open the session on one, "
            f"km.Session(card=0), not a {type(session).__name__}"
        )
    self.ranks = session.ranks - COUNTERS if ranks is None else ranks
    self.methods = cut_owner(owner)
    for name, thread in self.methods.items():
        if not lowers(thread):
            raise ProgramError(
                f"{cls.__name__}.{name}: a thread that works on tiles is not lowered "
                "yet"
            )
    self.lowered = Moving(owner, self.methods)
    fewest = max(UNITS * self.ranks, session.ranks)
    if live < fewest:
        raise ProgramError(
            f"{cls.__name__}: live={live} messages alive over {self.ranks} cores; "
            f"{fewest} at least: with fewer a value waits for the others' messages"
        )
    place = dict(place or {})
    self.spans = spans_of(owner, self.ranks, place)
    placed = placements(cls.__name__, owner, self.ranks, place, copies or {})
    self.states = {name: State(session, each) for name, each in placed.items()}
    for name, matrix in owner.matrices.items():
        every = self.lowered.batch is not None and name in self.lowered.batch[1].biases
        self.states[name] = Weights(session, name, matrix.type, every)
    for name in values:
        if name not in self.states:
            raise ProgramError(
                f"{cls.__name__} has no state or constant {name} (its states: "
                f"{', '.join(self.states)})"
            )
    for name, state in self.states.items():
        if name in values:
            state.write(values[name])
        elif name in owner.matrices or owner.placed[name].kind != "home":
            kind = {**owner.placed, **owner.matrices}[name].kind
            raise ProgramError(
                f"{cls.__name__}: {name} is read only, a km.{spelling(kind)}; give its "
                f"values, {name}="
            )
    self.frames = frames if self.lowered.frame_words else 0
    self.slots_of_box = slots if self.lowered.slot_words else 0
    grid = session.grid
    memory = [
        STATUS_WORDS,
        self.frames * self.lowered.frame_words,
        self.slots_of_box * self.lowered.slot_words,
        self.ranks if self.slots_of_box else 0,  # the numbers of the values sent
    ]
    held = [
        session.tensor(
            np.zeros((grid[0] * grid[1], max(words, 4)), np.uint32),
            "uint32",
            shard_grid=grid,
        )
        for words in memory
    ]
    self.status, self.frame_memory, self.box, self.value_turns = held
    folder = write(self, cls, placed)
    given = [*held]
    for name in placed:
        given += self.states[name].tensors()
    options = {
        "max_live": live,
        "message_bytes": self.lowered.message_bytes(),
        "counters": COUNTERS,
    }
    kernels = threads_program if self.lowered.batch is None else batch_program
    with l1_told(self):
        self.program = kernels(self, folder, given)
    self.program.dynamic(self.program.starts, **options)
    for name, state in self.states.items():
        setattr(self, name, state)


@contextmanager
def l1_told(self):
    """An L1 budget refusal in the words of the class: what it keeps on every core."""
    try:
        yield
    except (L1BudgetError, Unfit) as error:
        batch = self.lowered.batch
        kept = [
            self.states[name].matrix for name in (batch[1].weights if batch else [])
        ]
        weights = sum(
            math.prod(matrix.tiles) * formats.tile_bytes(matrix.format.dtype)
            for matrix in kept
        )
        frame = 4 * self.lowered.frame_words
        table = getattr(error, "table", error)
        raise ProgramError(
            f"{self.name}: a core's L1 does not hold the program. Every core keeps "
            f"{weights:,} B of matrices and {self.frames} frames of {frame:,} B, "
            "beside its part of the state; make it with fewer frames=, or with "
            f"smaller matrices (km.bfp8_b takes about half of km.bf16).\n{table}"
        ) from error


def spans_of(owner, ranks, place):
    """{method: its range of ranks} of the threads and asked methods `place` names,
    taken out of it; the others keep off the ranks given to a batch method."""
    methods = {*owner.threads, *owner.helpers, *owner.batches}
    spans = {name: place.pop(name) for name in list(place) if name in methods}
    for name, span in spans.items():
        if not isinstance(span, range) or span.step != 1 or not span:
            raise ProgramError(
                f"{owner.cls.__name__}: place of {name} is {span!r}; give the ranks it "
                f"runs on, a range: range({ranks // 2}, {ranks})"
            )
        if span.start < 0 or span.stop > ranks:
            raise ProgramError(
                f"{owner.cls.__name__}: place of {name} is {span!r}, and the ranks are "
                f"0 to {ranks - 1}"
            )
    for batch in owner.batches:
        span = spans.get(batch, range(ranks))
        if len(span) == ranks:
            continue
        for name in sorted(methods - spans.keys()):
            if span.start != 0 and span.stop != ranks:
                raise ProgramError(
                    f"{owner.cls.__name__}: {batch} is on ranks {span.start} to "
                    f"{span.stop - 1}, with others on both sides; say in place= where "
                    f"{name} runs, or give {batch} the first or the last ranks"
                )
            spans[name] = range(span.start) if span.start else range(span.stop, ranks)
    return spans


def threads_program(self, folder, given):
    """The program of threads that do no tile work: compute's alone, the movers the
    runtime's."""
    reader, writer = runtime_kernels()
    addresses = [tensor.address for tensor in given]
    program = description.Program(
        self.name,
        kernels={"reader": reader, "compute": folder / "compute.cpp", "writer": writer},
        args=lambda core: ([], [], addresses),
        handlers=folder / "handlers.h",
    )
    program.starts = next(iter(self.methods))
    return program


def batch_program(self, folder, given):
    """The program of threads that ask a batch method: the class compiler's, of the
    class whose handler runs the threads and answers their questions."""
    names = [f"given_{n}" for n in range(len(given))]
    cls = self.lowered.batch_class(description.Program, folder, names)
    made.prepare(cls)
    _, batch = self.lowered.batch
    weights = {name: self.states[name].tensor for name in batch.weights}
    program = cls(
        session=self.session,
        log=lambda line: None,
        **dict(zip(names, given, strict=True)),
        **weights,
    )
    program.starts = batch.name
    return program


def write(self, cls, placed):
    """The threads' generated files, in a folder named by their text."""
    name = cls.__name__
    files = {
        "threads.hpp": self.lowered.header(
            name, self.ranks, placed, self.frames, self.slots_of_box, self.spans
        ),
        "compute.cpp": compute_source(name, len(self.methods)),
        "handlers.h": handlers(name, self.methods),
    }
    source = next(iter(self.methods.values())).file
    folder = builds(Path(source)) / f"{name.lower()}-{text_key(files)}"
    for file, text in files.items():
        put(folder / file, text)
    return folder


def handlers(name, threads):
    """The header that numbers the threads' methods, a RUN command's handlers."""
    lines = [f"// {name}'s threads, a RUN command each.", "#pragma once", ""]
    lines += ["#include <stdint.h>", ""]
    for number, thread in enumerate(threads, 1):
        kind = "".join(part.capitalize() for part in thread.split("_"))
        lines.append(f"constexpr uint32_t kHandler{kind} = {number};")
    return "\n".join(lines) + "\n"


def run(self, threads, count, *args):
    """Runs threads 0 to count - 1 of a thread method, or of each of a list of them, all
    with `args`, to their end; returns the run's event (`.microseconds`). After it
    `program.busy` is the share of the run each core worked on threads and answers, and
    `program.batch` the mean questions a batch method had together."""
    given = threads if isinstance(threads, list | tuple) else [threads]
    names = [getattr(each, "name", each) for each in given]
    for name in names:
        if name not in self.methods:
            raise ProgramError(
                f"{self.name} has no thread {name!r}: {', '.join(self.methods)}"
            )
    words = command(self.methods, names, count, args)
    with l1_told(self):
        loaded, new = self.session.load_kept(self.program, deadline=self.deadline)
    if new and self.lowered.batch is not None and self.lowered.batch[1].weights:
        _, batch = self.lowered.batch
        span = self.spans.get(batch.name, range(self.ranks))
        weights = [self.states[name].tensor for name in batch.weights]
        loaded.wait(
            loaded.submit(self.program.load, (span.start, len(span)), args=weights)
        )
    group = (0, self.ranks + COUNTERS)
    handle = loaded.submit(self.program.starts, group, words, exclusive=True)
    try:
        event = loaded.wait(handle, timeout=self.deadline + 5.0)
    except MessagesGaveUp as error:
        raise_fault(self, loaded, error)
        raise
    self.session.keep(loaded)
    status = read(self.session, self.status)[: self.ranks].astype(np.int64)
    if not mock.active():
        ended(self, names, count, status, self.frame_memory.read)
    self.busy = status[:, BUSY] / np.maximum(status[:, CYCLES], 1)
    self.batch = status[:, QUESTIONS].sum() / max(status[:, BATCHES].sum(), 1)
    return event


def ended(self, names, count, status, frames):
    """Raises when the cores are quiet and a thread has not ended, or a value sent has
    not been waited for: which, and what it waits for, by what `frames()` reads."""
    wanted, seen = count * len(names), int(status[:, ENDED].sum())
    if seen == wanted and not status[:, UNREAD].any():
        return
    said = f"{self.name}: the cores are quiet, and "
    if seen == wanted:
        raise ProgramError(
            f"{said}{int(status[:, UNREAD].sum())} value(s) were sent to threads that "
            "never waited for them"
        )
    parked = []
    if self.frames:
        words = self.lowered.frame_words
        heads = frames()[: self.ranks, : self.frames * words].reshape(-1, words)
        parked = heads[heads[:, 0] == WAITS]
    waits = [
        f"thread {int(head[FRAME_THREAD])} of "
        + self.lowered.entries[int(head[FRAME_ENTRY]) - 1].said
        for head in parked[:3]
    ]
    text = f"{said}{wanted - seen} of {wanted} threads have not ended"
    if waits:
        text += f"; {len(parked)} wait for a value nobody gave: " + "; ".join(waits)
    if status[:, LEFT].any():
        cores = min(len(self.spans.get(name, range(self.ranks))) for name in names)
        text += (
            f"; others never started for want of a frame: frames={self.frames}, and "
            f"{-(-count // cores) * len(names)} is enough for all"
        )
    raise ProgramError(text)


def command(methods, names, count, args):
    """The RUN command's words: the count, each argument's bits, the methods that
    start, a bit each."""
    for name in names:
        words = [count, *arguments(methods[name], args)]
    starts = sum(1 << list(methods).index(name) for name in names)
    return [*words, *[0] * (STARTS_WORD - len(words)), starts]


def arguments(thread, args):
    """Each argument's bits, as the thread's parameter has it."""
    takes = thread.definition.args.args[2:]
    if len(args) != len(takes):
        raise ProgramError(
            f"{thread.where.cls}.{thread.name} takes {len(takes)} argument(s) after "
            f"the count ({', '.join(each.arg for each in takes) or 'none'}), "
            f"{len(args)} given"
        )
    words = []
    for argument, value in zip(takes, args, strict=True):
        if thread.locals[argument.arg].type is F32:
            words.append(struct.unpack("<I", struct.pack("<f", value))[0])
        elif isinstance(value, int | np.integer) and 0 <= value < 1 << 32:
            words.append(int(value))
        else:
            raise ProgramError(
                f"{thread.where.cls}.{thread.name}: {argument.arg}={value!r} is no "
                "32-bit word"
            )
    return words


def raise_fault(self, loaded, error):
    """Raises what Python would at the line a thread's fault names."""
    for core in loaded.state()[: self.ranks]:
        gave = core["dynamic"]["gave_up"]
        if gave and gave["where"] == "fault":
            sites = self.lowered.unit.sites
            raise fault(sites, gave["position"], gave["seen"]) from error


def fault(sites, number, seen):
    """The Python error of site `number`, which saw the value `seen`."""
    if number == 0:
        return ProgramError(
            f"a core's box is full: {seen} values sent there, or threads, wait for the "
            "other; make the program with more, slots="
        )
    site = sites[number - 1]
    return site.error(
        f"{Path(site.file).name}, line {site.line}, `{site.source}`: "
        + site.why.format(seen=f"{seen:,}")
    )
