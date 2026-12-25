"""A class with threads made a program: checked when it is written, its report; made for
a session's ranks, its state in their L1, run, a fault named by the line it is at."""

import dis
import inspect
import math
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from komorebi import formats
from komorebi.device import mock
from komorebi.dsl import program as made
from komorebi.dsl.compile.records import Unfit
from komorebi.dsl.files import builds, put, text_key
from komorebi.dsl.program import runtime_kernels
from komorebi.dsl.threads.batch import refused_here
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.making.host import HostProgram
from komorebi.dsl.threads.making.matrices import in_tiles
from komorebi.dsl.threads.making.running import (
    BATCHES,
    BUSY,
    CYCLES,
    QUESTIONS,
    STATUS_WORDS,
    command,
    ended,
    fault,
    fill,
    lower,
    started,
)
from komorebi.dsl.threads.moving import compute_source
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.report import report
from komorebi.errors import L1BudgetError, MessagesGaveUp, ProgramError
from komorebi.program import description
from komorebi.program.several import IF_PRESENT, RVV

# pack's CPU, which runs the threads, works out floats by its own instructions.
FLOATS = {RVV: IF_PRESENT}
COUNTERS = 2  # tiles that count messages, after the ranks


def prepare(cls):
    """Checks the class's state; gives a class with threads its make, `run()`,
    `report()` and `on_host()`."""
    owner = Owner(cls)
    if not owner.threads:
        return
    for name in (*owner.placed, *owner.matrices, *owner.declared):
        if name in KEYWORDS:
            raise ProgramError(
                f"{cls.__name__}.{name}: {name}= is a keyword of the make; give the "
                f"{'constant' if name in owner.declared else 'state'} another name"
            )
        if name in TAKEN and name not in owner.declared:
            raise ProgramError(
                f"{cls.__name__}.{name}: program.{name} is the program's own; give the "
                "state another name"
            )
    cls.__init__ = make
    cls.run = run
    cls.report = classmethod(lambda cls: report(cut_owner(Owner(cls))))
    cls.on_host = classmethod(on_host)


def on_host(cls, **given):
    """The class made to run without a card: its make's keywords, without a session."""
    return HostProgram(cls, **given)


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
        padded = in_tiles(self.name, self.matrix, values, self.every)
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
    self.session, self.deadline = session, deadline
    if not hasattr(session, "load_kept"):  # one of several cards
        raise ProgramError(
            f"{cls.__name__}: threads run on one card; open the session on one, "
            f"km.Session(card=0), not a {type(session).__name__}"
        )
    ranks = session.ranks - COUNTERS if ranks is None else ranks
    owner, placed, values = lower(
        self, cls, ranks, place, copies, live, frames, slots, given, session.ranks
    )
    self.states = {name: State(session, each) for name, each in placed.items()}
    for name, matrix in owner.matrices.items():
        every = self.lowered.batch is not None and name in self.lowered.batch[1].biases
        self.states[name] = Weights(session, name, matrix.type, every)
    fill(cls, owner, self.states, values)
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
    with l1_told(self), refused_here():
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
        beside = f"{weights:,} B of matrices and " if weights else ""
        smaller = (
            ", or with smaller matrices (km.bfp8_b takes about half of km.bf16)"
            if weights
            else ", or with a smaller held object"
        )
        raise ProgramError(
            f"{self.name}: a core's L1 does not hold the program. Every core keeps "
            f"{beside}{self.frames} frames of {frame:,} B, beside its part of the "
            f"state; make it with fewer frames={smaller}.\n{table}"
        ) from error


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
        compute=FLOATS,
    )
    program.starts = next(iter(self.methods))
    return program


def batch_program(self, folder, given):
    """The program of threads that ask a batch method: the class compiler's, of the
    class whose handler runs the threads and answers their questions."""
    names = [f"given_{n}" for n in range(len(given))]
    cls = self.lowered.batch_class(description.Program, folder, names)
    made.prepare(cls, FLOATS)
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
    names = started(self, threads)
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
    busy, cycles = (status[:, w] + status[:, w + 1] * 2.0**32 for w in (BUSY, CYCLES))
    self.busy = busy / np.maximum(cycles, 1)
    self.batch = status[:, QUESTIONS].sum() / max(status[:, BATCHES].sum(), 1)
    return event


def raise_fault(self, loaded, error):
    """Raises what Python would at the line a thread's fault names."""
    for core in loaded.state()[: self.ranks]:
        gave = core["dynamic"]["gave_up"]
        if gave and gave["where"] == "fault":
            sites = self.lowered.unit.sites
            raise fault(sites, gave["position"], gave["seen"]) from error


def set_by(function):
    """The names of the attributes a function sets."""
    steps = dis.get_instructions(function)
    return {step.argval for step in steps if step.opname == "STORE_ATTR"}


# The makes' keywords, which neither a state nor a constant takes, and a program's own
# names, which no state takes.
KEYWORDS = {
    name
    for function in (make, HostProgram.__init__)
    for name in inspect.signature(function).parameters
} - {"self", "cls", "given"}
TAKEN = {"report", "run", "on_host", *dir(description.Program), *dir(HostProgram)}
TAKEN = TAKEN.union(
    *map(
        set_by,
        (description.Program.__init__, make, run, lower)
        + (HostProgram.__init__, HostProgram.build),
    )
)
