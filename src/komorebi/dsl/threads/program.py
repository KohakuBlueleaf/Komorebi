"""A class with threads made a program: checked when it is written, its report; made for
a session's ranks, its state in their L1, run, a fault named by the line it is at."""

import dis
import struct
from pathlib import Path

import numpy as np

from komorebi.device import mock
from komorebi.dsl.files import builds, put, text_key
from komorebi.dsl.front.names import spelling
from komorebi.dsl.program import constants_given, runtime_kernels
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.front import F32
from komorebi.dsl.threads.moving import COMPUTE, STARTS_WORD, Moving, lowers
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.placement import placements
from komorebi.dsl.threads.report import report
from komorebi.errors import MessagesGaveUp, ProgramError
from komorebi.program import description

# A program's own names, which no state takes.
TAKEN = {"report", "run", "busy", *dir(description.Program)}
TAKEN |= {
    step.argval
    for step in dis.get_instructions(description.Program.__init__)
    if step.opname == "STORE_ATTR"
}
ENDED, LEFT, UNREAD, BUSY, CYCLES = range(5)  # km_threads.hpp kThreads*
STATUS_WORDS = 8
WAITS, FRAME_ENTRY, FRAME_THREAD = 2, 1, 2  # km_threads.hpp kFrame*
UNITS = 4  # messages a core may have alive, at least: a thread's, its values', a token
COUNTERS = 2  # tiles that count messages, after the ranks


def prepare(cls):
    """Checks the class's state; gives a class with threads its make, `run()` and
    `report()`."""
    owner = Owner(cls)
    if not owner.threads:
        return
    for name in owner.placed:
        if name in TAKEN:
            raise ProgramError(
                f"{cls.__name__}.{name}: program.{name} is the program's own; give the "
                "state another name"
            )
    cls.__init__ = make
    cls.run = run
    cls.report = classmethod(lambda cls: report(cut_owner(Owner(cls))))


class State:
    """A state of a made program: read and written whole, between two runs."""

    def __init__(self, session, placement):
        self.placement = placement
        cores = session.grid[0] * session.grid[1]
        rows = np.zeros((cores, placement.part * placement.width), np.uint32)
        grid = session.grid
        self.tensor = session.tensor(rows, "uint32", shard_grid=grid)
        self.table = None
        if placement.cxx == "km::Table":
            words = np.tile(placement.table(), (cores, 1))
            self.table = session.tensor(words, "uint32", shard_grid=grid)

    def addresses(self):
        return [each.address for each in (self.tensor, self.table) if each is not None]

    def write(self, values):
        rows = np.zeros(self.tensor.shape, np.uint32)
        rows[: self.placement.ranks] = self.placement.rows(values)
        self.tensor.write(rows)

    def read(self):
        rows = self.tensor.read()[: self.placement.ranks]
        return self.placement.values(rows)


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
    self.session, self.deadline = session, deadline
    self.ranks = session.ranks - COUNTERS if ranks is None else ranks
    self.methods = cut_owner(owner)
    for name, thread in self.methods.items():
        if not lowers(thread):
            raise ProgramError(
                f"{cls.__name__}.{name}: a thread that works on tiles, or asks a "
                f"km.{spelling('batch')} method, is not lowered yet"
            )
    self.lowered = Moving(owner, self.methods)
    fewest = max(UNITS * self.ranks, session.ranks)
    if live < fewest:
        raise ProgramError(f"{cls.__name__}: live={live}; {fewest} at least")
    placed = placements(cls.__name__, owner, self.ranks, place or {}, copies or {})
    self.states = {name: State(session, each) for name, each in placed.items()}
    for name in values:
        if name not in self.states:
            raise ProgramError(
                f"{cls.__name__} has no state or constant {name} (its states: "
                f"{', '.join(self.states)})"
            )
    for name, state in self.states.items():
        if name in values:
            state.write(values[name])
        elif owner.placed[name].kind != "home":
            raise ProgramError(
                f"{cls.__name__}: {name} is read only, a "
                f"km.{spelling(owner.placed[name].kind)}; give its values, {name}="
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
    reader, writer = runtime_kernels()
    folder = write(self, cls, placed)
    addresses = [each.address for each in held]
    for state in self.states.values():
        addresses += state.addresses()
    description.Program.__init__(
        self,
        cls.__name__,
        kernels={"reader": reader, "compute": folder / "compute.cpp", "writer": writer},
        args=lambda core: ([], [], addresses),
        handlers=folder / "handlers.h",
    )
    self.dynamic(
        *self.methods,
        max_live=live,
        message_bytes=self.lowered.message_bytes(),
        counters=COUNTERS,
    )
    for name, state in self.states.items():
        setattr(self, name, state)


def write(self, cls, placed):
    """The program's generated files, in a folder named by their text."""
    name = cls.__name__
    files = {
        "threads.hpp": self.lowered.header(
            name, self.ranks, placed, self.frames, self.slots_of_box
        ),
        "compute.cpp": COMPUTE.format(name=name, methods=len(self.methods)),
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
    `program.busy` is the share of the run each core worked on threads."""
    given = threads if isinstance(threads, list | tuple) else [threads]
    names = [getattr(each, "name", each) for each in given]
    for name in names:
        if name not in self.methods:
            raise ProgramError(
                f"{self.name} has no thread {name!r}: {', '.join(self.methods)}"
            )
    words = command(self.methods, names, count, args)
    loaded = self.session.load(self, deadline=self.deadline)
    group = (0, self.ranks + COUNTERS)
    handle = loaded.submit(names[0], group, words, exclusive=True)
    try:
        loaded.drain(timeout=self.deadline + 5.0)
        loaded.stop()
    except MessagesGaveUp as error:
        raise_fault(self, loaded, error)
        raise
    event = loaded.event(handle)
    status = self.status.read()[: self.ranks].astype(np.int64)
    if not mock.active():
        ended(self, names, count, status, self.frame_memory.read()[: self.ranks])
    self.busy = status[:, BUSY] / np.maximum(status[:, CYCLES], 1)
    return event


def ended(self, names, count, status, frames):
    """Raises when the cores are quiet and a thread has not ended, or a value sent has
    not been waited for: which, and what it waits for."""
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
        heads = frames[:, : self.frames * words].reshape(-1, words)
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
        text += (
            f"; others never started for want of a frame: frames={self.frames}, and "
            f"{-(-count // self.ranks) * len(names)} is enough for all"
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
