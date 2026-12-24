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
from komorebi.dsl.threads.moving import COMPUTE, Moving, lowers
from komorebi.dsl.threads.owner import Owner
from komorebi.dsl.threads.placement import placements
from komorebi.dsl.threads.report import report
from komorebi.errors import MessagesGaveUp, ProgramError
from komorebi.program import description

# A program's own names, which no state takes.
TAKEN = {"report", "run", "ranks", "session", "status", *dir(description.Program)}
TAKEN |= {
    step.argval
    for step in dis.get_instructions(description.Program.__init__)
    if step.opname == "STORE_ATTR"
}
ENDED, LEFT, STATUS_WORDS = 0, 1, 4  # km_threads.hpp kThreads*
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
    deadline=30.0,
    **given,
):
    """Makes the class for `ranks` cores of `session` (default: every core). `given`:
    constants, and the values of states by name (a home not given starts at 0);
    `place`: {state: km.block, km.cyclic or a rank an index}; `copies`: {state: how many
    groups of cores hold it}; `live`: the messages alive at once, over the cores."""
    cls = type(self)
    constants, values = constants_given(cls, {}, given)
    owner = Owner(cls, constants)
    self.session, self.deadline = session, deadline
    self.ranks = session.ranks - COUNTERS if ranks is None else ranks
    self.methods = cut_owner(owner)
    for name, thread in self.methods.items():
        if not lowers(thread):
            raise ProgramError(
                f"{cls.__name__}.{name}: a thread that asks, waits, sends or works on "
                "tiles is not lowered yet"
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
    grid = session.grid
    self.status = session.tensor(
        np.zeros((grid[0] * grid[1], STATUS_WORDS), np.uint32),
        "uint32",
        shard_grid=grid,
    )
    reader, writer = runtime_kernels()
    folder = write(self, cls, placed)
    addresses = [self.status.address]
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
        "threads.hpp": self.lowered.header(name, self.ranks, placed),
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


def run(self, thread, count, *args):
    """Runs threads 0 to count - 1 of a thread method, each with `args`, to their end;
    returns the run's event (`.microseconds`)."""
    name = getattr(thread, "name", thread)
    if name not in self.methods:
        raise ProgramError(
            f"{self.name} has no thread {name!r}: {', '.join(self.methods)}"
        )
    words = arguments(self.methods[name], count, args)
    loaded = self.session.load(self, deadline=self.deadline)
    group = (0, self.ranks + COUNTERS)
    handle = loaded.submit(name, group, words, exclusive=True)
    try:
        loaded.drain(timeout=self.deadline + 5.0)
        loaded.stop()
    except MessagesGaveUp as error:
        raise_fault(self, loaded, error)
        raise
    status = self.status.read()[: self.ranks].astype(np.int64)
    ended = int(status[:, ENDED].sum())
    if not mock.active() and (ended != count or status[:, LEFT].any()):
        raise ProgramError(
            f"{self.name}.{name}: the cores are quiet with {ended} of {count} "
            "threads ended"
        )
    return loaded.event(handle)


def arguments(thread, count, args):
    """The RUN command's words: the count, then each argument's bits."""
    takes = thread.definition.args.args[2:]
    if len(args) != len(takes):
        raise ProgramError(
            f"{thread.where.cls}.{thread.name} takes {len(takes)} argument(s) after "
            f"the count ({', '.join(each.arg for each in takes) or 'none'}), "
            f"{len(args)} given"
        )
    words = [count]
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
    site = sites[number - 1]
    return site.error(
        f"{Path(site.file).name}, line {site.line}, `{site.source}`: "
        + site.why.format(seen=f"{seen:,}")
    )
