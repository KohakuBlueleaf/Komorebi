"""A class with threads run without a card: its generated C++, the same a core's CPU
runs, over ranks in one process of the host, their messages in any order."""

import shutil
import subprocess
import tempfile
import time
import types
from pathlib import Path

import numpy as np

from komorebi.device import native
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.making import running
from komorebi.errors import ProgramError

FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wno-unused-variable"]
FLAGS += ["-ffp-contract=off"]  # a * b + c rounded twice, as Python's


class State:
    """A state of a program on the host: read and written whole, between two runs."""

    def __init__(self, placement):
        self.placement = placement
        self.write(np.zeros(placement.shape, placement.dtype))

    def write(self, values):
        self.rows = self.placement.rows(values)

    def read(self):
        return self.placement.values(self.rows)


class HostProgram:
    """What `on_host()` of a class gives: its states and `run()`, as the program made on
    a session has them; no cores, so no `busy` and `batch`."""

    def __init__(
        self,
        cls,
        ranks=8,
        place=None,
        copies=None,
        live=1 << 14,
        frames=8,
        slots=64,
        deadline=30.0,
        seed=1,
        **given,
    ):
        """The make's keywords; `seed`: another order of the messages."""
        self.deadline, self.seed = deadline, seed
        owner, placed, values = running.lower(
            self, cls, ranks, place, copies, live, frames, slots, given
        )
        if owner.batches:
            name = next(iter(owner.batches))
            raise ProgramError(
                f"{cls.__name__}.{name} is a km.{spelling('batch_questions')} method: "
                "its products run on a core's matrix unit; for the host derive a class "
                f"that writes {name} as a plain method, one question to its answer"
            )
        self.live = live
        self.states = {name: State(each) for name, each in placed.items()}
        given = {k: v for k, v in values.items() if k not in owner.matrices}
        running.fill(cls, owner, self.states, given)
        for name, state in self.states.items():
            setattr(self, name, state)
        self.build(cls, placed)

    def build(self, cls, placed):
        header = self.lowered.header(
            self.name, self.ranks, placed, self.frames, self.slots_of_box, self.spans
        )
        self.kept = tempfile.TemporaryDirectory(prefix="komorebi-")  # goes with self
        self.folder = Path(self.kept.name)
        (self.folder / "threads.hpp").write_text(header)
        compiler = shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            raise ProgramError(f"{self.name}: a run on the host needs g++ or clang++")
        ours = native.native_directory()
        source = ours / "csrc" / "threads" / "ranks.cpp"
        paths = ["-I", str(ours / "include"), "-I", str(self.folder), str(source)]
        built = subprocess.run(
            [compiler, *FLAGS, *paths, "-o", str(self.folder / "ranks")],
            capture_output=True,
            text=True,
        )
        if built.returncode:
            raise ProgramError(f"{self.name}: build failed: {built.stderr}")

    def run(self, methods, count, *args):
        """As a made program's `run()`; the event's microseconds are the host's."""
        names = running.started(self, methods)
        words = running.command(self.methods, names, count, args)
        rows = []
        for state in self.states.values():
            rows.append(state.rows)
            if state.placement.cxx == "km::Table":
                rows.append(np.tile(state.placement.table(), (self.ranks, 1)))
        message = self.lowered.message_bytes() // 4
        head = [self.ranks, self.live // self.ranks, message, self.seed]
        parts = [np.array([*head, len(words), *words, len(rows)], np.uint32)]
        for each in rows:
            parts += [np.array([each.size], np.uint32), each.ravel()]
        np.concatenate(parts).tofile(self.folder / "in")
        began = time.perf_counter()
        after = self.ran(names)
        event = types.SimpleNamespace(microseconds=1e6 * (time.perf_counter() - began))
        status, after = np.split(after, [self.ranks * running.STATUS_WORDS])
        for state in self.states.values():
            state.rows, after = np.split(after, [state.rows.size])
            state.rows = state.rows.reshape(self.ranks, -1)
            if state.placement.cxx == "km::Table":
                after = after[self.ranks * state.placement.count :]
        status, after = (each.reshape(self.ranks, -1) for each in (status, after))
        running.ended(self, names, count, status, lambda: after)
        return event

    def ran(self, names):
        """The words the host's run leaves."""
        said = f"{self.name}: {', '.join(names)} on the host"
        try:
            ran = subprocess.run(
                [str(self.folder / each) for each in ("ranks", "in", "out")],
                capture_output=True,
                text=True,
                timeout=self.deadline,
            )
        except subprocess.TimeoutExpired:
            raise ProgramError(f"{said}: not ended in {self.deadline} s") from None
        if ran.returncode == 3 and ran.stdout.startswith("fault"):
            _, site, seen = ran.stdout.split()
            raise running.fault(self.lowered.unit.sites, int(site), int(seen))
        if ran.returncode:
            raise ProgramError(f"{said}: {ran.stdout}{ran.stderr}")
        return np.fromfile(self.folder / "out", np.uint32)
