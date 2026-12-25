"""A class with threads run without a card: its generated C++, the same a core's CPU
runs, over ranks in one process of the host, their messages in any order."""

import shutil
import subprocess
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np

from komorebi.device import native
from komorebi.dsl.threads.making import running
from komorebi.dsl.threads.making.matrices import Answers, Matrix, compiled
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
        self.live = live
        self.placed = {name: State(each) for name, each in placed.items()}
        matrices = {n: Matrix(n, each.type) for n, each in owner.matrices.items()}
        self.states = {**self.placed, **matrices}
        running.fill(cls, owner, self.states, values)
        for name, state in self.states.items():
            setattr(self, name, state)
        self.batch_answers = None
        self.kept = tempfile.TemporaryDirectory(prefix="komorebi-")  # goes with self
        self.folder = Path(self.kept.name)
        if self.lowered.batch is not None:
            compiled(self.lowered, self.folder, matrices)
            self.batch_answers = Answers(self.lowered.batch[1], self.states)
        self.build(placed)

    def build(self, placed):
        shape = self.frames, self.slots_of_box, self.spans
        header = self.lowered.header(self.name, self.ranks, placed, *shape, host=True)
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
        for state in self.placed.values():
            rows.append(state.rows)
            if state.placement.cxx == "km::Table":
                rows.append(np.tile(state.placement.table(), (self.ranks, 1)))
        head = [self.ranks, self.live // self.ranks, self.seed]
        parts = [np.array([*head, len(words), *words, len(rows)], np.uint32)]
        for each in rows:
            parts += [np.array([each.size], np.uint32), each.ravel()]
        np.concatenate(parts).tofile(self.folder / "in")
        began = time.perf_counter()
        after = self.ran(names)
        event = types.SimpleNamespace(microseconds=1e6 * (time.perf_counter() - began))
        status, after = np.split(after, [self.ranks * running.STATUS_WORDS])
        for state in self.placed.values():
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
        late, why = [], ""
        clock = threading.Timer(self.deadline, lambda: (late.append(1), ran.kill()))
        pipes = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.PIPE)
        command = [str(self.folder / each) for each in ("ranks", "in", "out")]
        try:
            with subprocess.Popen(command, **pipes) as ran:
                clock.start()
                while asked := ran.stdout.read(4):
                    self.answer_batch(ran, int(np.frombuffer(asked, np.uint32)[0]))
                why = ran.stderr.read().decode()
        except BrokenPipeError:
            pass  # killed while it was answered: late
        finally:
            clock.cancel()
        if late:
            raise ProgramError(f"{said}: not ended in {self.deadline} s")
        if ran.returncode == 3 and why.startswith("fault"):
            _, site, seen = why.split()
            raise running.fault(self.lowered.unit.sites, int(site), int(seen))
        if ran.returncode:
            raise ProgramError(f"{said}: {why}")
        return np.fromfile(self.folder / "out", np.uint32)

    def answer_batch(self, ran, questions):
        """Answers a packet's questions to the batch method, whose rows `ran` gives."""
        words = self.lowered.batch[1].row_words
        rows = np.frombuffer(ran.stdout.read(4 * words * questions), np.uint32)
        if rows.size == words * questions:  # else it was killed at it
            ran.stdin.write(
                self.batch_answers(rows.reshape(questions, words)).tobytes()
            )
            ran.stdin.flush()
