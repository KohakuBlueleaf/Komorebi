"""What a make and a run of a class with threads share on a card and on the host: the
threads lowered, their states' first values, a run's words, and how its end is read."""

import struct
from pathlib import Path

import numpy as np

from komorebi.dsl.front.names import spelling
from komorebi.dsl.program import constants_given
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.front import F32
from komorebi.dsl.threads.making.placement import placements
from komorebi.dsl.threads.moving import STARTS_WORD, Moving, lowers
from komorebi.dsl.threads.owner import Owner, constants_known, names_known
from komorebi.errors import ProgramError

# km_threads.hpp kThreads*
ENDED, LEFT, UNREAD, BATCHES, QUESTIONS = range(5)
BUSY, CYCLES = 6, 8  # two words each, the low one first
STATUS_WORDS = 12
WAITS, FRAME_ENTRY, FRAME_THREAD = (2, 4), 1, 2  # km_threads.hpp kFrame*
COUNTERS = 2  # tiles that count messages, after the ranks
UNITS = 8  # messages a core may have alive, at least: at 4 a value waits for a token


def lower(self, cls, ranks, place, copies, live, frames, slots, given, cores=0):
    """The part of a make that needs no card: (the class's Owner, {state: Placement},
    the states' values), the threads lowered for `ranks` ranks, of `cores` cores."""
    for word, value in {"ranks": ranks, "frames": frames, "slots": slots}.items():
        if not isinstance(value, int | np.integer) or value < 1:
            raise ProgramError(f"{cls.__name__}: {word}={value!r}: an int of 1 or more")
    if cores and ranks > cores - COUNTERS:
        raise ProgramError(
            f"{cls.__name__}: ranks={ranks}; the session has {cores} cores, and "
            f"{COUNTERS} of them count messages: {cores - COUNTERS} at most"
        )
    owner = Owner(cls)
    names_known(owner, given)
    states = {*owner.placed, *owner.matrices}
    values = {name: given[name] for name in given if name in states}
    rest = {name: given[name] for name in given if name not in states}
    constants, _ = constants_given(cls, {}, rest)
    constants_known(cls, constants)
    owner = Owner(cls, constants)
    self.name, self.ranks = cls.__name__, ranks
    self.methods = cut_owner(owner)
    for name, thread in self.methods.items():
        if not lowers(thread):
            raise ProgramError(
                f"{cls.__name__}.{name}: a thread that works on tiles is not lowered "
                "yet"
            )
    self.lowered = Moving(owner, self.methods)
    fewest = max(UNITS * ranks, cores)
    if live < fewest:
        raise ProgramError(
            f"{cls.__name__}: live={live} messages alive over {ranks} cores; "
            f"{fewest} at least: with fewer a value waits for the others' messages"
        )
    place = dict(place or {})
    self.spans = spans_of(owner, ranks, place, self.lowered.asked)
    placed = placements(cls.__name__, owner, ranks, place, copies or {})
    self.frames = frames if self.lowered.frame_words else 0
    self.slots_of_box = slots if self.lowered.slot_words else 0
    return owner, placed, values


def fill(cls, owner, states, values):
    """Writes the values a make was given to its states."""
    for name, state in states.items():
        if name in values:
            state.write(values[name])
        elif name in owner.matrices or owner.placed[name].kind != "home":
            kind = {**owner.placed, **owner.matrices}[name].kind
            raise ProgramError(
                f"{cls.__name__}: {name} is read only, a km.{spelling(kind)}; give its "
                f"values, {name}="
            )


def spans_of(owner, ranks, place, asked=()):
    """{method: its range of ranks} of the threads and `asked` methods `place` names,
    taken out of it; the others keep off the ranks given to a batch method."""
    methods = {*owner.threads, *asked, *owner.batches}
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


def started(self, threads):
    """The names of the thread methods a run was given: one, or a list."""
    given = threads if isinstance(threads, list | tuple) else [threads]
    names = [getattr(each, "name", each) for each in given]
    for name in names:
        if name not in self.methods:
            raise ProgramError(
                f"{self.name} has no thread {name!r}: {', '.join(self.methods)}"
            )
    return names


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
        parked = heads[np.isin(heads[:, 0], WAITS)]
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
    if not whole(count):
        raise ProgramError(f"{count!r} threads: how many is an int of 0 or more")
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
        real = thread.locals[argument.arg].type is F32
        if real and isinstance(value, int | float | np.number):
            words.append(struct.unpack("<I", struct.pack("<f", value))[0])
        elif not real and whole(value):
            words.append(int(value))
        else:
            wanted = "a number" if real else "an int from 0 to 4,294,967,295"
            raise ProgramError(
                f"{thread.where.cls}.{thread.name}: {argument.arg}={value!r}; give "
                f"{wanted}, or change {argument.arg}'s type"
            )
    return words


def whole(value):
    """Whether a value of the host is a 32-bit word."""
    return isinstance(value, int | np.integer) and 0 <= value < 1 << 32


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
