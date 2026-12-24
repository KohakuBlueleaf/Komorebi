"""What `program.report()` prints: each thread's words, what each costs in bytes."""

from pathlib import Path

from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import NAME_OF, STOPS


def thread_lines(thread):
    """The report of one thread: a line a word, in the source's order."""
    stops = sum(cut.word.number > 0 for cut in thread.cuts)
    kind = (
        f"moving ({thread.why_moving})"
        if thread.why_moving
        else "pinned, one thread a rank"
    )
    lines = [
        f"{thread.owner.cls.__name__}.{thread.name} ({Path(thread.file).name}:"
        f"{thread.definition.lineno}): {kind}; {stops} stops, {stops + 1} segments"
    ]
    rows = [row(cut) for cut in thread.cuts]
    wide = max((len(place) for _, _, place, *_ in rows), default=0)
    for line, word, place, verb, total, parts in rows:
        lines.append(
            f"  line {line:<4} {word:<4} {place:<{wide}}  {verb:<7} {total:>7} B"
            + (f"  {parts}" if parts else "")
        )
    return lines


def row(cut):
    """(line, word, place, verb, bytes, parts) of a word."""
    word = cut.word
    if word.kind in STOPS:
        verb = "travels" if word.kind == "go" else "stays"
        total = sum(local.bytes for local in cut.state)
        parts = ", ".join(
            f"{local.said} {local.bytes:,}"
            + f" (a view: {local.place} is read again after)" * bool(local.place)
            for local in cut.state
        )
    else:
        verb = "gives"
        total = sum(kind.bytes for kind in cut.gives if kind is not None)
        parts = ", ".join(kind.name if kind else "?" for kind in cut.gives)
    return (
        cut.line,
        spelling(NAME_OF[word.kind]),
        word.place,
        verb,
        f"{total:,}",
        parts,
    )


def report(threads):
    """The report of a class's threads."""
    return "\n".join(line for one in threads.values() for line in thread_lines(one))
