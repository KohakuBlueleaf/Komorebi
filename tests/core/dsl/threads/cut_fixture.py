"""What the thread tests share: a class's cuts as plain values, and the line a refusal
names."""

import inspect

from komorebi.dsl.threads.cut import cut_class


def cuts(cls, thread="t"):
    """[(word, its place, {name: bytes} live over it)] of a class's thread."""
    return [
        (cut.word.kind, cut.word.place, {each.said: each.bytes for each in cut.state})
        for cut in cut_class(cls)[thread].cuts
    ]


def line_of(cls, text):
    """The file's line of the first line of `cls` that holds `text`."""
    lines, first = inspect.getsourcelines(cls)
    return first + next(at for at, line in enumerate(lines) if text in line)
