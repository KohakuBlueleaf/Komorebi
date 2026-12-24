"""A thread's word where Python runs its lines: 32 bits that wrap, as on a core."""

import operator

import numpy as np

MASK = 0xFFFFFFFF


def wrapping(operation, turned=False):
    """`operation` of a word and an int, or of an int and a word, mod 2^32; a float's
    is Python's own."""

    def method(self, other):
        if not isinstance(other, int | np.integer):
            return NotImplemented
        left, right = int(self), int(other) & MASK
        return Word(operation(right, left) if turned else operation(left, right))

    return method


def left(value, step):
    return value << step if step < 32 else 0


OPERATIONS = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "floordiv": operator.floordiv,
    "mod": operator.mod,
    "lshift": left,
    "rshift": operator.rshift,
    "and": operator.and_,
    "or": operator.or_,
    "xor": operator.xor,
}


class Word(int):
    """An int from 0 to 2^32 - 1. What it meets in arithmetic becomes a word too."""

    __slots__ = ()

    def __new__(cls, value=0):
        return int.__new__(cls, operator.index(value) & MASK)

    def __neg__(self):
        return Word(-int(self))

    def __invert__(self):
        return Word(~int(self))

    def bit_count(self):
        return Word(int(self).bit_count())

    def bit_length(self):
        return Word(int(self).bit_length())


for name, operation in OPERATIONS.items():
    setattr(Word, f"__{name}__", wrapping(operation))
    setattr(Word, f"__r{name}__", wrapping(operation, turned=True))


class Words(np.ndarray):
    """uint32 values whose elements are read as words."""

    def __getitem__(self, index):
        found = super().__getitem__(index)
        return Word(found) if isinstance(found, np.uint32) else found

    def __iter__(self):
        return (self[index] for index in range(len(self)))
