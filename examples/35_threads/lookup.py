"""Threads that follow keys through a table spread over the cores: a key's slot gives a
value's number, the value gives the next key. See README.md."""

import komorebi as km

MULTIPLY, ADD = 7, 3  # the next key's number: value number x 7 + 3
KEY, VALUE = 0, 1  # a slot's words


def mix(x: km.u32) -> km.u32:
    """A key from its number: 32 bits, no two alike."""
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    x *= 0x846CA68B
    x ^= x >> 16
    return x


class Lookup(km.Program):
    """An open table: a key is in slot key % SLOTS or the first after it that has it."""

    KEYS = km.constant(6554)
    SLOTS = km.constant(16384)
    THREADS = km.constant(10000)
    slots: km.Home[km.Words[2], SLOTS]
    values: km.Home[km.u32, KEYS]
    totals: km.Home[km.u32, THREADS]

    @km.thread
    def query(self, thread: km.u32, steps: km.u32):
        key = mix(thread % self.KEYS + 1)
        total = 0
        for _ in range(steps):
            slot = key % self.SLOTS
            km.go(self.slots[slot])
            while self.slots[slot][KEY] != key:
                slot = (slot + 1) % self.SLOTS
                km.go(self.slots[slot])
            number: km.u32 = self.slots[slot][VALUE]
            km.go(self.values[number])
            total += self.values[number]
            key = mix((number * MULTIPLY + ADD) % self.KEYS + 1)
        km.emit(self.totals[thread], total)


if __name__ == "__main__":
    print(Lookup.report())
