"""Cycles of a thread's product, divide and square root: each in a loop that needs the
last turn's result, on one core. See README.md."""

import math
import os

os.environ.setdefault("TT_METAL_SLOW_DISPATCH_MODE", "1")

import numpy as np

import komorebi as km

SHORT, LONG, MHZ = 100_000, 1_000_000, 1350


class Cost(km.Program):
    given: km.Home[km.fp32, 4]
    out: km.Home[km.fp32, 4]

    @km.thread
    def sums(self, i: km.u32, turns: km.u32):
        km.go(self.given[i])
        c = self.given[i]
        x = c
        for _ in range(turns):
            x = x + c
        km.emit(self.out[i], x)

    @km.thread
    def products(self, i: km.u32, turns: km.u32):
        km.go(self.given[i])
        c = self.given[i]
        x = c
        for _ in range(turns):
            x = x * c + c
        km.emit(self.out[i], x)

    @km.thread
    def quotients(self, i: km.u32, turns: km.u32):
        km.go(self.given[i])
        c = self.given[i]
        x = c
        for _ in range(turns):
            x = x / c + c
        km.emit(self.out[i], x)

    @km.thread
    def roots(self, i: km.u32, turns: km.u32):
        km.go(self.given[i])
        c = self.given[i]
        x = c
        for _ in range(turns):
            x = math.sqrt(x) + c
        km.emit(self.out[i], x)


def main():
    with km.Session() as session:
        program = Cost(session, ranks=1)
        program.given.write(np.full(4, 1.37, np.float32))

        def turn(name):
            short, long = (
                min(program.run(name, 1, turns).microseconds for _ in range(3))
                for turns in (SHORT, LONG)
            )
            return (long - short) * MHZ / (LONG - SHORT)

        bare = turn("sums")
        print(f"a loop's turn with one addition: {bare:.1f} cycles")
        for name in ("products", "quotients", "roots"):
            print(f"{name}: {turn(name) - bare:.1f} cycles more")


if __name__ == "__main__":
    main()
