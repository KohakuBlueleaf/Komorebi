---
title: Your first threads
summary: Three small programs written as threads, whole, with what each prints on a card - walks over a graph, the game of life by rows, points that ask for their nearest centre - and what to do when a line is refused.
tags:
  - guide
  - language
---

# Your first threads

This page is for you if you know Python and have never programmed such a card.

The card has about 120 small processors, its **cores**. Each has a memory of its own, 1.5
MB, and works fast on what lies there. The data of the programs below lies in these small
memories: a large table is cut into pieces, a piece a core, and what one core needs of
another travels between them as a message.

You do not write the messages. You write **threads**. A thread is one piece of the work,
written in Python from its beginning to its end: one walk, one row, one point. You start
as many as there are pieces, 20,000 or a million, and the cores work on them side by side.
Where a thread needs another core, it says so with one of five words:

| Word | Say it when |
|---|---|
| `km.go(self.X[i])` | you want to read or change X[i]: the thread goes on where X[i] lives |
| `km.emit(self.X[i], v)` | X[i] shall take v, and you do not need to see it: the thread goes on at once |
| `km.send(self.t[j], v)` | thread j needs v, and you know j |
| `v: T = km.wait(self.t[j])` | you need what thread j sends you |
| `v: T = km.ask(self.f[i], x)` | another core works something out for you, best many questions together |

Komorebi's compiler turns your lines into the programs of the cores and their messages. You
need [Komorebi installed](../install.md) and numpy. The first two programs also run
without a card. Every program below is a whole file: copy it, run it, change it. Each one
ends by comparing the card's answer with numpy's.

## 1. Walks over a graph: go and emit

**The idea: the thread goes to the data, and gives its results away.** A graph has 4,096
nodes, with 8 ways out of each. A walk steps from node to node at random, and the program
counts how often each node is visited. The nodes are spread over the cores, so a walk moves
from core to core. Save it as `walks.py`:

```python
import numpy as np

import komorebi as km

NODES, WAYS = 4096, 8


def draw(random: km.u32) -> km.u32:
    random ^= random << 13
    random ^= random >> 17
    random ^= random << 5
    return random


class Walks(km.Program):
    ways: km.Home[km.Words[WAYS], NODES]  # the nodes each node leads to
    visits: km.Home[km.u32, NODES] = km.home(merge=km.add)

    @km.thread
    def walk(self, i: km.u32, steps: km.u32):
        node = i % NODES
        random = i + 1
        for _ in range(steps):
            km.go(self.ways[node])
            random = draw(random)
            node = self.ways[node][random % WAYS]
            km.emit(self.visits[node], 1)


def in_numpy(ways, walks, steps):
    node = np.arange(walks, dtype=np.uint32) % NODES
    random = np.arange(walks, dtype=np.uint32) + 1
    visits = np.zeros(NODES, np.uint32)
    for _ in range(steps):
        random = draw(random)
        node = ways[node, random % WAYS]
        np.add.at(visits, node, 1)
    return visits


if __name__ == "__main__":
    ways = np.random.default_rng(0).integers(0, NODES, (NODES, WAYS), np.uint32)
    print(Walks.report())
    with km.Session() as session:
        program = Walks(session, ways=ways)
        event = program.run(Walks.walk, 20000, 50)  # 20,000 walks of 50 steps
        visits = program.visits.read()
    assert (visits == in_numpy(ways, 20000, 50)).all()
    print(f"{visits.sum():,} visits in {event.microseconds / 1000:.1f} ms")
```

- The class declares its **state**. `km.Home[T, n]` is n elements, each with one owner
  core. Which core is not the thread's business.
- `walk` is the thread. Its first parameter is its number, 0 to 19,999. The others
  (`steps`) are the same for every thread.
- `km.go(self.ways[node])` before `self.ways[node]` is read: an element is read and set
  only where it lives. A `go` to the core the thread is on already costs nothing.
- `km.emit(self.visits[node], 1)` adds 1 at the owner, because the class says how a value
  meets that state: `merge=km.add`.
- `draw` is a plain function with its types written. It is the same function when numpy
  calls it, on a whole array, to check the card.
- A number is a `km.u32`, a whole number from 0 to 2^32 - 1 that wraps around, or a
  `km.fp32`, a float of 32 bits. `km.Words[8]` is 8 of the first, `km.Floats[8]` 8 of the
  second.

Run it with `TT_LOGGER_LEVEL=error python walks.py`; without the variable, lines of the
card's own software stand between these:

```text
Walks.walk (walks.py:20): moving (km.go at line 24); 1 stops, 2 segments
  line 24   go   self.ways[node]    travels      12 B  node 4, random 4, the loop's turn (line 23) 4
  line 27   emit self.visits[node]  gives         4 B  km.u32
1,000,000 visits in 5.4 ms
```

A million steps, most of them to another core, in 5.4 ms. The first lines are the
**report**: each line where the thread leaves or gives something away, and what is sent.
Here 12 bytes travel with each step: the node, the random number and how far the loop is.
Look there first when a program is slow: large numbers cost.

**Without a card** the same class runs on your computer, as the C++ its cores would run
(it takes g++ or clang++):

```python
import numpy as np

from walks import NODES, WAYS, Walks, in_numpy

ways = np.random.default_rng(0).integers(0, NODES, (NODES, WAYS), np.uint32)
program = Walks.on_host(ways=ways)
program.run(Walks.walk, 2000, 50)
assert (program.visits.read() == in_numpy(ways, 2000, 50)).all()
```

Try a new class there first: a mistake stops it with the same error, at the same line.

**The first run on a card** compiles the cores' programs: 37 s for the first program and
7 to 10 s for each of the next, on eight CPU cores. `kmr prebuild walks.py` does it
without a card. It gives zeros for every read, so it says that the script's own `assert`
failed; that is no fault of the program.

## 2. The game of life: send and wait

**The idea: threads that stay where they are and wait for each other.** A cell lives on
with two or three living neighbours, and is born with three. Here a thread is a row of
512 cells. For each step it needs the rows above and below as they were, so it sends its
own row to both neighbours and waits for theirs. Save it as `life.py`:

```python
import numpy as np

import komorebi as km

ROWS, WORDS = 96, 16  # a row is 16 words, 512 cells, a bit each


def next_word(up: km.Words[3], row: km.Words[3], down: km.Words[3]) -> km.u32:
    """The 32 cells of the middle word after one step, from the 3 x 3 words round it."""
    after = 0
    for bit in range(32):
        near = 0
        for side in range(3):
            at = 31 + bit + side  # of the 96 bits of three words
            near += (up[at // 32] >> at % 32) & 1
            near += (down[at // 32] >> at % 32) & 1
            if side != 1:
                near += (row[at // 32] >> at % 32) & 1
        alive = (row[1] >> bit) & 1
        if near == 3 or (near == 2 and alive == 1):
            after |= 1 << bit
    return after


def three(row: km.Words[WORDS], word: km.u32) -> km.Words[3]:
    return km.Words[3](
        row[(word + WORDS - 1) % WORDS], row[word], row[(word + 1) % WORDS]
    )


class Life(km.Program):
    cells: km.Home[km.Words[WORDS], ROWS]

    @km.thread
    def row(self, i: km.u32, steps: km.u32):
        km.go(self.cells[i])
        mine: km.Words[WORDS] = self.cells[i]
        above, below = (i + ROWS - 1) % ROWS, (i + 1) % ROWS
        for _ in range(steps):
            km.send(self.row[above], mine)
            km.send(self.row[below], mine)
            up: km.Words[WORDS] = km.wait(self.row[above])
            down: km.Words[WORDS] = km.wait(self.row[below])
            after = km.Words[WORDS]()
            for word in range(WORDS):
                after[word] = next_word(
                    three(up, word), three(mine, word), three(down, word)
                )
            mine = km.Words[WORDS](after)
        self.cells[i] = mine


def in_numpy(cells, steps):
    bits = np.unpackbits(cells.view(np.uint8), axis=1, bitorder="little")
    for _ in range(steps):
        near = sum(
            np.roll(bits, (y, x), (0, 1))
            for y in (-1, 0, 1)
            for x in (-1, 0, 1)
            if (y, x) != (0, 0)
        )
        bits = ((near == 3) | ((near == 2) & (bits == 1))).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").view(np.uint32)


if __name__ == "__main__":
    cells = np.random.default_rng(0).integers(0, 1 << 32, (ROWS, WORDS), np.uint32)
    print(Life.report())
    with km.Session() as session:
        program = Life(session, cells=cells, frames=ROWS)
        event = program.run(Life.row, ROWS, 100)
        after = program.cells.read()
    assert (after == in_numpy(cells, 100)).all()
    print(
        f"100 steps of {ROWS} x {32 * WORDS} cells in {event.microseconds / 1000:.1f} ms"
    )
```

- `self.row[above]` in a `send` or a `wait` is a **thread**: number `above` of the method
  `row`. No thread is ever more than one step ahead of a neighbour, because it waits for
  its value, and values arrive in the order they were sent.
- `mine: km.Words[WORDS] = self.cells[i]` copies the row, because the type is written.
  Without the type, `mine` would be the place itself.
- What a `wait` gives has its type written, always.
- `mine = km.Words[WORDS](after)` makes a second array. `mine = after` would be one array
  under two names, as in Python, and the compiler refuses the line that would change both.
- `frames=ROWS`: a thread that waits stays in a **frame** of its core while other threads
  run there. A core has 8 unless you say more. All rows of a core must be able to wait at
  once, or the run ends with `no free frame`.

```text
Life.row (life.py:35): moving (km.go at line 36); 3 stops, 4 segments
  line 36   go   self.cells[i]    travels       4 B  i 4
  line 40   send self.row[above]  gives        64 B  km.Words[16]
  line 41   send self.row[below]  gives        64 B  km.Words[16]
  line 42   wait self.row[above]  stays        80 B  i 4, mine 64, above 4, below 4, the loop's turn (line 39) 4
  line 43   wait self.row[below]  stays       144 B  i 4, mine 64, above 4, below 4, the loop's turn (line 39) 4, up 64
100 steps of 96 x 512 cells in 2.2 ms
```

`travels` goes to another core, `stays` waits in the frame, `gives` is a value sent.

## 3. The nearest centre: ask

**The idea: a few cores answer the questions of all the others, many at a time.** There are
20,000 points and 32 centres, of 16 numbers each. The nearest centre is the one with the
largest `point @ centre - centre @ centre / 2`: a matrix product, for which each core has a
unit of its own that is fastest on many rows together. So four cores hold the matrix and
answer, and each point is a thread that asks. Save it as `nearest.py`:

```python
import numpy as np

import komorebi as km

POINTS, SIZE, CENTRES = 20000, 16, 32


@km.tile_function(fidelity="HiFi4")
def layer(x, weights, bias):
    return x @ weights + bias


class Nearest(km.Program):
    points: km.Home[km.Floats[SIZE], POINTS]
    nearest: km.Home[km.u32, POINTS]
    members: km.Home[km.u32, CENTRES] = km.home(merge=km.add)
    weights: km.Copies[km.bf16, SIZE, CENTRES]  # a column a centre
    bias: km.Copies[km.bf16, CENTRES]  # less half of each centre's square

    @km.batch(32)
    def scores(self, points: km.Floats[SIZE]) -> km.Floats[CENTRES]:
        return layer(km.rows(points), self.weights, self.bias)

    @km.thread
    def point(self, i: km.u32):
        km.go(self.points[i])
        score: km.Floats[CENTRES] = km.ask(self.scores[i], self.points[i])
        best = 0
        for k in range(1, CENTRES):
            if score[k] > score[best]:
                best = k
        km.emit(self.nearest[i], best)
        km.emit(self.members[best], 1)


def in_numpy(points, centres):
    far = ((points[:, None] - centres[None]) ** 2).sum(2)
    return far.argmin(1)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    points = rng.integers(-4, 4, (POINTS, SIZE)).astype(np.float32)
    centres = rng.integers(-4, 4, (CENTRES, SIZE)).astype(np.float32)
    print(Nearest.report())
    with km.Session() as session:
        program = Nearest(
            session,
            place={"scores": range(4)},  # the first four cores answer
            frames=32,
            points=points,
            weights=centres.T,
            bias=-(centres**2).sum(1) / 2,
        )
        event = program.run(Nearest.point, POINTS)
        nearest, members = program.nearest.read(), program.members.read()
    wanted = in_numpy(points, centres)
    assert (nearest == wanted).all()
    assert (members == np.bincount(wanted, minlength=CENTRES)).all()
    print(
        f"{POINTS:,} points in {event.microseconds / 1000:.1f} ms, "
        f"{program.batch:.0f} answered together"
    )
```

- `scores` is asked by a thread for one point and answers for up to 32 together, whatever
  has arrived: `@km.batch(32)`. Its parameter is one question, its result one answer.
- `km.rows(points)` is the matrix with a row a question. `layer` is the product, and
  `@km.tile_function` puts it on the matrix unit ([more](../reference/classes.md)).
  `fidelity="HiFi4"` asks for all the bits the unit has.
- `place={"scores": range(4)}` gives the answers four cores of their own. The threads run
  on the others.
- `km.Copies[km.bf16, ...]` keeps the matrix whole on each answering core, in bfloat16, a
  float with only **8 significant bits**. The values here are whole numbers from -4 to 3,
  so that all of it is exact and the `assert` may ask for equality. With values from -8 to
  7 half a centre's square needs more bits, and 95 of the 20,000 points get another
  centre.
- `self.nearest[i]` may live on another core than `self.points[i]`, so the thread gives
  its answer with an `emit`.
- A method that is asked sees what it is given, not a `km.Home`: go there, read, then ask.

```text
Nearest.point (nearest.py:25): moving (km.go at line 26); 2 stops, 3 segments
  line 26   go   self.points[i]      travels       4 B  i 4
  line 27   ask  self.scores[i]      stays         4 B  i 4
  line 32   emit self.nearest[i]     gives         4 B  km.u32
  line 33   emit self.members[best]  gives         4 B  km.u32
20,000 points in 4.3 ms, 12 answered together
```

Which questions meet is another in every run, and so is the time: 80 runs took from 3.4 to
9.6 ms, half of them less than 5.6. With the 8 frames a core has by itself that middle is
8.2 ms: a thread that finds no frame goes round its core until one is free.

The host runs it too, with the products in numpy; as before, without `busy` and `batch`:

```python
program = Nearest.on_host(
    points=points, weights=centres.T, bias=-(centres**2).sum(1) / 2
)
program.run(Nearest.point, POINTS)
assert (program.nearest.read() == in_numpy(points, centres)).all()
```

## When a line is refused

A thread's lines mean what they mean in Python, or they are refused before anything runs,
with the line, the reason and what to write instead (long lines are wrapped here):

```text
Refused: Walks.walk, line 25, `node = self.ways[node][random % WAYS]`: self.ways[node]
is read where the thread does not stand; write km.go(self.ways[node]) before this line;
it costs nothing when the thread is there already
```

That was `walks.py` without its `km.go`. What Python would raise, the run raises, with the
line, here `life.py` with 97 threads:

```text
IndexError: life.py, line 36, `km.go(self.cells[i])`: index 96 of 96 elements
```

When every core is quiet and a thread still waits, `run` ends and says for what. Here
`life.py` started 95 threads for its 96 rows, on the host, for 3 steps:

```text
ProgramError: Life: the cores are quiet, and 6 of 95 threads have not ended; 6 wait for
a value nobody gave: thread 0 of row, line 42, `km.wait(self.row[above])`; thread 2 of
row, line 42, `km.wait(self.row[above])`; thread 1 of row, line 42,
`km.wait(self.row[above])`
```

## Where next

- [Threads written straight](../reference/thread-programs.md): every word, type and
  keyword, and threads that work on tiles.
- [Example 35](../../examples/35_threads/README.md): keys followed through a table, self-play
  with a network, a path tracer, each measured.
