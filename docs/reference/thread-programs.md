---
title: Threads Written Straight
summary: A class's work written as one straight thread in five words, the three ways its state lives, how the compiler cuts it, what the report prints and what is refused.
tags:
  - reference
  - language
---

# Threads written straight

A class deriving `km.Program` may have `@km.thread` methods. A thread is one piece of
work, written straight. It runs on one core until one of five words sends it, or a value
of it, to another; the compiler cuts it there. (The C programs that run on the X280
cores are [X280 threads](threads.md), another thing.)
New to it: [your first threads](../guides/first-threads.md), three small programs, whole.

```python
class Lookup(km.Program):
    table: km.Home[km.Words[2], SLOTS]
    values: km.Home[km.u32, KEYS]
    totals: km.Home[km.u32, THREADS]

    @km.thread
    def query(self, thread: km.u32, steps: km.u32):
        key = mix(thread % self.KEYS + 1)
        total = 0
        for _ in range(steps):
            slot = key % self.SLOTS
            km.go(self.table[slot])
            while self.table[slot][KEY] != key:
                slot = (slot + 1) % self.SLOTS
                km.go(self.table[slot])
            number: km.u32 = self.table[slot][VALUE]
            km.go(self.values[number])
            total += self.values[number]
            key = mix((number * MULTIPLY + ADD) % self.KEYS + 1)
        km.emit(self.totals[thread], total)
```

Its first parameter is its own index, 0 to the number of threads started less one; the
others are the same for every thread.

## The five words

| Word | What it says | The thread after it |
|---|---|---|
| `km.go(self.X[i])` | go on where X[i] lives; nothing happens when it is here | runs there, and does not come back by itself |
| `km.emit(self.X[i], v)` | v to X[i]'s owner, merged by X's rule | goes on at once |
| `km.send(self.t[j], v)` | v to thread j of method t | goes on at once |
| `v = km.wait(self.t[j])` | the value thread j sent me | goes on when it is here |
| `v = km.ask(self.f[i], x)` | method f's answer for x | goes on when it is here |

A word stands on a line of its own. A `wait` or an `ask` gives a value with a type
(`value: km.fp32 = km.ask(...)`), or adds to a name that has one (`total += km.wait(...)`).
A method that is asked works on what it is given and on `km.Everywhere` states, not on a
home, which may live on another core: the thread goes there, reads it and passes the value.

## Where state lives

The class declares its state; an index says which part of it.

| Annotation | How it lives |
|---|---|
| `km.Home[T, n]` | one owner an index, read and written only there |
| `km.Copies[T, n]` | read only, on one core or several; a go takes a holder, itself first |
| `km.Everywhere[T, n]` | read only, on every core |
| `km.Copies[km.bf16, rows, columns]` | a matrix, read only, of a batch method; `km.bfp8_b` for `km.bf16`: half the L1 |
| `km.Copies[km.bf16, columns]` | a row that a batch method adds to every row: a bias |

How an emitted value meets a home is the class's:
`film: km.Home[km.Floats[3], PIXELS] = km.home(merge=km.add)`, one of `km.add`, `km.min`,
`km.max`, `km.store` (the default, the last one stays) or a method of the class, `(old,
new)` to the merged value. Where index i lives is no thread's business: the make says it,
`km.block` (the default, runs of indices), `km.cyclic` or a list with a rank an index.

A home is read where the thread stands: after `km.go(self.X[i])`, X[i] is read and written
until i changes or the thread goes on. A read anywhere else is refused.

## The values of a thread

| Type | What it is |
|---|---|
| `km.u32`, `km.fp32` | a word (its arithmetic wraps at 2^32), a float |
| `km.Words[n]`, `km.Floats[n]` | n of them, made by `km.Words[2](a, b)` (`km.Words[2]()`: zeros), read and set by index |
| `km.Held[T]` | an object of a class of annotated fields; it stays in the L1 of the core that made it |
| `km.Tiles[n]` | n float32 tiles of a core's L1 |

A name takes the type its first line gives it, or the one written: `row: km.fp32 = ...`.

A function returns one of these, or several together, a tuple of words, floats and
arrays. It may not change an array it was given: it returns the changed copy beside its
value.

```python
def draw(random: km.u32) -> tuple[km.u32, km.fp32]:
    random ^= random << 13
    random ^= random >> 17
    random ^= random << 5
    return random, (random >> 9) / 8388608.0


random, x = draw(random)  # in a thread
```

**A thread's lines mean what they mean in Python, or are refused.** An element that is a
word or a float is a value: `old = self.left[i]` reads it there, and `old` keeps it
whatever happens to the place. An element that is an array or tiles is, taken by a name, a
**view**: `row = self.table[slot]` is the place itself, and `row[1] += 1` changes it. With
the type written, `row: km.Words[2] = self.table[slot]`, it is copied. Two names of one
array (`b = a`, or such a copy and its place) are allowed as long as no line sets an
element of one while the other could show it; `b = km.Words[2](a)` makes a second array.

While a thread stands at a `wait` or an `ask`, other threads of the core may change the
place of a view, which is read again after it; the report says so on that line:

```python
row = self.table[slot]
worth: km.fp32 = km.ask(self.worth[slot], row)
total = row[VALUE]  # as it is now, not as it was before the ask
```

```text
  line 22   ask  self.worth[slot]  stays         8 B  i 4, row 4 (a view: self.table[slot] is read again after)
```

## Questions answered together

A method with `@km.batch(32)` gets the questions of one packet together, as many as have
arrived, up to 32; it never waits for more. It works on them as numpy would, a matrix
with a row a question:

```python
@km.tile_function(fidelity="HiFi4")
def layer(x, weights):
    return x @ weights


class NetworkPlay(SelfPlay):
    w1: km.Copies[km.bf16, 64, 128]
    w2: km.Copies[km.bf16, 128, 128]
    w3: km.Copies[km.bf16, 128, 1]

    @km.batch(32)
    def worth(self, boards: km.Words[2]) -> km.fp32:
        x = km.rows(connect.planes(board) for board in boards)
        first = relu(layer(x, self.w1))
        second = relu(layer(first, self.w2))
        return layer(second, self.w3)
```

Its types are one question's and one answer's. The thread that asks does not know:
`value: km.fp32 = km.ask(self.worth[i], board)`, as of any method.

| Line | Meaning |
|---|---|
| `x = km.rows(f(q) for q in questions)` | row i the floats f makes of question i, once a method |
| `x = km.rows(questions)` | the same of questions that are `km.Floats[n]` |
| `y = f(g(x, self.w))` | g a product (`return a @ w`), f any [tile functions](classes.md) of one matrix that work on each value by itself |
| `y = f(g(x, self.w, self.b))` | the same with g `return a @ w + b`, b a row |
| `return y` | row i is question i's answer: as many columns as the answer has floats |

Shapes are numpy's, and a wrong one is refused with both numbers. What a product reads is
kept in bfloat16: rows and weights rounded half to even, a matrix between two lines half
away from zero; the answers are float32. The matrix unit adds terms of one size exactly;
terms of different sizes lose low bits (the largest error of a random network of two
layers is 2 in 10,000 of its largest answer). A product at `fidelity="HiFi2"` takes half
the matrix unit's time of HiFi4 and reads the first 7 of the 8 bits of x.

A question has at most 61 words, an answer 62: a message is 256 bytes. When an answer is
wider, return fewer values, or ask twice.

Every core keeps room for the matrices and for `frames` frames, whether it answers or
asks; a program too large for the L1 is refused with the bytes that are too many.

## The cut

A stop is a `go`, a `wait` or an `ask`. What later lines still read is the thread's state
there, and only that: over a `go` it travels, over a `wait` or an `ask` it stays in the
core, which takes other work meanwhile. A loop's turn is state too.

`print(Lookup.report())`:

```text
Lookup.query (lookup.py:36): moving (km.go at line 41); 3 stops, 4 segments
  line 41   go   self.table[slot]     travels      20 B  thread 4, key 4, total 4, ...
  line 44   go   self.table[slot]     travels      20 B  thread 4, key 4, total 4, ...
  line 46   go   self.values[number]  travels      16 B  thread 4, total 4, ...
  line 49   emit self.totals[thread]  gives         4 B  km.u32
```

An argument that is the same for every thread (`steps`) is on every core, and no part of
the state.

A thread is **pinned** when it has no `go` and no `ask`, and its sends and waits name
threads of its own method by its index, constants and loops: one thread a rank, thread j
on rank j. Every other thread is **moving**; the report says which line makes it so.

A pinned thread that reads tensors is a [regular thread](#regular-threads); a class whose
threads work on tiles and never `go` or `ask` runs as [pinned threads of
tiles](#pinned-threads-of-tiles).

## Making and running it

```python
with km.Session() as session:
    program = Lookup(session, table=table, values=values)
    event = program.run(Lookup.query, 10000, 43)  # 10000 threads, steps = 43
    totals = program.totals.read()
```

`run` starts threads 0 to count - 1 of a thread method, or of each of a list of them
(`program.run([Net.gives, Net.takes], 96)`), and returns when every one has ended. After
it `program.busy` is the share of the run each core worked, and `program.batch` how many
questions a batch method had together, on average. A state is an attribute: `read()` and
`write(array)` between two runs, shaped as its count and then its array's elements.

The first run loads the program, about half a second; it then stays on the cores, and a
later run costs one or two milliseconds beside its own time. Another program's run or
load, a new tensor and a write of a matrix unload it, and the next run loads it again.
Threads run on one card.

**Without a card** the same class runs on the host: `Lookup.on_host(...)` takes the
make's keywords without a session and gives a program with the same `run`, states and
errors. It is the C++ a core would run, for `ranks` ranks (default 8) in one process,
their messages in an order that `seed=` changes. It has no times of a card, no `busy` and
no `batch`. Building it takes g++ or clang++. A batch method's rows come from the same C++;
its products and tile functions are worked out by numpy, and what a card's compiler
refuses in them is refused here too. Matrices are kept in their formats, but numpy does not
round as the matrix unit does: small whole numbers come out as on a card; other values
differ, by 0.2 % of the answers' root mean square in two layers at HiFi4 and 0.9 % in four
with `bfp8_b` weights at HiFi2.

```python
program = Lookup.on_host(table=table, values=values)
program.run(Lookup.query, 10000, 43)
totals = program.totals.read()
```

| Keyword of the make | What it is |
|---|---|
| a state's name | its values; a home not given starts at 0 |
| a constant's name | its value for this program |
| `ranks` | how many cores the threads run on (default: every one but the two that count messages) |
| `place` | `{"totals": km.cyclic}`: where each index lives; `{"worth": range(110, 118)}`: the ranks a method's threads run on, or its questions go to (default: every one that no batch method was given) |
| `copies` | `{"table": 4}`: how many groups of cores each hold a `km.Copies` whole; the cores left over ask one group each |
| `live` | the messages alive at once over all cores (default 16384, at least 8 a core); any number of threads may be started: the others wait for theirs to end. Where a thread goes on after an `emit` or a `send`, a quarter of `live` moves threads and the rest is for their values |
| `frames` | the threads that may stand at a `wait` or an `ask` on one core at once (default 8) |
| `slots` | the values sent that may wait on one core for their threads, and threads for theirs (default 64) |
| `deadline` | seconds a run may take |

A moving thread runs on its core's pack CPU, compiled from its lines: a `go` to a core's
own index costs a test, one to another core a message of 64 to 256 bytes. Thread i starts
on rank i mod the ranks its method has, as soon as that rank may send, and
`km.ask(self.f[i], x)` runs f on rank i mod f's. Moving threads that work on tiles have
a report but are not lowered yet. A class has one batch method.

A thread at a `wait` or an `ask` keeps its state in a **frame** of its core's L1, with its
held objects, which are never copied; its core goes on with other threads. A thread that
waits, asks or holds an object starts when a frame is free. One that comes to a core by a
`go` and finds none goes round that core until an answer frees one, which costs time when
many come: give more `frames`. In a class with a `wait`, which may stand for ever, the run
ends instead and says so. More frames fill a core's
time ([self-play](../../examples/35_threads/README.md#measured): 38 % busy with one game
a core, 88 % with eight) and cost L1: every core sets aside `frames` times the largest
frame, a held object's fields included, whether it runs such a thread or not. A held
object may be as large as the L1 allows, about 1.2 MB with one frame and no other state
(1,240 KiB runs, 1,300 KiB is refused).

A value sent and the `wait` for it meet on the receiver's rank, whichever is there first;
values of one thread to another arrive in the order they were sent. One that overtakes
another goes round its receiver's rank until its turn, and that rank does not go idle
meanwhile. When every core is quiet and a thread has not ended, `run` raises and says who
waits for what:

```text
ProgramError: Net: the cores are quiet, and 1 of 18 threads have not ended; 1 wait for a
value nobody gave: thread 4 of takes, line 357, `km.wait(self.gives[i])`
```

What Python would raise ends the run with the same error at the same line, from the
core: an index out of range is an `IndexError`, a word divided by zero a
`ZeroDivisionError`.

```text
IndexError: lookup.py, line 41, `km.go(self.table[slot])`: index 16,384 of 16,384 elements
```

A thread's words and functions are Python's: arithmetic, comparisons, `and`, `or`, `not`,
`a if c else b`, `min`, `max`, `abs`, `int`, `float`, `len`, `math.sqrt`, `floor`, `exp`,
`log`, `sin` and `cos`, a word's `bit_count()` and `bit_length()`, and calls of Python
functions with typed parameters and a typed result (`def mix(x: km.u32) -> km.u32`).

**A word is 32 bits without a sign, and its arithmetic is mod 2^32**: `0 - x` is the
wrapped value, and `<`, `//`, `%` and `>>` take it as a number from 0 to 2^32 - 1. It is
the same word where Python runs the lines: the elements of `km.Words[n](...)`, the word
fields of an object made by `km.Held[T](...)` and `km.u32(x)` wrap, and so does what they
are combined with, so no line needs a mask. An int Python makes itself, a literal or
`range`'s, is Python's until it meets a word: `km.u32(0 - 1)` makes it one.

**A float is fp32, and each operation gives what numpy's `np.float32` gives, bit for
bit**: `+`, `-`, `*`, `/`, `//`, `%`, the comparisons, `min`, `max`, `abs`, `int`,
`float`, `math.sqrt` and `math.floor`. The compiler rearranges no line: `a * b + c` is
rounded twice and `x / 3.0` is a quotient. That has its price on Blackhole: a divide
takes about 62 cycles, a square root 59 and a product 2, so where the last bit does not
matter, write one reciprocal and products by it.
[Path tracing](../../examples/35_threads/README.md#path-tracing) with the scene on every
core takes 20.8 ms so, and took 14.6 ms with estimates that miss the last bit; exact, its
film is the host's word for word. Three things differ
([measured](../../experiments/core/pack_floats/README.md)):

- **Denormals, on Blackhole alone.** Its CPUs' `+`, `-` and `*` take a number under
  2^-126 as a zero and give a zero for one; so do `//`, `%` and a merge that adds, and
  a `/` by a power of two written in the line, which is a product. Any other `/` keeps
  them, and so do a Wormhole chip and the host.
- **`math.exp`, `log`, `sin` and `cos`** are the C library's fp32 functions: within one
  unit of the last place for `exp` and `log`, 1.3 for `sin` and `cos`, 2.5 where the
  angle is over 128. The host's library may give another last bit than the card's.
- **`int(x)` of an infinity or a NaN** is 0, where Python raises. Of a number past
  2^32, `int(x)` is its word mod 2^32. Both are the same on every chip and the host.

## Pinned threads of tiles

A class whose threads never `go` or `ask`, with a state of `km.Tiles` or a `km.Tensor`
argument, keeps every thread on its core from its start to its end: thread i of each
method on rank i mod the ranks. `place={"shadow": range(32, 64)}` gives a method ranks of
its own: thread i on the i-th of them, round and round. Its make and run are the ones above
([product.py](../../examples/35_threads/product.py),
[tile.py](../../examples/35_threads/tile.py)):

```python
program = Screen(session, ranks=12, rays=rays, paint=paint)
event = program.run([Screen.tile, Screen.shadow], 64)
picture = program.display.read()  # [64, 1, 32, 32]
```

Which lines such a thread runs, and whom it meets, follows from its index, its arguments
and the class's constants. So `run` goes through each thread's lines once on the host,
with Python's own numbers, tests and loops, and gives every core the list of its tile
work: mover A its reads and arrivals, compute its steps, mover B its sends and writes.

- A core runs its threads in turn, each until it stands at a `wait` nobody has answered;
  its values stay in L1 meanwhile. A value sent to a thread of the same core is not
  moved; one to another core is written into its own place there, then a word that says
  so. It leaves from where it was made, and its L1 is not used again in that run; when a
  core has no room for that, a copy leaves instead.
- `part += self.times(xb, wb)` adds a product of blocks, `part += value` a value; any
  other arithmetic, and `km.sqrt` and its like, is a tile function of the tiles it names.
- `km.Stream(x.tiles[r0:r1, c0:c1], block=n)` gives the tiles of a tensor argument: the
  columns of one row, or whole rows.
- A state is `km.Tiles`, kept in DRAM: float32, `read()` and `write()` as
  `[count, n, 32, 32]`. An `emit` stores.
- Values are float32 tiles, 4,096 B each. Threads whose values do not fit a core's L1 at
  once are refused with their bytes: run fewer at a time, or on more cores.

The program stays on the cores after a run, as above, and the next run with the same
threads, count and arguments starts at once; a state is read and written meanwhile.

While `run` records a class's threads (its first run with those arguments) the words of
`komorebi` have their meaning there, so no other host thread may make or run one then.

Refused before a core runs, by the thread and its line: a thread that would wait for a
value nobody gives (two that wait for each other, or a method that was not started), a
value nobody waits for, an index past its state (`IndexError`), and a test of a tile's
value:

```text
ProgramError: Net: 1 of 2 threads would wait for a value nobody gives: thread 0 of takes
stands at line 79, km.wait(self.gives[0]), a thread that was not started
```

## Regular threads

A thread that makes one tile of a tensor from sums of products of other tensors' tiles is
pinned and regular. What its cores share is read from the indices: a thread index that a
read does not name is a direction in which every thread reads the same value, so it is
read once and cast that way.

```python
class Product(km.Program):
    K = km.constant()  # tiles: w's rows
    x: km.Tensor
    w: km.Tensor
    y: km.Tensor

    def source(self, i, k):
        return i, k

    @km.thread
    def tile(self, i, j):
        total = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            total += self.x.tiles[self.source(i, k)] @ self.w.tiles[k, j]
        self.y.tiles[i, j] = total
```

An index is an expression of tiles, or a method of the class that returns (row, column).
A method with a `km.Row` parameter is asked for each **row** of the tile instead: it gets
the row's number and returns a row of the tensor and a tile column, or `km.outside` where
there is none, which reads as zeros. It may use Python's arithmetic, tests, loops, the
class's constants and its tuples. With that a convolution of any number of dimensions is
the same thread with another `source`
([same.py](../../examples/35_threads/same.py)):

```python
class Convolution(Product):
    DIMS = ()  # a dimension: output and input size, taps, stride, padding, dilation

    def source(self, row: km.Row, k):
        channels, tap = divmod(k, math.prod(taps for _, _, taps, *_ in self.DIMS))
        pixel, pitch = 0, 1
        for out, size, taps, stride, pad, dilation in reversed(self.DIMS):
            row, place = divmod(row, out)
            tap, step = divmod(tap, taps)
            at = place * stride + step * dilation - pad
            if not 0 <= at < size:
                return km.outside
            pixel, pitch = pixel + at * pitch, pitch * size
        return pixel, channels
```

`print(Convolution.report())` prints what was derived:

```text
Convolution.tile (same.py:32): pinned and regular, one thread a tile of y
  line 35   read  self.x.tiles[self.source(i, k)]  depends on i, k: one value for every j, read once and cast along j
  line 35   read  self.w.tiles[k, j]               depends on j, k: one value for every i, read once and cast along i
  line 35   sum   x @ w                            a core's threads run k together: a step is one product
  line 36   write self.y.tiles[i, j]               one thread a tile
```

```python
program = Product(session, K=32, x=x, w=w, y=y, fidelity="HiFi2")
event = program.run()
print(program.report())  # the same, and the plan: cores, a step, bytes a core
```

| Keyword of the make | What it is |
|---|---|
| a tensor's name | the tensor, of tiles |
| a constant's name | its value for this program |
| `cores` | (columns, rows), or the most cores the plan may take (default: the plan's choice) |
| `step` | the turns of the loop in one cast and one product (default: the plan's choice) |
| `fidelity` | the products' (default `"HiFi4"`) |
| `chain` | True: its command may stand in a chain |

A core holds a block of neighbouring threads and runs their loops together, `step` turns
at a time: one product of blocks. The cores of a line cast in turn, and each makes its
next block while the others cast
([casts in turns](broadcast.md#casts-in-turns)). A tile whose rows are not one tile of the
tensor is made of copied rows by the data-movement CPUs. The program is written as a class
of one handler; the report names its file. It stays on the cores after a run, as above.
For a chain of its commands load it yourself: `session.load(program.lowered)`, then
`program.handler(*program.arguments, cores=program.group)` is one.

### Several sums, and a function at the end

The loop may add to several sums, each a product of a tile that names i and one that names
j. After it, what is stored may be an expression of the sums, a tile function of them, and
tiles read there. A read of the same index expression, by two sums, is one read and one
cast.

```python
@km.tile_function
def gated(up, gate):
    return up * km.silu(gate)


class GatedProduct(km.Program):
    K = km.constant()
    x: km.Tensor
    a: km.Tensor
    b: km.Tensor
    y: km.Tensor

    @km.thread
    def tile(self, i, j):
        up = km.Held[km.fp32, 32, 32]()
        gate = km.Held[km.fp32, 32, 32]()
        for k in range(self.K):
            up += self.x.tiles[i, k] @ self.a.tiles[k, j]
            gate += self.x.tiles[i, k] @ self.b.tiles[k, j]
        self.y.tiles[i, j] = gated(up, gate)
```

A tile read after the loop goes by its indices too:

| Read after the loop | Who reads it |
|---|---|
| `self.r.tiles[i, j]` | the thread's own: its core reads it, a row of tiles at a time |
| `self.g.tiles[0, j]`, `self.g.tiles[i, 0]` | one for every i, or every j: read once, and cast as the last block of the line that way |
| `self.c.tiles[0, 0]` | one for every thread: the same, on the lines of the left tiles |

`.row()` and `.col()` take such a tile's first row or column for all of them. A residual
with a gate of one row:

```python
        self.y.tiles[i, j] = self.r.tiles[i, j] + total * self.g.tiles[0, j].row()
```

A thread may store several results, each once, a tile of each at `[i, j]`: they have one
shape, and each its own expression of at most 4 tiles. A sum or a read that several use is
made and cast once.

```python
        self.y.tiles[i, j] = gated(up, gate)
        self.z.tiles[i, j] = gate
```

The report names each read and who shares it, the sums and the end:

```text
GatedProduct.tile (gated.py:17): pinned and regular, one thread a tile of y
  line 21   read  self.x.tiles[i, k]  depends on i, k: one value for every j, read once and cast along j
  line 21   read  self.a.tiles[k, j]  depends on j, k: one value for every i, read once and cast along i
  line 22   read  self.b.tiles[k, j]  depends on j, k: one value for every i, read once and cast along i
  line 21   sum   x @ a               a core's threads run k together: a step is one product into up
  line 22   sum   x @ b               a core's threads run k together: a step is one product into gate
  line 23   end   gated(up, gate)     on each tile, once its sums are whole
  line 23   write self.y.tiles[i, j]  one thread a tile
```

The tensors that go one way (`a` and `b` here) are cast in one block, so they have one
format. The end takes at most 4 tiles.

### When the sums do not fit

The sums of a core's threads stay in its L1 until the loop ends, 4,096 B a tile and sum.
Where they do not fit, the plan makes the output in rounds by itself: a core runs the loop
for some of its threads, stores them and goes on with the next. The report says how many
(`4 rounds, 2 of i by 2 of j`). A round of other columns casts `x` again, one of other rows
`w`. A plan is refused only when one thread and one turn have no room, with the bytes.

### Tensors that end inside a tile

A tensor of any size lies in whole tiles, and what the last ones hold past its edge may be
anything. The loop counts the tiles begun, `K = -(-columns // 32)`, and the sum over k ends
where the tensors do: the last tile of the right side gets rows of zeros over its rest once
it is read, in the reading core's L1. The output's own last tiles hold anything past its
edge too.

The matrices of a batch, `[.., rows, columns]`, are each padded by themselves and lie one
after another: `tiles[i, k]` counts the rows of tiles of all of them, and i goes over
those of the output. One `w` for every matrix has no leading dims.

A read that would bring what lies past an edge into the output is refused with its sizes:
a last tile the loop leaves out, a tensor with fewer rows or columns than the output has
(one row or column for all is `.row()` or `.col()`), a reduction along a padded axis in the
end, a batch of which only the first matrix is reached. Rows picked by a function of the
index (`km.Row`) take one matrix, or a batch of matrices of whole tiles.

### What the plan chooses

`program.report()` ends with the plan and the times it expects. It takes the cores, the
block, the step and the rounds of the least estimated time: the longest of what goes on
side by side in the steps (products, casts, reads of the DRAM), then the first blocks' way
to the cores before them and the output's way out after them. The estimate's constants are
of one Blackhole card; over some 160 timed plans it is 12 % off on average, and the plan
it takes is mostly within 4 % of the best of those tried. The worst known are about 20 %
off: a strided convolution of 320 channels, 77 us with the plan's step of 6 and 65 with
`step=9`, and a residual held to four cores, 322 us for 264. `cores=` and `step=` say it
yourself; another step adds in another order, and may round a last bit
differently.

A row's sum (a norm) and what stays from one command to the next are not this form: write
them as a handler.

## What is refused

Each refusal names the line, the cause and what to write instead.

| Written | Said |
|---|---|
| a view read after a go | copy it before going, `row: km.Words[2] = ...` |
| an element set in an array that has another name in Python | copy it, `row = km.Words[2](self.table[slot])` |
| a line of a home's array set while a typed copy of it is still read | the same |
| a held object or tiles read after a go | finish with it first, or take out what is needed; or ask and stay |
| more than 252 B over a go | keep the large value in a home and go to it |
| a `send`, a `go`, then a `send` | send both from one core, or ask: the second may arrive first |
| a word made negative, `-x` or `x + -1` | `0 - x` for its wrapped value, `x - 1`, or a float |
| a float given to a word | `int(...)`, or make the word a `km.fp32` |
| `a or b` taken for a value | `a if a != 0 else b` |
| a home read where the thread does not stand | write the `km.go` before the line |
| a word inside a longer line or a test | write it on a line of its own |
| a regular thread's read that names both of its indices | leave one out; the left tile names the row's, the right one the column's |
| tensors of two formats cast one way | make them of one format |
| a loop that leaves out a tensor's last tile, `K = columns // 32` | the tiles begun, `-(-columns // 32)` |
| a tile whose rest past the tensor's edge would be a value of the output | a tensor as large as the output, or its first row or column for all, `.row()`, `.col()` |
| an end that is no expression of the sums, of tiles read after the loop and of tile functions | such an expression, or a handler |
| results of two shapes, or one stored twice | one shape, each stored once |
| its write that leaves an index out, or gives them in another order | write a tile a thread, `self.y.tiles[i, j]` |
| its loop's length different between threads | one bound, and `km.outside` where there is no tile |
| its read past the tensor (named with the thread and the turn) | `km.outside`, or the tensor's own bound |
| the rows of one tile taken from several tile columns | one column for all rows of a tile |
| a name read that a way through the lines does not set | give it a value first |
| a name of two types | write the type at its first line |
| a loop's name set in its body, or read after the loop | another name |
