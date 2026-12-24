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

## Where state lives

The class declares its state; an index says which part of it.

| Annotation | How it lives |
|---|---|
| `km.Home[T, n]` | one owner an index, read and written only there |
| `km.Copies[T, n]` | read only, on one core or several; a go takes a holder, itself first |
| `km.Everywhere[T, n]` | read only, on every core |
| `km.Copies[km.bf16, rows, columns]` | a matrix, read only, on the cores of the batch method that reads it |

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
| `y = f(g(x, self.w))` | g a product (`return a @ w`), f any [tile functions](classes.md) of one matrix |
| `return y` | row i is question i's answer: as many columns as the answer has floats |

Shapes are numpy's, and a wrong one is refused with both numbers. What a product reads is
kept in bfloat16: rows and weights rounded half to even, a matrix between two lines half
away from zero; the answers are float32. The matrix unit adds terms of one size exactly;
terms of different sizes lose low bits (the largest error of a random network of two
layers is 2 in 10,000 of its largest answer). A product gives at most 256 columns.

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

| Keyword of the make | What it is |
|---|---|
| a state's name | its values; a home not given starts at 0 |
| a constant's name | its value for this program |
| `ranks` | how many cores the threads run on (default: every one but the two that count messages) |
| `place` | `{"totals": km.cyclic}`: where each index lives; `{"worth": range(110, 118)}`: the ranks a method's threads run on, or its questions go to (default: every one that no batch method was given) |
| `copies` | `{"table": 4}`: how many groups of cores each hold a `km.Copies` whole |
| `live` | the messages alive at once over all cores (default 16384, at least 8 a core) |
| `frames` | the threads that may stand at a `wait` or an `ask` on one core at once (default 8) |
| `slots` | the values sent that may wait on one core for their threads, and threads for theirs (default 64) |
| `deadline` | seconds a run may take |

A moving thread runs on its core's pack CPU, compiled from its lines: a `go` to a core's
own index costs a test, one to another core a message of 64 to 256 bytes. Thread i starts
on rank i mod the ranks its method has, as soon as that rank may send, and
`km.ask(self.f[i], x)` runs f on rank i mod f's. Threads that work on tiles have a report
but are not lowered yet. A class has one batch method.

A thread at a `wait` or an `ask` keeps its state in a **frame** of its core's L1, with its
held objects, which are never copied; its core goes on with other threads. A thread that
waits, asks or holds an object starts when a frame is free; one that comes to a core by a
`go` and waits there must find one, or the run ends saying so. More frames fill a core's
time ([self-play](../../examples/35_threads/README.md#measured): 42 % busy with one game
a core, 84 % with eight) and cost L1.

A value sent and the `wait` for it meet on the receiver's rank, whichever is there first;
values of one thread to another arrive in the order they were sent. When every core is
quiet and a thread has not ended, `run` raises and says who waits for what:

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
`log`, `sin` and `cos`, and calls of Python functions with typed parameters and a typed
result (`def mix(x: km.u32) -> km.u32`).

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
| a name read that a way through the lines does not set | give it a value first |
| a name of two types | write the type at its first line |
| a loop's name set in its body, or read after the loop | another name |
