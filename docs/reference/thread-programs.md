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
| `km.Words[n]`, `km.Floats[n]` | n of them, made by `km.Words[2](a, b)`, read and set by index |
| `km.Held[T]` | an object of a class of annotated fields; it stays in the L1 of the core that made it |
| `km.Tiles[n]` | n float32 tiles of a core's L1 |

A name takes the type its first line gives it, or the one written: `row: km.fp32 = ...`.

**A thread's lines mean what they mean in Python, or are refused.** An element that is a
word or a float is a value: `old = self.left[i]` reads it there, and `old` keeps it
whatever happens to the place. An element that is an array or tiles is, taken by a name, a
**view**: `row = self.slots[slot]` is the place itself, and `row[1] += 1` changes it. With
the type written, `row: km.Words[2] = self.slots[slot]`, it is copied. Two names of one
array (`b = a`, or such a copy and its place) are allowed as long as no line sets an
element of one while the other could show it; `b = km.Words[2](a)` makes a second array.

While a thread stands at a `wait` or an `ask`, other threads of the core may change the
place of a view, which is read again after it; the report says so on that line:

```python
row = self.slots[slot]
worth: km.fp32 = km.ask(self.worth[slot], row)
total = row[VALUE]  # as it is now, not as it was before the ask
```

```text
  line 22   ask  self.worth[slot]  stays         8 B  i 4, row 4 (a view: self.slots[slot] is read again after)
```

## The cut

A stop is a `go`, a `wait` or an `ask`. What later lines still read is the thread's state
there, and only that: over a `go` it travels, over a `wait` or an `ask` it stays in the
core, which takes other work meanwhile. A loop's turn is state too.

`print(Lookup.report())`:

```text
Lookup.query (lookup.py:31): moving (km.go at line 36); 3 stops, 4 segments
  line 36   go   self.slots[slot]     travels      24 B  steps 4, thread 4, key 4, ...
  line 39   go   self.slots[slot]     travels      24 B  steps 4, thread 4, key 4, ...
  line 41   go   self.values[number]  travels      20 B  steps 4, thread 4, total 4, ...
  line 44   emit self.totals[thread]  gives         4 B  km.u32
```

A thread is **pinned** when it has no `go` and no `ask`, and its sends and waits name
threads of its own method by its index, constants and loops: one thread a rank, thread j
on rank j. Every other thread is **moving**; the report says which line makes it so.

## What is refused

Each refusal names the line, the cause and what to write instead.

| Written | Said |
|---|---|
| a view read after a go | copy it before going, `row: km.Words[2] = ...` |
| an element set in an array that has another name in Python | copy it, `row = km.Words[2](self.slots[slot])` |
| a line of a home's array set while a typed copy of it is still read | the same |
| a held object or tiles read after a go | finish with it first, or take out what is needed; or ask and stay |
| more than 4,096 B over a go | keep the large value in a home and go to it |
| a home read where the thread does not stand | write the `km.go` before the line |
| a word inside a longer line or a test | write it on a line of its own |
| a name read that a way through the lines does not set | give it a value first |
| a name of two types | write the type at its first line |
| a loop's name set in its body, or read after the loop | another name |
