# 35 threads

Five programs written as threads: one piece of work, straight, in five words
(`km.go`, `km.emit`, `km.send`, `km.wait`, `km.ask`). The compiler cuts a thread where it
must meet another core; `report()` prints each cut: the line, the word, where to, what
travels or stays there and its bytes.

| Program | The work | Its threads |
|---|---|---|
| [lookup.py](lookup.py) | keys followed through a table spread over the cores | go to a key's slot, to a value, and on |
| [handlers.py](handlers.py) | example 14 itself: its three handlers as one thread | go to a key's rank, to its value's, and on |
| [selfplay.py](selfplay.py) with [connect.py](connect.py) | connect four against itself | a game keeps its tree and asks what a position is worth |
| [product.py](product.py) | a matrix product split over K | one a rank, their shares added up a tree |
| [tile.py](tile.py) | a renderer's tile in five steps | its planes stay, one wait for its shadow |
| [path.py](path.py) | plain path tracing in a grid of cells | one a path, one loop over its bounces |

`lookup.py`, `handlers.py` and `selfplay.py` run on the cards; the others print their
report. The
[reference page](../../docs/reference/thread-programs.md) has the language.

```
python lookup.py                 # 10000 threads of 43 steps on every core, checked
python lookup.py --ranks 12 --repeat 5
python handlers.py --repeat 5    # example 14's threads, checked by its replay
python selfplay.py               # 944 games, with 1, 4 and 8 a core at once
```

## Measured

Card 0, 2026-12-25, 10000 threads of 43 steps, every run exact; the median of 5 runs of
the `RUN` command, beside example 14's hand-written handlers in the same session of the
card (`message_handlers.py --threads 10000 --steps 43 --repeat 5`, `--count` two more
than the ranks).

| Ranks | handlers.py | example 14 | lookup.py |
|---:|---:|---:|---:|
| 1 | 17.62 ms | 235.40 ms | 21.89 ms |
| 12 | 26.55 ms | 23.36 ms | 22.77 ms |
| 118 | 11.15 ms | 11.14 ms | 6.21 ms |

A thread that goes to an index of its own core sends no message, which is all of the
difference at one rank. At 12 ranks the cores' work is the limit: the straight thread
also keeps its counts in L1 and checks its indices.

`selfplay.py`: 8 games a core in all, 32 simulations a move, a position's worth four
random playouts at the core the game asks. The games end the same however many a core
holds at once, and the first 64 as Python plays them.

| Games a core at once | 12 ranks, 96 games | cores busy | 118 ranks, 944 games | cores busy |
|---:|---:|---:|---:|---:|
| 1 | 63.2 ms | 47 % | 70.4 ms | 42 % |
| 4 | 34.1 ms | 86 % | 36.1 ms | 81 % |
| 8 | 30.6 ms | 94 % | 34.1 ms | 84 % |
