# 35 threads

Programs written as threads: one piece of work, straight, in five words
(`km.go`, `km.emit`, `km.send`, `km.wait`, `km.ask`). The compiler cuts a thread where it
must meet another core; `report()` prints each cut: the line, the word, where to, what
travels or stays there and its bytes.

| Program | The work | Its threads |
|---|---|---|
| [lookup.py](lookup.py) | keys followed through a table spread over the cores | go to a key's slot, to a value, and on |
| [handlers.py](handlers.py) | example 14 itself: its three handlers as one thread | go to a key's rank, to its value's, and on |
| [selfplay.py](selfplay.py) with [connect.py](connect.py) | connect four against itself | a game keeps its tree and asks what a position is worth |
| [ask.py](ask.py) | example 37's pool: a network on a few cores | one a question, answered up to 32 together |
| [product.py](product.py) | a matrix product split over K | one a rank, their shares added up a tree |
| [tile.py](tile.py) | a renderer's tile in five steps | its planes stay, one wait for its shadow |
| [path.py](path.py) | plain path tracing in a grid of cells | one a path, one loop over its bounces |

`lookup.py`, `handlers.py`, `selfplay.py` and `ask.py` run on the cards; the others print
their report. The [reference page](../../docs/reference/thread-programs.md) has the language.

```
python lookup.py                 # 10000 threads of 43 steps on every core, checked
python lookup.py --ranks 12 --repeat 5
python handlers.py --repeat 5    # example 14's threads, checked by its replay
python selfplay.py               # 944 games, with 1, 4 and 8 a core at once
python selfplay.py --network 8   # a position's worth by a network on the last 8 cores
python ask.py                    # example 37's questions, asked of 1, 4 and 16 cores
```

## Measured

Card 0, 2026-12-25, 10000 threads of 43 steps, every run exact; the median of 5 runs of
the `RUN` command, beside example 14's hand-written handlers on the same card
(`message_handlers.py --threads 10000 --steps 43 --repeat 5`, `--count` two more
than the ranks).

| Ranks | handlers.py | example 14 | lookup.py |
|---:|---:|---:|---:|
| 1 | 16.52 ms | 235.62 ms | 21.81 ms |
| 12 | 26.89 ms | 23.36 ms | 23.56 ms |
| 118 | 11.11 ms | 11.12 ms | 6.23 ms |

The row of one rank is no merit of the form: example 14 sends each of its 860,000 steps
as a message to its own core, about 0.27 us each, and a thread that goes to an index of
its own core sends none. At 12 ranks the cores' work is the limit, and the thread takes
15 % longer because it also keeps its counts in L1 and checks its indices.

`selfplay.py`: 8 games a core in all, 32 simulations a move, a position's worth four
random playouts at the core the game asks. The games end the same however many a core
holds at once, and the first 64 as Python plays them.

| Games a core at once | 12 ranks, 96 games | cores busy | 118 ranks, 944 games | cores busy |
|---:|---:|---:|---:|---:|
| 1 | 63.3 ms | 47 % | 70.5 ms | 42 % |
| 4 | 34.2 ms | 86 % | 36.5 ms | 80 % |
| 8 | 30.9 ms | 94 % | 34.2 ms | 84 % |

With `--network`, a position's worth is a network's of two hidden layers of 128 (random
weights) on the last cores, which take the questions that have arrived, up to 32, as one
matrix. The games' answers are summed in their results, and the first 64 games equal
Python's with numpy for the network.

| Games a core at once | 110 cores play 880 games, 8 hold the network | questions together | 102 play 816, 16 hold it | questions together |
|---:|---:|---:|---:|---:|
| 1 | 202.1 ms | 2.9 | 164.4 ms | 1.5 |
| 4 | 99.3 ms | 10.7 | 66.3 ms | 5.0 |
| 8 | 86.9 ms | 16.6 | 48.2 ms | 9.6 |

The network's cores are the limit, busy 92 to 98 % of the run; the players are busy 10 to
45 %.

`ask.py` against [example 37](../37_message_batch), whose handlers are written by hand
(`network.py --servers 1 4 16 --window 32`), on 118 cores: a network of 128 inputs, one
hidden layer of 128 and 8 outputs, 32 questions out a core, the median of 3 runs. Every
answer of `ask.py` is exact. Its question is 4 words, a bit an input, spread into a row
where the network is; example 37 sends its 128 inputs as bfloat16.

| Cores with the network | ask.py, million questions a second | example 37 |
|---:|---:|---:|
| 1 | 0.71 | 0.78 |
| 4 | 2.78 | 2.99 |
| 16 | 10.26 | 10.14 |
