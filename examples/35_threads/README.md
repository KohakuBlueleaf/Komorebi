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
| [same.py](same.py) | a matrix product, and a convolution of 1, 2 or 3 dimensions: one thread body, another `source` | one a tile of the output; what they share is cast |
| [wide.py](wide.py) | the same of a network of 512, 512, 512 with biases | one a question |
| [product.py](product.py) | a matrix product split over K | one a rank, their shares added up a tree |
| [tree.py](tree.py) | product.py beside a handler with `km.reduce(form="tree")` | the same |
| [tile.py](tile.py) | a renderer's tile in five steps | its planes stay, one wait for its shadow |
| [path.py](path.py) with [path_reference.py](path_reference.py) | plain path tracing in a grid of cells | one a path, one loop over its bounces |

The
[reference page](../../docs/reference/thread-programs.md) has the language.
To write a first one: [your first threads](../../docs/guides/first-threads.md).

```
python lookup.py                 # 10000 threads of 43 steps on every core, checked
python lookup.py --ranks 12 --repeat 5
python handlers.py --repeat 5    # example 14's threads, checked by its replay
python selfplay.py               # 944 games, with 1, 4 and 8 a core at once
python selfplay.py --network 8   # a position's worth by a network on the last 8 cores
python ask.py                    # example 37's questions, asked of 1, 4 and 16 cores
python wide.py                   # the same of a wide network on 12 cores
python same.py                   # small products and convolutions on 1, 12 and more cores
python same.py conv512 --cores all --report
python product.py --threads 1 12 118
python tree.py --ranks 1 12 118 --inner 118
python tile.py --ranks 1 12 64
python tile.py --ranks 2 12 64 --apart   # the shadows on cores of their own
python path.py --repeat 3 --png path.png # 128 x 128, 16 paths a pixel, checked
python path.py --group 1                 # the whole scene on every core
```

## Measured

One card, 2026-12-25, 10000 threads of 43 steps, every run exact; the median of 5 runs of
the `RUN` command, beside example 14's hand-written handlers on the same card
(`message_handlers.py --threads 10000 --steps 43 --repeat 5`, `--count` two more
than the ranks).

| Ranks | handlers.py | example 14 | lookup.py |
|---:|---:|---:|---:|
| 1 | 19.66 ms | 169.86 ms | 23.63 ms |
| 12 | 19.71 ms | 20.38 ms | 16.95 ms |
| 118 | 2.86 ms | 2.84 ms | 2.51 ms |

The row of one rank is no merit of the form: example 14 sends each of its 860,000 steps
as a message to its own core, about 0.2 us each, and a thread that goes to an index of
its own core sends none. On more ranks the thread takes as long as example 14's handlers,
though it also keeps its counts in L1 and checks its indices. At 12 ranks half of the
messages find no free slot and go through DRAM, one in ten at 118
([which programs meet the queue](../../docs/reference/dynamic.md#how-a-message-travels)).

`selfplay.py`: 8 games a core in all, 32 simulations a move, a position's worth four
random playouts at the core the game asks. The games end the same however many a core
holds at once, and the first ones (`--check 4`) as Python plays them.

| Games a core at once | 12 ranks, 96 games | cores busy | 118 ranks, 944 games | cores busy |
|---:|---:|---:|---:|---:|
| 1 | 36.7 ms | 49 % | 47.7 ms | 38 % |
| 4 | 20.7 ms | 86 % | 22.0 ms | 80 % |
| 8 | 18.5 ms | 93 % | 19.3 ms | 88 % |

With `--network`, a position's worth is a network's of two hidden layers of 128 (random
weights) on the last cores, which take the questions that have arrived, up to 32, as one
matrix. The games' answers are summed in their results, and the first 4 games equal
Python's with numpy for the network.

| Games a core at once | 110 cores play 880 games, 8 hold the network | questions together | 102 play 816, 16 hold it | questions together |
|---:|---:|---:|---:|---:|
| 1 | 93.2 ms | 5.4 | 77.4 ms | 2.6 |
| 4 | 47.8 ms | 23.6 | 31.0 ms | 9.8 |
| 8 | 42.2 ms | 30.7 | 23.1 ms | 21.4 |

The network's cores are busy 78 to 94 % of the run, the players 10 to 22 % beside 8 of
them and 12 to 41 % beside 16.

`ask.py` against [example 37](../37_message_batch), whose handlers are written by hand
(`network.py --servers 1 4 16 --window 32`), on 118 cores: a network of 128 inputs, one
hidden layer of 128 and 8 outputs, 32 questions out a core; example 37's the median of 3
runs. Every
answer of `ask.py` is exact. Its question is 4 words, a bit an input, spread into a row
where the network is; example 37 sends its 128 inputs as bfloat16, a body of 256 bytes.

| Cores with the network | ask.py, million questions a second | example 37 |
|---:|---:|---:|
| 1 | 1.50 | 1.76 |
| 4 | 5.87 | 6.51 |
| 16 | 21.04 | 20.12 |

`wide.py`: 128 inputs, three hidden layers of 512 with biases, 61 answers, weights in
bfp8_b at HiFi2 (0.76 MB of matrices on a core), on 12 cores, asked by 106: 7.66 million
questions a second, 31.4 together. With weights whose sums need no rounding all 620,736
answers are exact; with random ones the error against float64 is 1.3 % of the answers'
root mean square, most of it bfp8_b's own rounding of the weights (at HiFi4 it is 1.1 %,
and 5.83 million a second).

### Path tracing

`path.py`: matte balls in a grid of 16 x 16 x 16 cells, some of them glowing, under a
sky. A thread is a path: it goes to the cell its ray is in, meets the ball there or walks
to the next cell, scatters, up to 8 times, and gives its light to the film. How many
cores hold one copy of the scene together is the make's (`--group`), not the thread's.

```text
Paths.path (path.py:141): moving (km.go at line 152); 2 stops, 3 segments
  line 152  go   self.cells[cell]  travels      64 B  pixel 4, random 4, origin 12, way 12, carried 12, light 12, the loop's turn (line 148) 4, cell 4
  line 161  go   self.cells[cell]  travels      68 B  pixel 4, random 4, origin 12, way 12, carried 12, light 12, the loop's turn (line 148) 4, cell 4, far 4
  line 169  emit self.film[pixel]  gives        12 B  km.Floats[3]
```

One card, 2026-12-25, 262,144 paths of 31.6 cells, the median of 3 runs of
`python path.py --group G --repeat 3`:

| Cores a copy | Cores | ms | million paths a second | million cells a second | cores busy |
|---:|---:|---:|---:|---:|---:|
| 1 | 118 | 20.2 | 12.98 | 410 | 98 % |
| 2 | 118 | 27.1 | 9.66 | 305 | 78 % |
| 4 | 116 | 33.1 | 7.92 | 250 | 71 % |
| 8 | 112 | 39.6 | 6.61 | 209 | 70 % |
| 16 | 112 | 51.4 | 5.10 | 161 | 66 % |
| 118 | 118 | 220.3 | 1.19 | 38 | 17 % |

**Right** is judged against the same algorithm in numpy with the same random words, in
fp64. A ray that passes within rounding of an edge goes another way, so some paths end
elsewhere in any fp32 (by more than 1/256, a step of an 8-bit picture):

| | The card | Bound | Where the bound is from |
|---|---:|---:|---|
| paths that end elsewhere, of 16,384 | 512 | 592 | numpy's own fp32 has 467; 4 standard errors of the two counts' difference |
| the picture's error (rms) | 0.0072 | 0.0251 | such a path is at worst another path of its pixel: noise x sqrt(2 x their share) |
| the mean light's error, in its standard errors | 0.5 | 4 | |

The noise of the picture itself is 0.0933. One path a pixel gives the same film bit for
bit on every number of cores and every `--group`, and on the host (`Paths.on_host`).

Where a path's time goes, in us of a core (its wall time x cores / paths), by stamps taken
before a message was written in the page it leaves from, when these runs took 20.8, 44.7
and 267.2 ms:

| Cores a copy | 1 | 8 | 118 |
|---|---:|---:|---:|
| the thread's own lines (one core alone) | 8.7 | 8.7 | 8.7 |
| messages, on the thread's CPU | 0.4 | 4.8 | 11.6 |
| idle | 0.2 | 5.6 | 100.0 |
| together | 9.4 | 19.1 | 120.3 |
| goes that leave their core, a path | 0 | 7.5 | 18.4 |

The idle cores wait for one of each copy: every path begins in the eye's cell, and the
core that holds it is busy 99 to 100 % of the run. Six cores more than whole groups make
it worse (`--ranks 118`, 14 copies: 47.3 ms beside 44.7).

The thread's lines run on pack's CPU, by its own float instructions. It has none for a
division and a square root: about 2.7 of the 8.7 us are what it takes to round those as
numpy does, beyond an estimate good to a few units of the last place
([measured](../../experiments/core/pack_floats/README.md)). In software, as on a Wormhole
chip, a path's lines took 52.1 us of the same core.

### Threads that send and wait for tiles

One card, 2026-12-25, the median of 3 runs. `product.py`: 1 x 64 tiles by 64 x 7 (bfloat16,
HiFi4), a thread a rank, their shares added up a tree; the error against float64 is
1.7e-4 of the root mean square on every count.

| Threads | 1 | 2 | 12 | 32 | 118 |
|---|---:|---:|---:|---:|---:|
| us | 36.7 | 22.7 | 14.0 | 15.1 | 17.5 |

Past 12 threads a share is a few products and the tree is what takes the time: a level
is 7 float32 tiles sent (0.8 us), waited for, and added (0.7 us).

`tree.py`: the same with K 118 tiles, beside a handler that reduces the shares with
`km.reduce(form="tree")`; the median of 5 runs, both errors 1.7e-4.

| Ranks | 1 | 2 | 4 | 12 | 32 | 64 | 118 |
|---|---:|---:|---:|---:|---:|---:|---:|
| threads, us | 63.9 | 35.8 | 23.3 | 17.1 | 17.4 | 17.7 | 18.8 |
| `km.reduce`, us | 62.6 | 36.0 | 23.9 | 17.5 | 17.5 | 18.7 | 19.5 |

`tile.py`: 64 tiles of five steps, `tile` started before `shadow`, so that every tile
stands at its wait with its two planes in L1 while the core works on the others. The
largest error against float64 is 9.4e-8.

| Ranks | 1 | 12 | 64 |
|---|---:|---:|---:|
| us | 216.4 | 23.1 | 8.8 |

With `--apart` the shadows are on the last half of the ranks, and each of the 64 is sent
to its tile's core.

| Ranks | 2 | 12 | 64 | 118 |
|---|---:|---:|---:|---:|
| us | 179.7 | 34.0 | 10.8 | 11.3 |

### One body, products and convolutions

`same.py` on card 0, 2026-12-25: bfloat16 at HiFi2, each case on 1 core, on at most 12
and on the cores the plan takes; the median of 5 calls (12 for the large ones). Every
result is against float64; the error, 4e-3 of the root mean square, is the product's own
at this fidelity.

| Case | 1 core | at most 12 | the plan's |
|---|---:|---:|---:|
| product 256 x 128 x 96 | 13.7 us | 6.2 us (4 x 3) | 5.5 us (8 x 3) |
| product 70 x 64 x 33 | 6.3 us | 6.2 us (1 x 1) | 6.3 us (1 x 1) |
| conv1d 3, 64 to 96, 1000 | 86.1 us | 12.1 us (11 x 1) | 11.3 us (11 x 3) |
| conv1d 4, stride 2, dilation 5, 40 to 33, 333 | 60.1 us | 11.4 us (6 x 2) | 11.4 us (6 x 2) |
| conv2d 3 x 3, 96 to 64, 50 x 47 | 973.3 us | 76.3 us (6 x 2) | 45.0 us (11 x 2) |
| conv2d 1 x 1, 64 to 32, 8 x 24 | 7.7 us | 5.2 us (6 x 1) | 5.2 us (6 x 1) |
| conv2d 3 x 2, strides 2 and 3, 32 to 32, 30 x 17 | 29.3 us | 14.7 us (3 x 1) | 14.7 us (3 x 1) |
| conv3d 3 x 1 x 3, 32 to 64, 5 x 7 x 9 | 51.2 us | 15.3 us (5 x 2) | 10.9 us (10 x 2) |
| conv3d 3 x 3 x 3, strides 1, 2, 1, 64 to 64, 8 x 15 x 16 | 698.0 us | 72.5 us (6 x 2) | 39.6 us (11 x 2) |
| product 1024 x 1024 x 1024 | | 130.9 us (3 x 4) | 45.8 us (11 x 8) |
| conv2d 3 x 3, 320 to 320, 64 x 64 | | 551.2 us (6 x 2) | 97.1 us (12 x 10) |
| the same, stride 2 | | 411.0 us (3 x 4) | 69.1 us (11 x 10) |
| conv2d 3 x 3, 512 to 512, 64 x 64 | | 1,077 us (3 x 4) | 135.7 us (12 x 8) |

The 1024 cubed product beside the hand-written grid of
[grid_class.py](../../projects/dense/grid_class.py), in one hold of the card:

| Program | One call | A call in a chain of 32 |
|---|---:|---:|
| grid_class.py, 8 x 8 cores | 44.6 us | 40.9 us |
| the thread on 8 x 8 cores, step 4 | 43.2 us | 38.4 us |
| the thread, the plan's 11 x 8 cores, step 4 | 46.3 us | 37.2 us |

What limits the large convolutions, by stamps on each core (means over the cores, in runs
of 138.3 and 98.5 us):

| | conv 512, 12 x 8 cores | conv 320, 12 x 10 cores |
|---|---:|---:|
| until a core holds the first block of x | 31.8 us | 46.1 us |
| of it, the CPU's time in copies of rows | 16.7 us | 16.6 us |
| everything after it | 106.5 us, 15 blocks | 52.4 us, 8 blocks |
| products alone, by the plan's estimate | 89.2 us | 27.9 us |
| casts of x alone, by the plan's estimate | 88.5 us | 54.2 us |

Nothing is multiplied while a core reads the pages of its first block and copies their
rows, each page's as soon as it has landed. In conv 320 the reads themselves are slow to
leave, all cores asking at once. After the first block conv 512 is held by the products
and the cast of x alike, conv 320 by the cast. In a chain of 32 they take 126.0 us and
91.1 us a call. With a stride of 2 no two rows of a tile are neighbours in x, so each is a
copy of its own, and making x is what takes the time.
