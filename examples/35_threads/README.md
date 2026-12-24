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
| [same.py](same.py) | a matrix product, and a convolution of 1, 2 or 3 dimensions: one thread body, another `source` | one a tile of the output; what they share is cast |
| [product.py](product.py) | a matrix product split over K | one a rank, their shares added up a tree |
| [tile.py](tile.py) | a renderer's tile in five steps | its planes stay, one wait for its shadow |
| [path.py](path.py) | plain path tracing in a grid of cells | one a path, one loop over its bounces |

`path.py` prints its report; the others run on the cards. The
[reference page](../../docs/reference/thread-programs.md) has the language.

```
python lookup.py                 # 10000 threads of 43 steps on every core, checked
python lookup.py --ranks 12 --repeat 5
python handlers.py --repeat 5    # example 14's threads, checked by its replay
python selfplay.py               # 944 games, with 1, 4 and 8 a core at once
python same.py                   # small products and convolutions on 1, 12 and more cores
python same.py conv512 --cores all --report
python product.py --threads 1 12 118
python tile.py --ranks 1 12 64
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

### Threads that send and wait for tiles

Card 0, 2026-12-25, the median of 3 runs. `product.py`: 1 x 64 tiles by 64 x 7 (bfloat16,
HiFi4), a thread a rank, their shares added up a tree; the error against float64 is
1.7e-4 of the root mean square on every count.

| Threads | 1 | 2 | 12 | 32 | 118 |
|---|---:|---:|---:|---:|---:|
| us | 55.2 | 33.3 | 19.0 | 21.5 | 24.8 |

Past 12 threads a share is a few products and the tree is what takes the time: a level
is 7 float32 tiles packed, sent, unpacked and added.

`tile.py`: 64 tiles of five steps, `tile` started before `shadow`, so that every tile
stands at its wait with its two planes in L1 while the core works on the others. The
largest error against float64 is 9.4e-8.

| Ranks | 1 | 12 | 64 |
|---|---:|---:|---:|
| us | 328.6 | 34.6 | 10.9 |

### One body, products and convolutions

`same.py` on card 0, 2026-12-25: bfloat16 at HiFi2, each case on 1 core, on at most 12
and on the cores the plan takes; the median of 5 calls (12 for the large ones). Every
result is against float64; the error, 4e-3 of the root mean square, is the product's own
at this fidelity.

| Case | 1 core | at most 12 | the plan's |
|---|---:|---:|---:|
| product 256 x 128 x 96 | 13.7 us | 6.2 us (4 x 3) | 5.5 us (8 x 3) |
| product 70 x 64 x 33 | 6.3 us | 6.2 us (1 x 1) | 6.3 us (1 x 1) |
| conv1d 3, 64 to 96, 1000 | 95.7 us | 13.3 us (11 x 1) | 12.4 us (11 x 3) |
| conv1d 4, stride 2, dilation 5, 40 to 33, 333 | 83.5 us | 13.5 us (6 x 2) | 13.5 us (6 x 2) |
| conv2d 3 x 3, 96 to 64, 50 x 47 | 1,056 us | 101.3 us (6 x 2) | 58.6 us (11 x 2) |
| conv2d 1 x 1, 64 to 32, 8 x 24 | 7.7 us | 5.2 us (6 x 1) | 5.2 us (6 x 1) |
| conv2d 3 x 2, strides 2 and 3, 32 to 32, 30 x 17 | 40.3 us | 19.3 us (3 x 1) | 19.3 us (3 x 1) |
| conv3d 3 x 1 x 3, 32 to 64, 5 x 7 x 9 | 69.8 us | 19.6 us (5 x 2) | 13.5 us (10 x 2) |
| conv3d 3 x 3 x 3, strides 1, 2, 1, 64 to 64, 8 x 15 x 16 | 822.8 us | 96.1 us (6 x 2) | 46.9 us (11 x 2) |
| product 1024 x 1024 x 1024 | | 130.9 us (3 x 4) | 45.8 us (11 x 8) |
| conv2d 3 x 3, 320 to 320, 64 x 64 | | 566.6 us (6 x 2) | 110.3 us (12 x 10) |
| the same, stride 2 | | 569.6 us (3 x 4) | 89.7 us (11 x 10) |
| conv2d 3 x 3, 512 to 512, 64 x 64 | | 1,081 us (3 x 4) | 150.4 us (12 x 8) |

The 1024 cubed product beside the hand-written grid of
[grid_class.py](../../projects/dense/grid_class.py), in one hold of the card:

| Program | One call | A call in a chain of 32 |
|---|---:|---:|
| grid_class.py, 8 x 8 cores | 44.6 us | 40.9 us |
| the thread on 8 x 8 cores, step 4 | 43.2 us | 38.4 us |
| the thread, the plan's 11 x 8 cores, step 4 | 46.3 us | 37.2 us |

What limits the large convolutions, by an account kept in the casts' loop on each core
(means over the cores, in runs of 153.0 and 111.8 us):

| | conv 512, 12 x 8 cores | conv 320, 12 x 10 cores |
|---|---:|---:|
| until a core holds the first block of x | 46.0 us | 58.5 us |
| the other blocks of x | 92.9 us, 15 blocks | 42.2 us, 8 blocks |
| the last products, the output packed and written | 14.1 us | 11.1 us |
| products alone, by the plan's estimate | 89.2 us | 27.9 us |
| casts of x alone, by the plan's estimate | 88.5 us | 54.2 us |

The first block is the largest loss: nothing is multiplied while a core reads pages and
copies the rows of its first block. After it conv 512 is held by the products and the
cast of x alike, conv 320 by the cast. In a chain of 32 they take 135.8 us and 101.8 us a
call. With a stride of 2 no two rows of a tile are neighbours in x, so each is a copy of
its own, and making x is what takes the time.
