# Self-play: Othello learned by playing itself

A player of 8 x 8 Othello that starts from the rules alone: a search tree guided by a
small network plays games against itself, the network learns from them, and the new
network plays the old one. On the card a game is a thread: its tree stays in its core's
L1, and a leaf is a question to another core.

What runs where today: the card plays, its search and its network both: whole games
against itself, from which a GPU trains the next network, or one move against a person.
The network it began with was trained on games the host played.

## Files

- `othello.py`: self-play, and the search for one move, as a thread program for the
  card.
- `match.py`: the card against the alpha-beta player, or another network.
- `web/`: a page to play against it: `server.py` and `page.html`.
- `game/othello.hpp`: the rules. A board is two 32-bit halves.
- `search/tree.hpp`: one game's tree in a fixed block.
  - `card.py`: a game on every core with a stand-in for the network.
  - `instructions.py`, `instructions.cpp`, `rv32.cpp`: what the search executes on the
    card's CPU, counted by a small RISC-V interpreter.
  - `stand_in.hpp`: the game those two play, answers drawn from the position's bits.
- `net/model.py`: the network in numpy, its weight tiles, the card's arithmetic.
- `reference/`:
  - `solver.hpp`: the exact end of a game, and the alpha-beta opponent.
  - `endgames.py`: the fixed set of solved endgames, made from a seed.
  - `plain.py`: the rules written plainly and slowly.
- `train/`:
  - `loop.py`: the loop with the card: it plays, a GPU learns, the weights go back.
  - `run.py`: the loop on the host alone.
  - `play.py`: many games at once, on the host.
  - `learn.py`: the network in torch.
  - `strength.py`: a saved network's report, on a GPU, in about a minute.
  - `games.cpp`, `native.py`: the host's games in C++ and their Python side.

## Try it

From the root of a clone, with Komorebi [installed from it](../../docs/install.md), g++
with OpenMP and, for steps 1 and 4, torch and an NVIDIA GPU. The C++ is built on first
use. The repository holds no trained network, so the first step makes one; the others
need only its file.

**1. A network,** on a GPU that no other process uses:

```
python projects/selfplay/train/run.py build/net --size large --gpu 0 --minutes 5
```

It prints a line of JSON a generation, a minute each on a free host and three on a busy
one, and writes `kept_000.npz` (untrained), `kept_001.npz`, ... as better ones come. In
the run shown here two generations fitted in the five minutes. That network already
beats the alpha-beta player of depth 2; an hour's is [much stronger](#trained). Below,
`kept_002.npz` stands for the last one you have.

**2. Play against it:**

```
python projects/selfplay/web/server.py build/net/kept_002.npz              # on the card
python projects/selfplay/web/server.py build/net/kept_002.npz --host-only  # without one
```

It prints `http://127.0.0.1:8765/ plays by the card`; open that address. You are black
and move first; the dots are your legal moves, and a click plays one. The answer comes
at once. On the right are the visits on every square, the result it expects, from -1 to
+1, and a tile a core: the move its trees prefer, or `net` where it holds the network.
Without a card the tiles are missing and a move takes about 2 s. A move that must be
passed is passed for you. Ctrl-C ends the server and frees the card.

**3. One match,** 400 games each against alpha-beta of depth 2, 4 and 6:

```
python projects/selfplay/match.py build/net/kept_002.npz
```

It takes about half a minute and prints a score for each, where 0.5 is even and 1 is
every game won. For the network of two generations:

```
alpha-beta of depth 2: 0.904 in 400 games
alpha-beta of depth 4: 0.629 in 400 games
alpha-beta of depth 6: 0.329 in 400 games
31,306 searches in 59 runs, 559 ms, 12.4 questions together; 301 searches cut short
the host's search finds the same move in 98.5 %
```

**4. One generation of the loop:** the card plays 20,000 games, the GPU learns from
them:

```
python projects/selfplay/train/loop.py build/loop build/net/kept_002.npz \
    --gpu 0 --generations 1
```

About half a minute. The card's line comes first, then the generation's line of JSON
with its losses and where the seconds went:

```
20,304 games of 59.9 moves in 27 runs by 94 cores and 24 with the network: 7.47 M
questions a second, 17.9 of 32 together; busy 46 % and 94 %; ...
{"generation": 1, "games": 20304, "positions": 1216531, ..., "seconds": {...}}
```

`build/loop/network_001.npz` is the new network: give it to the page, or to the match
with `--against build/net/kept_002.npz`.

What else to know:

- **The first run on a card compiles the kernels,** in about a minute; the later ones
  take them from the cache. `kmr prebuild --cards 0` in front of `othello.py` and its
  network, in place of `python`, compiles all of self-play's without a card, and most of
  what the page and the match use.
- **Two warnings are expected** when the program is loaded: the stack of `compute.cpp`
  under 256 B, and a cycle counted twice.
- **Komorebi and torch in two environments:** `loop.py` runs in torch's, and `--card
  /path/to/python` names the one with the card.
- `run.py` and `loop.py` stop when another process appears on their GPU. The same
  `loop.py` command with more `--generations` goes on after its last network.
- The page answers whoever reaches its address (`--host`), without a password.

The other scripts:

| command, after `python projects/selfplay/` | what it prints | needs |
| --- | --- | --- |
| `othello.py NET.npz` | one run of self-play: games, questions a second, how busy the cores are | a card |
| `match.py NET.npz --depths --against OTHER.npz` | its score against another network | a card |
| `train/strength.py NET.npz` | alpha-beta, solved endgames, the error of the card's arithmetic | a GPU |
| `search/card.py` | the search alone on 120 cores, its records compared with the host's | a card |
| `search/instructions.py 128 256 384` | what the search executes on the card's CPU | `TT_METAL_HOME` |

The tests are `tests/projects/test_selfplay.py`.

## The search

A simulation goes down from the root by PUCT, to a position the tree does not hold. The
network answers it with a value and 64 logits; the legal ones become priors, and the
value goes back up. `searching`, `select`, `expand`, `choose` and `advance` are the
whole interface:

```cpp
while (searching(tree, simulations)) {
    if (select(tree)) {                // false: the game ended there, already counted
        expand(tree, value, logits);   // the network's answer for leaf(tree)
    }
}
advance(tree, choose(tree, sample));   // the subtree of the move stays
```

- **Between `select` and `expand` the thread waits.** The question is `leaf(tree)`, 16
  bytes. The answer is 60 logits and the value before tanh; the centre's four squares
  are never moves.
- **Integers only.** Values have 14 fraction bits, priors 16. The compute CPUs have no
  floating point, and the host takes the same decisions bit for bit.
- **tanh is the search's own,** made of its e^-x: at most 0.0024 from the real one.
- **A node** is 24 bytes: position, visits, parent, first edge, edge count. **An edge**
  is 16 bytes: the sum of its values, visits, child, prior, move, and two terms kept
  ready so that choosing an edge divides nothing: the mean, and prior / (1 + visits).
- **A child's index is larger than its parent's,** so keeping a move's subtree is one
  pass over the nodes that slides them to the front of the block, with no second block.
- **A pass** is an edge with one way on; the network is never asked about it.
- **Self-play** mixes a quarter of Dirichlet(1) noise into the root's priors and draws
  the first 16 plies in proportion to visits.

## The network

128 inputs (the player to move's discs, then the other's), layers of ReLU, 96 outputs:
three tiles, of which 64 columns are logits and one is the value before tanh. All its
work is tile products; 32 positions are one tile row.

| size | hidden layers | tile products a batch | weights, bfloat16 | weights, bfp8_b | cycles a batch, HiFi2 |
| --- | --- | --- | --- | --- | --- |
| small | 256, 256 | 120 | 284 KB | 170 KB | 4,370 |
| medium | 512, 512 | 368 | 825 KB | 472 KB | 13,400 |
| large | 512, 512, 512 | 624 | 1,382 KB | 783 KB | 22,710 |

A batch is 32 positions. The cycles are 36.4 a product, measured in
[tile_cost](../../experiments/language/tile_cost/README.md) for blocks of 2 x 2 x 4
tiles: the products alone, without the inputs' unpacking, the biases, tanh and the
packs. Bias tiles are bfloat16 in every column.

On the card an answer is 61 columns of the last layer: the centre's four squares have no
logit, and with them it would not fit a message. The logits come times 256 and the value
times 512, the whole numbers the search takes (`model.for_card()`).

The policy is trained over the legal moves alone. Trained over all 64 squares, it spends
weights of 5 to 8 on pushing down squares that are never read; in bfp8_b, where 16
neighbours share an exponent, that changed the most likely move in 28 % of positions.

**The card takes the large network, in bfp8_b at HiFi2.** After 46 minutes of training
each, side by side, it scored 0.534 in 400 games against the medium one, both with 128
simulations (a standard error is about 0.025), for 1.7 times the products. The medium
one is the choice where L1 is short: 311 KB less.

The card's arithmetic, emulated, against float32: 4,000 random positions of 6 to 48
moves, the last kept networks of both sizes, by `strength.py`.

| size | weights | fidelity | value, RMS error | value, largest | logits, RMS | same most likely move |
| --- | --- | --- | --- | --- | --- | --- |
| large | bfloat16 | HiFi2 | 0.0038 | 0.021 | 0.011 | 99.3 % |
| large | bfloat16 | HiFi4 | 0.0021 | 0.016 | 0.005 | 99.4 % |
| large | bfp8_b | HiFi2 | 0.0104 | 0.084 | 0.025 | 97.4 % |
| large | bfp8_b | HiFi4 | 0.0100 | 0.088 | 0.023 | 97.5 % |
| medium | bfloat16 | HiFi2 | 0.0027 | 0.013 | 0.006 | 99.5 % |
| medium | bfloat16 | HiFi4 | 0.0016 | 0.012 | 0.003 | 99.6 % |
| medium | bfp8_b | HiFi2 | 0.0072 | 0.066 | 0.015 | 98.4 % |
| medium | bfp8_b | HiFi4 | 0.0068 | 0.067 | 0.013 | 98.5 % |

HiFi2 multiplies 7 of the 8 bits of the values between the layers, and all of the
weights; in bfp8_b the weights' own rounding is the larger error, so HiFi4 gains little.
The emulation has exact products and float32 sums; the matrix unit's own sums are not in
it.

## On the card

`othello.py` is the search again, in the language of [threads written
straight](../../docs/reference/thread-programs.md): the board, the moves, the tree as an
object the thread holds, a thread that plays one game and one that thinks about one
move. A leaf is `km.ask(self.evaluate[i], position)`. `evaluate` is a batch method: the
questions that reach one of its cores together are the rows of one matrix.

Given the same answers, its tree and `search/tree.hpp` have the same visits at every
move: 132 turns of 3 games, no noise at the root, the thread's class run in Python. On
the card the network's sums are added in another order, so whole games may part from the
host's: in 2,000 positions of the match the card's move is the host's in 99.2 %.

The answers of 4,000 positions, asked of the card, against the emulation of
`net/model.py` and against float32:

| | value, RMS | value, largest | legal logits, RMS | same most likely move |
| --- | --- | --- | --- | --- |
| card, emulation | 0.0007 | 0.010 | 0.002 | 100.0 % |
| card, float32 | 0.0094 | 0.074 | 0.025 | 98.2 % |
| emulation, float32 | 0.0094 | 0.074 | 0.025 | 98.2 % |

Whole games of self-play, 8 at once a searching core, 128 visits a root, 5,088 to 5,632
games a row (2026-12-25, AICLK 1,350 MHz):

| cores that search | with the network | questions a second | together, of 32 | busy, searching | busy, network |
| --- | --- | --- | --- | --- | --- |
| 106 | 12 | 4.26 M | 23.0 | 32 % | 96 % |
| 98 | 20 | 5.41 M | 15.6 | 42 % | 88 % |
| 94 | 24 | 5.57 M | 12.2 | 47 % | 90 % |
| 88 | 30 | 5.59 M | 9.0 | 48 % | 84 % |
| 78 | 40 | 5.26 M | 5.9 | 51 % | 82 % |

- **24 cores are the default.** From 20 to 40 the rate hardly changes: more cores with
  the network answer sooner, in smaller batches.
- **Full packets matter.** Before a batch method's packet was kept open while the core
  works, 12 cores answered 12.4 together and 3.10 M a second, 40 cores 3.2 and 3.43 M.

`card.py` plays games with `search/tree.hpp` itself, one on each of 120 cores, no
messages, a stand-in for the network: the slowest takes 17.0 ms, 3.2 us a question, all
of them the host's. What a question costs there, in instructions of the card's CPU (the
game of seed 1, 4,997 questions in 5,202 simulations, `instructions.py`): 1,312 down to
the leaf (`select`), 987 for the answer and the way back up (`expand`), 127 for the
moves played (`advance`). With the same stand-in, the thread form's lines took a third
more instructions: checks of indices, bits counted without the CPU's instructions for
it, copies.

**Against alpha-beta,** by `match.py`: 400 games a depth, both sides of 200 openings of
8 random moves, 128 simulations a move, no noise, the network of the training run below.
The host's column is `strength.py`'s, which has other openings and keeps the tree
between moves; a standard error is about 0.01.

| alpha-beta | the card | the host |
| --- | --- | --- |
| depth 2 | 0.996 | 0.989 |
| depth 4 | 0.978 | 0.973 |
| depth 6 | 0.953 | 0.960 |

**L1.** The block is 64 KiB: 416 nodes and 3,470 edges. In self-play with the trained
network:

| visits at the root | most nodes | most edges | moves cut short because the block was full |
| --- | --- | --- | --- |
| 128 | 157 | 1,792 | 0 |
| 256 | 299 | 3,431 | 1.6 % |
| 384 | 415 | 3,436 | 49 % |

So the block holds 256 simulations a move. Training and the card use 128, for which
`othello.py` holds 160 nodes and 1,760 edges in 32,044 bytes. Every core keeps room for
eight such trees and for the network's matrices, 763,904 bytes, whichever of the two it
uses; with 192 nodes and 2,256 edges the program was 66,208 bytes too large.

Up to 1.9 % of the searches stop a few visits early for want of that room. It costs
nothing that can be measured: on the host, the same network with the 64 KiB block scores
0.5009 against itself with the card's, in 8,192 games (a standard error is 0.0005).

## Playing against it

For one move every searching core searches the same position: `think`, 8 threads a core,
752 trees, each with its own noise at the root. Each sends its root's visits to one home
of 64 counts that adds them, and the most visited square is played. The page shows,
after each of its moves:

- the visits on every square, and the value its player expects;
- for every core, at its place in the program's grid, the move its own trees prefer, its
  simulations and the share of the time it was busy; or that it holds the network;
- how many positions the network answered together.

A person picks a colour and the simulations a tree, takes moves back, or watches it play
itself. In a trial through the page the network of `loop.py` won
three games of three against alpha-beta of depth 2: by 30 and 20 with 128 simulations a
tree, by 24 with 32. A move took 0.06 s, a third of it the run on the card.

## Checks

- **Perft** from the start, a pass a ply: 212,258,216 leaves at depth 11, and every
  depth before it, as OEIS [A124004](https://oeis.org/A124004). With the games that
  ended earlier added, as Aart Bik counts in [Perft for
  Reversi](https://aartbik.blogspot.com/2009/02/perft-for-reversi.html): 24,571,284 at
  depth 10 and 212,258,800 at depth 11, his numbers. The test goes to depth 10.
- **The plain rules** give the same legal moves and boards on random games.
- **The solver** agrees with a plain minimax on positions with 4 empties.
- **The search on solved endgames,** with a network that knows nothing (value 0, equal
  priors), 300 random positions a row; the number that keep the best result:

| empties | 200 simulations | 2,000 | 20,000 |
| --- | --- | --- | --- |
| 5 | 299 | 300 | 300 |
| 6 | 280 | 299 | 300 |
| 7 | 250 | 292 | 300 |

- **The card's compiler** (`-O3`, the card's instruction set): the interpreted game
  leaves the host's record: its questions, moves, final discs and a hash of every root's
  value sums. So does the card's own CPU, on 120 cores.

## Trained

One run of `run.py --size large --minutes 110` (2026-12-25): one V100 and 12 threads of
a host that other work shared. A generation is 8,192 games of 128 simulations a move,
then 2,000 steps of 4,096 rows drawn from the last 20 generations, then the matches;
about 50 s when the host is free, 12 of them self-play. A new network is kept when it
scores 0.55 in 400 games against the one that plays. 60 generations gave 29.5 million
positions and 15 kept networks, the last at generation 39.

Scores of the generation's new network over 400 games, 128 simulations a move, no noise;
pairs from one opening of 8 random moves, each side first once:

| generation | minutes | networks kept | alpha-beta, depth 2 | depth 4 | depth 6 | the untrained network |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1 | 0.705 | 0.305 | 0.095 | 0.990 |
| 2 | 2 | 2 | 0.911 | 0.644 | 0.349 | 0.998 |
| 3 | 3 | 3 | 0.971 | 0.847 | 0.639 | 1.000 |
| 5 | 4 | 5 | 0.990 | 0.935 | 0.807 | 1.000 |
| 10 | 10 | 8 | 0.988 | 0.974 | 0.883 | 1.000 |
| 14 | 13 | 10 | 0.990 | 0.964 | 0.926 | 1.000 |
| 20 | 23 | 11 | 0.990 | 0.980 | 0.929 | 0.998 |
| 27 | 34 | 13 | 0.992 | 0.989 | 0.930 | 1.000 |
| 39 | 67 | 15 | 0.995 | 0.975 | 0.950 | 0.998 |
| 50 | 84 | 15 | 0.990 | 0.959 | 0.943 | 0.995 |
| 60 | 110 | 15 | 0.989 | 0.969 | 0.946 | 0.998 |

After about generation 20 these opponents no longer tell the networks apart, and after
39 none beat the one that plays clearly. The alpha-beta player is plain: the squares'
usual worths and the number of moves, `reference/solver.hpp`.

The last kept networks, by `strength.py`: the large one of this run, and the medium one
of a run stopped after 46 minutes. The endgames are 2,048 solved positions with 8 to 14
empties, of which the player to move wins 51 %, draws 2 % and loses 46 %.

| | large, 67 minutes | medium, 46 minutes |
| --- | --- | --- |
| alpha-beta, depth 2 / 4 / 6 (400 other games each) | 0.989 / 0.973 / 0.960 | 0.990 / 0.975 / 0.935 |
| the search's move keeps the best result, in the 672 endgames where another loses it (won 93 %, drawn 7 %, lost none) | 93.3 % | 93.0 % |
| the value alone has the result's sign, draws left out | 89.9 % | 88.3 % |
| the value puts a won position above a lost one | 96.7 % | 96.0 % |

## The loop with the card

One generation of `loop.py`: the card plays 20,304 games in 27 runs of one loaded
program, a V100 takes 2,000 steps of 4,096 rows drawn from the last 20 generations, and
the card's next job has the new weights. No match decides whether a network is kept.

**What a game gives back.** A turn is a byte for the move played and one a legal move
for its visits, in the order of the squares. The host plays the moves again, which gives
the positions, and refuses a record that is no whole game or ends with other discs. That
is 548 bytes a game, and 685 the most seen. It leaves a core 64 bytes a message, to a
home in the cores' L1: 1 KiB of room a game, 6.5 KB a core for the 752 games of a run,
read after it.

The mean of three generations, 1.2 million positions each (2026-12-25):

| part | seconds |
| --- | --- |
| the card plays | 9.8 |
| reading the records | 0.05 |
| between the runs | 1.0 |
| opening the card, making the program with the new weights | 2.4 |
| writing the file, closing the card | 1.1 |
| playing the records again on the host | 0.5 |
| training | 6.2 |

So 966 games a second, not counting the wait for a card that others use; the card alone
plays 2,069. Weights written into a made program take 0.09 s, and its next run 0.5 s
more, because it is loaded again; here each generation is a process of its own.

**What it learned** in ten generations of 19,968 games from the large network of the run
above, by `match.py`, 1,200 games each: the tenth network scores 0.537 against the one
the loop began with (a standard error is 0.014). Against alpha-beta of
depth 6, from the same openings, the two score 0.956 and 0.955: that opponent no longer
tells them apart.
