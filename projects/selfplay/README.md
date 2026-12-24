# Self-play: Othello learned by playing itself

A player of 8 x 8 Othello that starts from the rules alone: a search tree guided by a
small network plays games against itself, the network learns from them, and the new
network plays the old one. It is made to run on the card with one thread a game: the
tree stays in its core's L1, and a leaf is a question to the cores that hold the network,
which evaluate 32 positions at once. This folder is everything but that program: the
rules and the search in C++ headers that build for the card's CPUs and for the host, the
network as products on 32 x 32 tiles, the references that judge them, and the training
loop, whose self-play runs on the host's cores and a GPU.

Nothing here has run on a card yet. The search is built for it on the mock card and
interpreted instruction by instruction; the times on the card below are estimates and
say so.

## Files

- `game/othello.hpp`: the rules. A board is two 32-bit halves.
- `search/tree.hpp`: one game's tree in a fixed block.
  - `card.py`: a game on every core with a stand-in for the network.
  - `instructions.py`, `instructions.cpp`, `rv32.cpp`: what the search executes on the
    card's CPU, counted by a small RISC-V interpreter.
  - `stand_in.hpp`: the game those two play.
- `net/model.py`: the network in numpy, its weight tiles, the card's arithmetic.
- `reference/`:
  - `solver.hpp`: the exact end of a game, and the alpha-beta opponent.
  - `endgames.py`: the fixed set of solved endgames, made from a seed.
  - `plain.py`: the rules written plainly and slowly.
- `train/`:
  - `run.py`: the loop.
  - `play.py`: many games at once; `selfplay()` is the function the card's program
    replaces.
  - `learn.py`: the network in torch.
  - `strength.py`: a saved network's report, on a GPU, in about a minute.
  - `games.cpp`, `native.py`: the host's games in C++ and their Python side.

## Running it

```
python projects/selfplay/train/run.py <out> --size large --gpu 0 --minutes 110
python projects/selfplay/train/strength.py <out>/kept_015.npz
python projects/selfplay/search/instructions.py 128 256 384
python projects/selfplay/search/card.py
```

- `run.py` needs torch and a GPU that no other process uses; it stops when one appears.
  It writes a network each time one is kept, and a line a generation to `log.jsonl`.
- `instructions.py` needs the card's compiler (`TT_METAL_HOME`), no card.
- `card.py` needs a card, or `kmr prebuild --cards 0` in front of it to build alone.
- The C++ is built on first use by g++ with OpenMP into `build/`.
- The tests are `tests/projects/test_selfplay.py`.

## The search

A simulation goes down from the root by PUCT, to a position the tree does not hold. The
network answers it with a value and 64 logits; the legal ones become priors, and the
value goes back up. `searching`, `select`, `expand`, `choose` and `advance` are the whole
interface:

```cpp
while (searching(tree, simulations)) {
    if (select(tree)) {                // false: the game ended there, already counted
        expand(tree, value, logits);   // the network's answer for leaf(tree)
    }
}
advance(tree, choose(tree, sample));   // the subtree of the move stays
```

- **Between `select` and `expand` the thread waits.** The question is `leaf(tree)`, 16
  bytes. The answer is 65 bfloat16 values, 130 bytes.
- **Integers only.** Values have 14 fraction bits, priors 16. The compute CPUs have no
  floating point, and the host takes the same decisions bit for bit.
- **A node** is 24 bytes: position, visits, parent, first edge, edge count. **An edge** is
  16 bytes: the sum of its values, visits, child, prior, move, and two terms kept ready so
  that choosing an edge divides nothing: the mean, and prior / (1 + visits).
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
[tile_cost](../../experiments/language/tile_cost/README.md) for blocks of 2 x 2 x 4 tiles:
the products alone, without the inputs' unpacking, the biases, tanh and the packs. Bias
tiles are bfloat16 in every column.

The policy is trained over the legal moves alone. Trained over all 64 squares, it spends
weights of 5 to 8 on pushing down squares that are never read; in bfp8_b, where 16
neighbours share an exponent, that changed the most likely move in 28 % of positions.

**The card takes the large network, in bfp8_b at HiFi2.** After 46 minutes of training
each, side by side, it scored 0.534 in 400 games against the medium one, both with 128
simulations (a standard error is about 0.025). It costs 1.7 times the products, but
those are a sixth of the card's work beside the search (below), and in bfp8_b it leaves
room for eight trees of 40 KiB. The medium one is the choice where L1 is short: 311 KB
less.

The card's arithmetic, emulated, against float32: 4,000 random positions of 6 to 48
moves, the last kept networks of both sizes, by `strength.py`.

| size | weights | fidelity | value, RMS error | value, largest | logits, RMS | same most likely move |
| --- | --- | --- | --- | --- | --- | --- |
| large | bfloat16 | HiFi2 | 0.0047 | 0.027 | 0.014 | 99.1 % |
| large | bfloat16 | HiFi4 | 0.0021 | 0.016 | 0.005 | 99.4 % |
| large | bfp8_b | HiFi2 or HiFi4 | 0.0100 | 0.088 | 0.023 | 97.5 % |
| medium | bfloat16 | HiFi2 | 0.0038 | 0.020 | 0.008 | 99.4 % |
| medium | bfloat16 | HiFi4 | 0.0016 | 0.012 | 0.003 | 99.6 % |
| medium | bfp8_b | HiFi2 or HiFi4 | 0.0068 | 0.067 | 0.013 | 98.5 % |

A bfp8_b weight has 7 bits, all of which HiFi2 multiplies, so HiFi4 changes nothing. The
emulation has exact products and float32 sums; the matrix unit's own sums are not in it.

## What one core would play

**All of this is an estimate; no core has played a game.** What is counted, by
`instructions.py`, is one game of 60 moves with 128 visits at every root, built by the
card's compiler. It is 5,380 simulations, because a kept subtree brings its visits along,
and 5,078 questions. Their leaves lie 3.4 moves deep on average. A simulation costs:

| part | instructions | loads from L1 | divisions |
| --- | --- | --- | --- |
| `select` | 1,258 | 97 | 0.5 |
| `expand`, with the way back up | 898 | 38 | 7.4 |
| `advance`, spread over the simulations | 118 | 32 | 0.2 |
| all | 2,274 | 167 | 8.1 |

`legal_moves` alone is 330 instructions, and `select` calls it once or twice.

- **A simulation: 3.1 us.** One cycle an instruction, 11 a load from L1 ([measured for a
  dependent one](../../experiments/programs/raster_passes/README.md)) and 36 a division
  (assumed) make 4,230 cycles at 1.35 GHz.
- **A core: about 320,000 simulations, or 59 games, a second,** when an answer is always
  there in time. Messages are not in it.
- **The network: 16.8 us for 32 positions of the large size,** products alone, so 0.53 us
  an answer. One core with the network then serves about six that search: some 103
  searching and 17 answering on 120 cores, at most 33 million simulations a second.
- **Messages come next.** That is over 60 million messages a second, and [example
  14](../../examples/14_message_handlers/README.md) moves 94 million of 64 bytes at its
  best; an answer is 130 bytes.
- **Games a core.** While one game waits, the others search. Eight games cover a wait of
  seven simulations, 22 us, little more than the large network's own time: eight is the
  least to plan for, not the most.

**L1.** The block is 64 KiB: 416 nodes and 3,470 edges. In self-play with the trained
network:

| visits at the root | most nodes | most edges | moves cut short because the block was full |
| --- | --- | --- | --- |
| 128 | 157 | 1,792 | 0 |
| 256 | 299 | 3,431 | 1.6 % |
| 384 | 415 | 3,436 | 49 % |

So the block holds 256 simulations a move, and training uses 128, for which 40 KiB would
do (`TreeOf<192, 2256>`). Eight trees of 64 KiB and the large network in bfp8_b are
1,307,648 of the about 1,350,000 bytes a program has: they fit on one core only with 40
KiB blocks (1,109,000 bytes) once messages and tiles need room too. In bfloat16 the
large network does not fit beside any tree.

## Checks

- **Perft** from the start, a pass a ply: 212,258,216 leaves at depth 11, and every depth
  before it, as OEIS [A124004](https://oeis.org/A124004). With the games that ended
  earlier added, as Aart Bik counts in [Perft for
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

- **The card's compiler** (`-O3`, the card's instruction set): the interpreted game leaves
  the host's record: its simulations, moves, final discs and a hash of every root's value
  sums.

## Trained

One run of `run.py --size large --minutes 110` (2026-12-25): one V100 and 12 threads of a
host that other work shared. A generation is 8,192 games of 128 simulations a move, then
2,000 steps of 4,096 rows drawn from the last 20 generations, then the matches; about 50 s
when the host is free, 12 of them self-play. A new network is kept when it scores 0.55 in
400 games against the one that plays. 60 generations gave 29.5 million positions and 15
kept networks, the last at generation 39.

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

After about generation 20 these opponents no longer tell the networks apart, and after 39
none beat the one that plays clearly. The alpha-beta player is plain: the squares' usual
worths and the number of moves, `reference/solver.hpp`.

The last kept networks, by `strength.py`: the large one of this run, and the medium one
of a run stopped after 46 minutes. The endgames are 2,048 solved positions with 8 to 14
empties, of which the player to move wins 51 %, draws 2 % and loses 46 %.

| | large, 67 minutes | medium, 46 minutes |
| --- | --- | --- |
| alpha-beta, depth 2 / 4 / 6 (400 other games each) | 0.989 / 0.975 / 0.963 | 0.990 / 0.975 / 0.935 |
| the search's move keeps the best result, in the 672 endgames where another loses it | 93.3 % | 93.0 % |
| the value alone has the result's sign, draws left out | 89.9 % | 88.3 % |
| the value puts a won position above a lost one | 96.7 % | 96.0 % |
