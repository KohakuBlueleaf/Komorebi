# Drawn tile expressions

Question: does a tile function give what its line gives in numpy, whatever sums,
differences, products, negations and constants it is made of?

`drawn_tiles.py` draws expressions of one to five operations over three float32 tensors
and ten constants, writes them as tile functions (25 a program, a handler each), runs
each on one core over four tiles and compares every element with numpy. The inputs are
integers of -7 to 7, so each right answer is exact in float32 and the comparison is
equality; a NaN counts as wrong. Most expressions are short: a function of one operation
over two tiles is the one the tile compiler runs under a load macro.

```
python -m komorebi.cli prebuild drawn_tiles.py --count 400   # no card, minutes at the first build
python drawn_tiles.py --count 400                            # one card
python drawn_tiles.py --count 400 --seed 1                   # other expressions
```

It prints each wrong expression with one element of it, and exits with 1 when there is
one. It is run by hand before a release and after a change of `komorebi.dsl.tile`; it is
not part of the test suite. In a prebuild its answers are the mock card's and mean
nothing.

| Tile compiler | Wrong of 400, seed 0 |
|---|---:|
| as it is | 0 |
| with a load macro's template renaming its modifier (mended) | 3 |

The three were `c - 1.5 * a`, `-0.5 - c * b` and `b - c * -2.0`: a product taken away
from another tile or from a constant, the only operation of its row.
