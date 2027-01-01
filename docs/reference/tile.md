---
title: Tile functions
summary: What komorebi.dsl.tile turns into a compute body for the vector unit, what it refuses and why, the cost it prints, and the gate an emitted body passes.
tags:
  - reference
  - compute
---

# Tile functions

Status: experimental; the class compiler imports it (`komorebi.dsl.program`), the session
does not. The bodies emitted from tile
functions for SiLU, a residual add, a scale, the SwiGLU gate, the row norm, attention's
exponent step and its online softmax step ran on one Blackhole core against the hand
bodies they stand in for; each computes the same expression as its hand body within the
stated tolerance ([tile_rules](../../experiments/language/tile_rules/README.md)). The matrix
unit's words of a tile product, emitted from the library's no-MOP order, gave the
library call's result bit for bit, and a body with tile products inside it
(`silu(a @ w1) * (a @ w3)`) ran within its tolerance.

A **tile function** is a Python function traced into the tile IR. `komorebi.dsl.tile`
turns it into a **unit program**: the vector-unit (SFPU) instructions the math CPU
issues for one unit of work (one tile, or one row of tiles), the calls around them
(copies into `Dst`, packs), the rules applied as passes, the hazard checks, and a cost.
`emit` writes the unit program as a C++ header: `<name>_init()` once, `<name>(dst)` per
unit, raw Tensix words only (no floats, every immediate known when the header is built
but a run-time scalar's two halves, which the core builds from the call's argument).

## Writing one

```python
from komorebi.dsl.tile import emit, trace, unit_program
from komorebi.dsl.tile.ir import F32, KernelIR, TensorParam

a, b = TensorParam("a", False, F32), TensorParam("b", False, F32)
y = TensorParam("y", True, F32)
ir = KernelIR("gate", [a, b, y], [], {})
with trace.Tracer(ir):
    xs, ys, gs = trace.TensorProxy(a), trace.TensorProxy(y), trace.TensorProxy(b)
    for t in trace.grid(trace.num_tiles(xs)):
        x, g = trace.load(xs.tiles[t]), trace.load(gs.tiles[t])
        trace.store(ys.tiles[t], trace.silu(x) * g)

unit = unit_program(ir)  # or unit_program(ir, load_macro=True)
print(unit.dump())  # passes, checks, cost
header = emit(unit)  # km_tile::gate_init(), km_tile::gate(dst)
```

`trace.num_tiles(x)` counts a tensor's tiles, `trace.num_tile_rows(x)` its tile rows
(32 rows of the last dimension's width, the leading dimensions folded in).

`komorebi.dsl.tile.ir` holds the IR's names: `KernelIR(name, tensors, values, statics)`,
`TensorParam(name, output=False, dtype=None)`, the formats `F32` and `BF16`, and `PlanError`
(a `ValueError`: a kernel the tile level cannot trace, plan or lower, naming the source
line).

| Call | What it does |
|---|---|
| `unit_program(ir, dest="fp32", load_macro=False, rows=False, fidelity="HiFi4")` | the stream form: one store a tile, of an expression over up to 3 whole input tiles or tile products (`Dst` tiles 0, 1, 2), or several stores (result k into `Dst` tile k, below). `load_macro=True` adds the load-macro rule (below); `rows=True` the band (below); `fidelity` the products' (below) |
| `rows.row_program(ir, width, rows_tile, cols_tile, rows=False)` | the row form: a row of `width` tiles (1 or 2) in `Dst` tiles 0 .. width - 1, a per-row value in `Dst` tile `rows_tile`, a per-column operand in `Dst` tile `cols_tile` (resident row k in `cols_tile + k`); `rows=True` the band |
| `steps.step_program(ir, width, state_tile, fidelity="HiFi4")` | the step form: a row of `width` tiles (1 to 3) in `Dst` tiles 0 .. width - 1, stored over them, and a state tile of per-row values in `Dst` tile `state_tile`, read and written in place; `fidelity` is the matrix unit's, for a row sum the cost model gives it |
| `row_operand(row, width)` | the per-column operand tile `.row()` reads, placed from a plain row of 32 `width` values (1024 values in face order, written once by the host) |
| `matrix.product_program(name, fidelity)` | one tile product with the math CPU's words emitted (the library's unpack and `mm_no_mop_init_short` are the caller's) |
| `matrix.tile_products(fidelity, ct_dim, rt_dim, dst)` | the words of one `matmul_block_no_mop` call in issue order, each with its `Dst` block |
| `matrix.block_cost(fidelity, ct_dim, rt_dim, kt_dim=1)` | the priced cycles and words of `kt_dim` K steps of `matmul_block` (the MOP form issues the same words as the no-MOP form) |
| `emit(unit)` | the C++ header; `UnitError` (`komorebi.dsl.tile.UnitError`) if a word does not encode, a check refuses (below) |
| `unit.dump()` | the program as text: setup, loop nests, each pass and what it did, each check and its verdict, the rules not checked, the cost on each CPU |
| `unit.cost(cpu, rows=32)` | `(instructions, cycles a unit, terms)` on `"unpack"`, `"math"` or `"pack"`; `rows`: the live rows a band body is priced at |

## The band: the live rows only

A decode step holds a token in a few rows of each tile; the rest of the rows hold
nothing anyone reads. With `rows=True` the emitted body is `<name>(dst, rows)`: `rows`
is a runtime argument (a word of the caller's command, 1 to 32; 0 or more than 32
means the whole tile) and the body runs the bands of 4 rows that hold one. Rows past
the last band are left as they were in `Dst`. Without `rows` the code is the whole
tile's, unchanged.

- **Stream form.** Faces 0 and 1 (rows 0 to 15) run in a loop of two, faces 2 and 3 in
  a loop of two that runs past 16 rows. A face records its first row pass into the
  replay buffer as it runs, then a loop the core runs replays the face's other bands
  (`(rows + 3) / 4` bands in faces 0 and 1, the rest in 2 and 3). A band is 2 row
  passes, or 1 when a pass covers 4 rows (a load macro of two row steps, a per-row
  operand's 4-row block). Each face's `Dst` is set from the face's base by the two
  `SETRWC` that end the face, so the rows a face ran do not move the next face. The
  per-row prepass (a per-row operand's term once a block) runs the whole tile.
- **Row form.** Each instruction belongs to the first band whose stored value it
  feeds (followed back from the stores through the registers); bands are 8 rows, the
  two row groups the schedule interleaves. A run of instructions of one band runs
  under `if (rows > first row)`; a run that ends in a multiply-add ends in an
  `SFPNOP` (the run after it may not run).
- **The cost.** `unit.cost("math", rows)` prices the body at `rows` live rows: the
  words of the bands that run; the loop of bands and the tests of the rows are priced
  at nothing, as the card ran them (the core's loop and test run ahead of the words it
  hands the unit). At 32 rows a band body is priced as the whole tile.

On the card (`experiments/language/tile_rules`, bodies 24 to 26, math cycles a tile less the
sync; the estimate in brackets):

| Body | 1 row | 9 rows | 17 rows | 32 rows | Whole tile |
|---|---:|---:|---:|---:|---:|
| add, load macro | 35.0 (24.2) | 48.5 (40.6) | 71.0 (67.0) | 93.5 (91.6) | 93.0 (91.6) |
| silu(a) b | 220.0 (210.3) | 603.0 (587.3) | 992.0 (974.0) | 1568.0 (1539.6) | not run (1539.6) |
| norm, a row of 2 tiles | 183.0 (173) | 349.0 (337) | 519.0 (509) | 682.0 (673) | 689.5 (673) |

Every live band equals the whole tile's result within the case's tolerance, and the
rows past the band are the input's bit for bit. At 32 rows the band costs what the
whole tile does (add 93.5 against 93.0; the norm's 682 is under its whole tile's).
The estimate is low by about 10 cycles a body at every row count (add 35.0 against
24.2 at one row, the norm 10 at each), a cost the model does not have.

| Refused under the band | Why |
|---|---|
| load macro: "a macro turn of N row steps; a band is 2" | a macro's register turn would cross a band; the row stays plain |
| row form: "the row form's band takes no lane flags" | a flag set in a run that does not run would change the lanes of the next |

## A product in the trace

`a @ w` of two tiles the unit reads (`trace.load(x.tiles[t])` or a resident tile) is an
operand of the stream form like a load: its result is a `Dst` tile the vector code
after it reads, so `silu(a @ w1) * (a @ w3)` is one body, with no pack and no unpack
between the products and the gate.

- **The words.** Each product is the library's no-MOP product at the unit's
  `fidelity` (`matrix.tile_products`, one K step of one 32 x 32 tile a side: 16 `MVMUL`
  a fidelity phase and two `SETRWC`), after the RISC-V's write of its tile's `Dst`
  base, in operand order, before the vector code. The vector code's first word is the
  stall of the vector unit on the matrix unit (`STALLWAIT`), so it reads the products
  complete. A product stored as it is (`y = a @ w`) emits the product's words alone,
  the words `matrix.product_program` emits.
- **The caller.** The unpack CPU unpacks each product's operands in the same order,
  `llk_unpack_AB_matmul(a, w, ...)` (a into SrcB, w into SrcA: the plain placement;
  the `km.srcb` / `km.srca` markers of [placement](formats.md#placement) are refused in
  a traced tile function), after
  `mm_no_mop_init_short(a, w, ...)` once and the body's `_init()`; the compute kernel's
  `math_fidelity` is the unit's. `Dst` is clear when the body starts (the pack's release
  clears it): a product adds into its tile. `unit.products` names each product's tile
  and operands (`UnitProduct(dst, a, w)`); `unit.operands` holds `None` at a product's
  tile, the name of the input copied into `Dst` at the others; the header names the
  products in its comment.
- **The cost.** The products' words are priced with the vector code
  (`matrix_cost`: a word a cycle, the last product's result 8 cycles to the stall).
- **The band.** With `rows=True` the vector code runs the live rows; the products run
  the whole tile.

On the card ([tile_rules](../../experiments/language/tile_rules/README.md), bf16 operands at
HiFi4, cycles a unit less the sync): silu(a @ w1) 1579 against 1548.6 estimated, within
3.0e-4 of float64; silu(a @ w1) (a @ w3) 1707 against 1678.6, within 4.6e-4, and 356
against 349.3 with the band at one live row. The gate less its vector code as that ran
alone (1568) is 139.0 cycles: the two products' estimate.

| Refused | Why |
|---|---|
| "a product after vector code: the left operand of `@` is a silu, computed on the vector unit" (or a product, its result in `Dst`) | the matrix unit reads its operands unpacked from a buffer into SrcA and SrcB: the value has to be packed and given to a second body |
| "the unpack feeds a product one 32 x 32 tile a side (x.tiles[t]); the left operand of `@` is a row block" | one unpack call feeds one tile a side; a K loop over a row is not lowered |
| "N products: Dst holds 4 operand tiles of a body" | each product's result stays in its own `Dst` tile for the vector code |
| "f has a matrix product (`@`) and copies x, c into DST beside it" (a class's call) | the product's unpack setup replaces the copy's, and the core hangs ([hazards](hazards.md#a-tile-function-with-a-product-and-an-operand-copied-beside-it)): the product and the element-wise rest are two handlers |

## What a tile function may contain

**Stream form.** Each tile of the output is an expression of the same tile of up to
four inputs: `+`, `-`, `*`, `/`, unary minus, `abs`, Python number constants,
`trace.sigmoid`, `trace.silu` (`x * sigmoid(x)`), `trace.rsqrt`, `trace.sqrt`
(`x * rsqrt(x)`, 0 at 0), `trace.reciprocal` (the unit's estimate and two Newton
steps, as tt-metal's `sfpu_reciprocal_iter<2>`; `x / y` is `x * reciprocal(y)`),
`trace.maximum` and `trace.minimum` (one `SFPSWAP` on copies: its larger or its
smaller result), `trace.relu` (`maximum(x, 0)`), `trace.square` (`x * x`),
`trace.where` and `trace.floor` (below), `trace.tanh`, `trace.erf` and `trace.log`
(below). The four inputs sit in `Dst` tiles 0 .. 3, the half of the fp32 `Dst`
a call holds. On the card ([tile lines](../../experiments/language/tile_lines/README.md), bf16
inputs): `x / y` within 1.6e-7 of float64, `sqrt` 9.5e-8, `reciprocal` 1.1e-7, `minimum`
and `abs` exact, four inputs `x * y + z * w` 6.0e-8 (largest relative errors); none is
guarded outside its domain ([hazards](hazards.md#a-tile-functions-sqrt-reciprocal-and-division-outside-their-domain)).
A parameter that a handler passes a float word for (`affine(x, scale, shift)`, scale a
`scale: float` word) is a run-time scalar: the body takes its bits after `dst`
(`affine(dst, scale_bits, shift_bits)`) and loads each into a work register held across
the rows by two `TT_SFPLOADI`, its halves built on the core; the rows are the words a
number gives (as many as the work registers hold, with the row's values). Inputs are fp32 tensors or tensors
of the B family (bf16, bfp8_b, bfp4_b, bfp2_b), which run on an fp32 `Dst`, or tensors
of the A family (fp16, bfp8, bfp4, bfp2), which run on a 16-bit `Dst`: the same words,
each `SFPLOAD` and `SFPSTORE` in the FP16A mode, the vector code in fp32 between them
([tile formats, the A family in a tile function](formats.md#the-a-family-in-a-tile-function)).

**Select and floor.** `trace.where(cond, a, b)` (`km.where` in a class) is `a` in the
lanes where `cond` holds and `b` elsewhere; `cond` is a comparison of two blocks or a
block and a number, `>`, `<`, `>=`, `<=`, `==` or `!=`, and is `where`'s first argument
only (refused anywhere else, below). The result starts as one value and the other is
copied over it under lane flags: `>` and `<` are one `SFPGT` each (operands swapped for
`<`); `>=` and `<=` take the other value where `<` or `>` holds; `==` takes the other
value where `>` holds and again where `<` holds, `!=` the reverse; `==` and `!=` against
the number 0 are one `SFPSETCC`. `SFPGT` orders fp32 values as sign-magnitude
integers. `trace.floor(x)` has no instruction: `m = where(x < 0, -2^23, 2^23)`,
`r = (x + m) - m` (x rounded to the nearest integer, ties to even, exact below 2^23),
`where(r - x > 0, r - 1, r)`, and `x` itself where `abs(x) >= 2^23` (every such
float32 is an integer): 3 `SFPGT`, 4 adds, an `SFPABS`.

On the card ([tile where](../../experiments/language/tile_where/README.md): every pair of
32 edge values and 1,024 random pairs, float32 and bf16 tiles, against numpy on the
stored values):

| Input | What the card gives | numpy |
|---|---|---|
| float32 +0 and -0 | `-0 < +0`: `>`, `<`, `>=`, `<=` order them, `==` is false, `!=` true | equal |
| float32 NaN (numpy's 0x7FC00000) | above +inf: `NaN > x` and `x < NaN` hold for every other x, `NaN == NaN` holds | every comparison false but `!=` |
| float32 +-inf, subnormals, every other value | as numpy (subnormals ordered by value) | |
| a subnormal result (`where(x < y, x, y)` picking 1e-40) | stored as a zero of its sign | the subnormal |
| bf16 -0, subnormals | read as +0 before the comparison (and stored as +0 when picked) | -0 equal to +0; subnormals ordered by value |
| bf16's smallest normal, 2^-126 | stored as 1.5 x 2^-126 when `where` picks it | 2^-126 |
| bf16 NaN | read as +inf: equal to +inf, `floor` gives +inf | NaN |
| `floor`, float32 | numpy's value in every other lane: ties (2.5 -> 2, -2.5 -> -3), +-(2^23 - 0.5), +-2^23, +-(2^23 + 1), +-(2^22 + 0.5), 1e30, +-inf, NaN | |
| `floor(-0.0)`; `floor` of a negative subnormal (float32) | +0; 0 (the unit reads the subnormal as 0) | -0; -1 |
The two families are not mixed in one function. Operands of different formats of one
family are taken: the call sets SrcA's format again before each unpack into it (a
product's W, each copied operand) when those are not of one format, and before
each copied operand its own `copy_init` when float32 operands (unpacked to Dst) are
copied beside 16-bit ones (one setup for both hung the core). Constants become `SFPLOADI` immediates, or one of the constant registers
when that saves words: the three programmable ones (LReg 12 to 14), then LReg 11, which
the unit sets after its setup and restores to -1.0 at its end.

**Row form.** One reduction, `trace.reduce_sum(f(row), exact=True)`, along a row of
tiles loaded once; a per-row value computed from it (constants, `+`, `*`, `rsqrt`); the
stored row an expression of the row, the per-row value broadcast with `.col()` and one
resident row (a weight, `trace.resident(...)`) broadcast with `.row()`. The row norm
`x * rsqrt(mean(x^2) + eps) * w` is this form:

```python
ms = trace.reduce_sum(row * row, exact=True) * (1.0 / 64)
r = trace.rsqrt(ms + 1e-6)
trace.store(ys.tiles[t, :], row * r.col() * weight.row())
```

**A formula's row.** `km.row_sum(x)`, `km.row_mean(x)`, `km.row_max(x)` and `km.row_min(x)` are of a tile
function that is called on whole tensors, as Komorebi-NN's formulas are: the value of the
whole row each element stands in. A class reads a row itself, in the form above: there the
four are refused with that way.

**Row form in levels.** Several reductions, each `reduce_sum(..., exact=True)` along
the row: a reduction whose argument reads a per-row value by `.col()` is a level after
that value's, and each level is one pass over the row. Each per-row value read by
`.col()`, and each sum a later level's value reads, takes a slot of the rows tile: 4 a
row group (the step form's slots), so a function keeps at most 4 such values. Several
resident rows, each broadcast with `.row()`: resident row k is the per-column tile in
`Dst` tile `cols_tile + k`, up to the 8 fp32 tiles of `Dst` (4 after a row of 2 tiles
and its rows tile). The layer norm, two levels and two resident rows:

```python
mean = trace.reduce_sum(row, exact=True) * (1.0 / 64)
d = row - mean.col()
var = trace.reduce_sum(d * d, exact=True) * (1.0 / 64)
trace.store(ys.tiles[t, :], d * trace.rsqrt(var + 1e-5).col() * w.row() + b.row())
```

A function of one reduction, one `.col()` and one resident row takes the row form above,
its words unchanged.

**Largest and smallest along the row.** `trace.reduce_max(x, exact=True)` and
`trace.reduce_min(x)` take a reduction's place in the row form, its levels and its wide
rows: each pair of values combined by `SFPSWAP` (the larger, or the smaller), the
lanes of a row by the same rotations as a sum's; a sum's words are unchanged. A level's
reduction may read a resident row by `.row()`, so the argmax is a row of column numbers
(a field, `row_operand`) picked where the row equals its largest value, its smallest
taken: `trace.reduce_min(trace.where(row == m.col(), cols.row(), 1e9))` with
`m = trace.reduce_max(row, exact=True)`; of equal largest values the first column wins.
On Wormhole a wide row's argmax has no register free for the comparison: there it is
written `row + (m * -1.0).col() == 0.0` ([Hazards](hazards.md#a-tile-functions-comparison-with-every-register-live-on-wormhole)).
On the card (float32 rows of 2 and of 64 tiles, against numpy) each equals numpy's but
in SFPSWAP's order: NaN is above every value (`reduce_max` gives NaN as numpy does,
`reduce_min` the smallest number where numpy gives NaN) and +0 above -0 (of a row's
largest -0 and +0, the argmax gives +0's column).

**Wide rows.** `rows.chunk_program(ir, width)` takes a row of `width` tiles (more than 2)
in chunks of 2, an odd row's last tile a chunk of one (parts `sum<L>_one` and
`apply_one`, the last field tile `row_operand` of its 32 values): the chunk in `Dst` tiles 0 and 1, the per-row values in tile 2,
the sums in tile 3 (a slot a sum), resident row k's chunk in tile 4 + k. Its parts, each
`<name>_<part>(dst)`: `start` zeroes the sums; `sum<L>` adds a chunk's share of level
L's sums into their slots (the lanes summed by rotations a chunk); `finish<L>` makes the
per-row values level L completes; the body writes the chunk. The caller runs `start`,
each level's `sum<L>` once a chunk and its `finish<L>`, packs tile 2, and copies it back
for each chunk's call of the body. A resident row's tile k is chunk k's per-column tile
(`row_operand` of its 64 values). At most 4 values read by `.col()`, 4 sums and 4
resident rows (8 fp32 tiles of `Dst`). A row longer than the caller's block takes the
same parts a block at a time: a pass over the row a level, tiles 2 and 3 packed between
passes and unpacked again ([classes](classes.md)). A function whose result reads only
per-row values (`s.col()`) also gets part `value`: the result over one tile, in `Dst`
tile 0, for a field. Several stores: result 0 over the chunk, result k > 0 in the 2
tiles from `unit.chunk_results[k]` (past the resident rows' tiles), each computed from
the one load of a row vector; more than fit in 8 tiles are refused with the count. A
function with one level of sums has its row's values packed alone between passes (one
page a row, not two).

**Several stores.** In the stream form a kernel may store several values a tile (a
state and an output): result k is stored into `Dst` tile k, over operand k, after each
row's loads; a value two results compute from is computed once (`common_values`). A
call holds 4 `Dst` tiles (half of the fp32 `Dst`), so a function stores at most 4
results, of whole-tile operands and no run-time scalar. The caller packs `Dst` tile k
of the call into result k's buffer (`pack_tile(dst + k, out_k)`). The load macro's store
slot stores one value: a unit of several stores runs its rows plain.

**A per-column operand.** In the stream form `b.row()` of an operand (a bias, a scale a
column) reads row 0 of b's tile in every row: the caller unpacks that operand with row 0
broadcast to every row (`unary_bcast<BroadcastType::ROW>`), and the unit reads it as a
whole tile (`unit.row_operands` lists those operands). `x * s.row() + b.row()` is
3 whole-tile operands to the vector code.

**Transcendentals at a stated error.** `trace.exp(x, error=None, over=None,
exact_at_zero=False)` and `trace.exp2(...)`: `error` is the relative error the program
accepts for inputs in `over = (lo, hi)`; the lowering takes the cheapest template whose
bound over that range meets it, and `dump()` names the template and its bound. Without
`error` the accurate template is taken. `exact_at_zero=True` makes the result 1 exactly
at 0 (a rescale factor that must be none when nothing moved).

| Function | Template | Bound | Range |
|---|---|---|---|
| `exp` | flash: `2^(a log2 e)`, the integer part shifted into the exponent, a degree-2 polynomial for the fraction | 1.75e-3 | [-87, 88] |
| `exp` | accurate: Cody-Waite reduction, degree-6 polynomial | 3e-7 | all |
| `exp2` | flash | 1.75e-3 | [-126, 127] |
| `exp2` | accurate: `exp(a ln 2)` | 6e-6 | all |
| `tanh` | accurate: below 0.625 `x + x t p(t)` (t = x^2, p of degree 4), above `(1 - e) / (1 + e)` of `e = exp(-2 abs(x))`, the accurate exp, `reciprocal` and x's sign | 3e-7 | all |
| `erf` | accurate: `x N(x^2) / D(x^2)` (tt-metal's fp32 rational, degrees 15 and 16) of x clamped to [-10, 10], `reciprocal`, the result clamped to [-1, 1] | 4e-7 | all |
| `log` | accurate: x = 2^k m with m in [0.75, 1.5), `f + f^2 r(f)` of f = m - 1 (Norbert Juffa's degree-8 r, as tt-metal's), `k ln 2` added | 1e-7 | normal x > 0 |

`tanh`, `erf` and `log` take `error=` and `over=` as `exp` does; each has one template,
and an error under its bound is refused. Each bound is the largest relative error found
over a sweep of fp32 inputs and on the card ([tile math](../../experiments/language/tile_math/README.md):
2.3e-7, 3.6e-7 and 8.1e-8 on 196,608 values each), rounded up. `log` is not guarded:
0 and subnormals give -88.0 (2^-127's log), not -inf; a negative x gives a wrong
number. GELU and softplus are lines of them:

```python
@km.tile_function
def gelu(x):
    return 0.5 * x * (1.0 + km.erf(x * 0.7071067811865476))


@km.tile_function
def softplus(x):
    return km.maximum(x, 0.0) + km.log(1.0 + km.exp(-abs(x)))
```

A core computes an element in 8 registers, and tanh takes them all. Values that wait
beside it are read again from their tiles afterwards, so `r + km.tanh(t) * s`, a gate
`km.sigmoid(b) * km.tanh(a)` and GELU's tanh form build as they are written. The last
costs less by the identity `0.5 (1 + tanh(z)) = sigmoid(2 z)`, whose template is shorter:

```python
@km.tile_function
def gelu_tanh(x):
    return x * km.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))
```

A tile function called inside another's body, or in a handler's tile expression, is
traced in place: `scaled(larger(x, y), z)` is one unit program, the inner function's
nodes in the outer's IR (no `Dst` tile between them).

A run-time scalar (`m: float`) is a command's float word or a float word read from a
tensor page (`cam.pages(r, 1).read(km.fp32)[0:4]`; A float word in tile arithmetic in
[classes](classes.md)).

A tile function also steps a loop's state: `h = f(x, h)` in a stream loop, h a DST tile
made before it, carries h between the tiles in fp32 (A scan's state in
[classes](classes.md)).

On the card GELU is within 9.1e-7 of float64 against its largest values (its relative
error is large only below about -5, where 1 + erf is within an fp32 rounding of 0),
softplus within 2.4e-7 (relative: 3.7e-2 at its most negative inputs, where `1 + e`
rounds most of `e` away).

Below the flash template's range the argument is clamped (`max(u, 512)` on `u = a k +
639`), so the result is under 2^-126 and finite for any argument down to minus
infinity; the card reads 0 there (one core, arguments -127.5 to -1e4). The clamp's
`SFPSWAP` takes a copy of 512 in a work register as its `VD`: the init leaves
`LaneConfig`'s back door open, and a word with a `VD` of 12 or more stores an
instruction template and runs nothing (a clamp against LReg 12 gave NaN at -127.5 and
1.76e38 at -128 on the card).

**Step form.** The online softmax step of attention is this form: per row of score
tiles the reference max that may lag, the old state's rescale factor, P, the new sum,
and one word saying whether any row's reference moved:

```python
x = trace.load(ss.tiles[t, :]) * A  # A = scale log2 e
state = trace.load_state(sts.tiles[t])
m_old, l_old = state[0], state[1]
m_new = trace.lagging_max(m_old, trace.reduce_max(x, exact=True), 16.0)
alpha = trace.exp2(m_old - m_new, error=2e-3, over=(-inf, 0.0), exact_at_zero=True)
prob = trace.exp2(x - m_new.col(), error=2e-3, over=(-inf, 0.0))
l_new = alpha * l_old + trace.reduce_sum(prob, exact=True)
trace.store(ps.tiles[t, :], prob)
moved = trace.word_max(m_new - m_old)
trace.store_state(outs.tiles[t], [m_new, l_new, alpha], word=moved)
```

Each per-row value lives as lanes of one slot of the state tile (slot `k` of row group
`(h, q)` at `Dst` row `16 h + 4 q + (0, 2, 32, 34)[k]`); the reductions run in levels,
one pass over the row a level and row group. `word_max` reduces a per-row value to one
word (the largest over the rows) in the last slot, which a core reads as a word.
A per-row value that reads a slot the step stores at a level before its reader's
(alpha = exp2(m_old - m_new) read only by l's level) is kept in the state's next free
slot: inlined into the later level it would read the new m. A class calls the step
form on DST sums ([classes](classes.md#a-step-function-on-dst-sums)), its row sums on
the vector unit (`matrix_sum=False`).

## Rules

Each rule is a pass; `dump()` prints what each one did.

| Rule | Kind | What it does |
|---|---|---|
| fold_negation | algebra | a negation disappears into the multiply-add that makes it or reads it (a sign bit) |
| fuse_mad | algebra | a product read only by an add becomes one `SFPMAD` (one rounding in place of two) |
| constant_registers | layout | the constants the rows load move into LReg 12 to 14 and then LReg 11, most words saved first; equal constants share one; LReg 11 is set in the unit and restored to -1.0 (the library's value) after it |
| whole-unit constants | layout | step form: a constant is held in a register for the whole step when the cost model prices that cheaper than loading it once a group and level |
| hoist | schedule | the setup of those registers moves out of the rows, once a stream |
| templates | algebra | each transcendental takes the cheapest template meeting its stated error (above) |
| flash bias | algebra | the flash template's bias joins the argument's subtracted term: `p k + (639 - r k)` is one multiply-add, the per-row part computed once a row group |
| drop_copies | algebra | a move whose source is not written again before its reader disappears |
| common_values | algebra | an instruction computed again from the same operands is computed once for all its readers; constants are keyed by their bits (an `SFPLOADI` itself is not shared: that would lengthen register lives); a load no instruction reads is dropped, and `SFPCONFIG` reads LReg 0 unless it takes `Imm16` |
| negated_zero | algebra | the -0.0 a row loads becomes one load |
| resident_constants | layout | two-word polynomial constants stay in free LRegs for the whole tile when 8 work registers allow |
| interleave | schedule | in the row and step forms, independent instructions fill the multiply-add and `SFPSWAP` stall slots under a live-register limit (retried with a tighter limit, down to 3; the limit counts live values as the allocator does); a constant load is placed at its reader; a constant register's setup (`SFPLOADI` into LReg 0, `SFPCONFIG`) stays whole |
| matrix_sum | algebra | step form: a row sum becomes products of the row with a tile of ones on the matrix unit (P packed and unpacked again, then a second part of the step adds it), when its cost (`matrix_cost` of the words, plus the second part) is lower than the vector unit's |
| max_macro | schedule | step form: a run of loads each followed by a max swap into one accumulator becomes `SFPLOADMACRO` + `SFPNOP` a load, the loaded register alternating between two of LReg 0 .. 3; the swap is an instruction template in a slot no word of the unit writes as `VD` |
| store_step | schedule | stream form: the `INCRWC` after a row's last store becomes that store's address mode (`ADDR_MOD_6`, `Dst` + 4) |
| per_row_prepass | algebra | stream form: a per-row operand's term computed once a block in a pass first, when the cost model prices the pass cheaper than the words it saves |
| max_scale | algebra | step form: a positive scale moves out of a max (exact) |
| allocate | layout | each value an LReg 0 .. 7 for its live range |
| replay | schedule | the first row's instructions recorded into the replay buffer as it runs, replayed by the others |
| load_macro | schedule | a row of loads, one operation a sub-unit and a store becomes one `SFPLOADMACRO` a row |
| band | schedule | with `rows=True`: the face loop or the row groups run for the live rows only (above) |
| per-row lanes | layout | a per-row value lives as lanes of one tile: slot `(h, q)` of the rows tile, lane `l` holding row `16 h + 4 q + l / 8`, the same in all 8 lanes of its lane row; the sum along a row is a multiply-add chain then three lane rotations (`SFPSHFT2`, 1, 2 and 4 lanes) |
| broadcast | layout | `.col()` reads the per-row slot once a half-row; `.row()` reads the per-column operand once a vector column; no other broadcast is built |

## A sum over rows

`km.reduce_sum(x, dim=-2)`, the sum of a tile's rows (a column's 32 values), has no
lowering in a tile function and is refused naming the way that builds (the statistics
of a group norm, a sum over channels by y by x, are the case):

1. The sum over rows, by the matrix unit: a product with a tile of ones on the left,
   accumulated in an fp32 `Dst` over every tile of the rows (`ones @ x` holds in each of
   its 32 rows the column sums of `x`).
2. The sum along the row of that result, by the row form, as a row-shaped result (a
   per-row value alone is not lowered on a row of 2 tiles).

```python
@km.tile_function(tolerance=1e-5)
def lane_sum(row):
    return row * 0.0 + km.reduce_sum(row, exact=True).col()


class Sums(km.Program):
    @km.tile_function(fidelity="HiFi4")
    def product(a, b):
        return a @ b

    @km.handler
    def column_sums(self, ones: km.Tensor, x: km.Tensor, t: km.Tensor):
        acc = km.tile.zeros(km.fp32, 2)
        for ob, xb in zip(
            km.Stream(ones.tiles[0:1, 0:4], block=1),
            km.Stream(x.tiles[0:4, 0:2], block=2),
        ):
            acc += self.product(ob, xb)
        t.tiles[0:1, 0:2].write(acc)

    @km.handler
    def lanes(self, t: km.Tensor, out: km.Tensor):
        results = km.Stream(out.tiles[0:1, 0:2], write=True, block=2)
        for row in km.Stream(t.tiles[0:1, 0:2], block=2, row=2):
            results.push(lane_sum(row))
```

The class builds (`tests/core/dsl/compile/tiles/functions/test_rows_sum.py`). Group
norm uses this recipe on the card
([norms](../../experiments/forms/nn/README.md#norms-normspy)): a group's sum s1 has rms
2.0e-5 against numpy, 14.2 us for the ones product and 4.3 us for the lane sum. It takes two commands and a
round trip of the column sums through DRAM; a sum over rows in the tile function would
take neither, and is not built.

## Padding

A tensor whose last two dimensions are not multiples of 32 is held in whole tiles:
`session.tensor` writes zeros past its shape, and a handler writes there whatever its
tile function computes (exp of 0 is 1). The tensor keeps its shape before the padding
(`tensor.logical`, None in whole tiles) and a mark of what its padding holds
(`tensor.padding`): "clean" (zeros) after the host writes it, "dirty" after
`session.empty` or after a handler writes it through an operation that does not keep
zero, with `tensor.padding_by` naming that handler and line. A reduction or a product
along a padded axis reads the padding, and is refused by name when the padding could
enter its result:

1. A max or a min along a padded row (`reduce_max`, `reduce_min`, softmax's max):
   always, zeros included, since a zero is a value a row may not reach.
2. A sum along a padded row, or a product whose K runs along a padded axis (the left
   operand's columns, the right's rows): when the value summed is, on the way from the
   tensor, an operation that does not keep zero (below), or the tensor is dirty.

The rules inside one handler are checked when the class is made (every tensor's
padding taken as zeros); the marks at each submit, where a refusal names the handler
and line that wrote the padding. Elementwise functions are not refused (the padding in,
the padding out); a sum or a product over a tensor the host wrote, and a layer after a
layer whose padding stays zero, build. A tensor in whole tiles skips all of it. What
the host does not see writes nothing to the marks: an inline body (`km.cxx`) marks
every tensor its handler is given dirty.

| Operation | Keeps zero |
|---|---|
| `+`, `-`, `maximum`, `minimum`, `@` | when every operand's padding is zero |
| `*` | when one operand's is |
| `-x`, `abs`, `relu`, `square`, `silu`, `tanh`, `erf`, `sqrt`, `cast` | yes |
| a field's row `.row()` (a mask row) | its own lanes |
| `exp`, `exp2`, `sigmoid`, `reciprocal`, `rsqrt`, `log`, `/`, `where`, a per-row value's `.col()`, a constant other than 0 | no |

The ways round: the tensor in whole tiles; or a mask in the tile function, a field's
row of 1 in the logical columns and 0 past them, multiplied in before the sum:

```python
@km.tile_function(tolerance=1e-5)
def masked_sum(row, mask):
    return row * 0.0 + km.reduce_sum(km.exp(row) * mask.row(), exact=True).col()
```

A max or a min has no mask (a 0 is a value): its tensor is made whole tiles on the
host, its extra columns -inf for a max (inf for a min). `tensor.read()` returns the
padded array.

What the check does not see:

- A handler built from a first use's kept file (a set built by an earlier process) has
  no record of its tensors' padding, and its submits are not checked.
- A tile call written as a sum into `Dst` apart, a step, or a per-row value records no
  tensor for each parameter: each parameter is then taken to read every tensor its
  handler reads.
- A field is taken as its declared whole tiles: a field filled from a dirty tensor is
  not followed.
- A hand kernel's or a thread's own writes do not reach the marks; only a class's
  inline body (`km.cxx`) marks its handler's tensors dirty.
- A merged build (classes run together on islands) is checked at each submit, not when
  it is made.
- A product is refused when any padded tensor its handler reads is dirty, along either
  axis, not only along its own K.

## What is refused, and why

| Refusal | Why |
|---|---|
| "reduce_sum / reduce_max / a product reads along the padded columns of x, which is (32, 40) held as (32, 64) ..." | the padding would enter the result ([Padding](#padding)); the message names the handler and line that wrote it |
| "N results; a call holds 4 Dst tiles (half of the fp32 Dst) and stores result k into tile k" | result k is stored into `Dst` tile k of the call |
| "a function of several results takes tiles and numbers (no run-time scalar)", "... reads whole tiles", band or `tiles=` with several stores | what the several-stores lowering is built for |
| "the unit program reads at most 4 operand tiles" | the operands sit in `Dst` tiles 0 .. 3, the half of the fp32 `Dst` a call holds |
| "the unit program reads whole-tile operands" | a slice needs the row form; `x.row()` and `x.col()` of an operand are taken (the caller's unpack broadcasts row 0, or column 0) |
| "vector function f is not built" / "vector operation k is not built" | only the functions and operations listed above have a lowering (exp2 outside a template has none) |
| "a comparison of tiles is a lane test, not a value: write km.where(a > b, x, y)" | a comparison is `where`'s first argument and nothing else: stored, pushed, added or given to another function it is refused |
| "a comparison of tiles has no Python truth value (no if, and, or, chained comparison)", "a block has no Python truth value" | the trace runs the Python once for every lane: a branch picks by `where`, `a < x < b` is two `where`s |
| "where's first argument is a comparison of tiles" | `where(x, a, b)` of a tile `x` is not a test; write `where(x != 0.0, a, b)` |
| "more live values than the 8 registers that a core computes an element in" | values made in the function (not read from a tile, which are read again) wait for each other, more than 8 at once; store what a first function gives, in a field or as a result, and finish it in a second |
| "torch's tanh takes tensors, not what a tile function is given", "what a tile function is given has no .tanh" | the function runs once, on stand-ins for a tile's elements, to be compiled; km has the functions (`km.tanh(x)`), `x ** n` is taken for a whole n from 1 to 8 |
| row form: ".col() of a field read whole is not lowered in the row form" | the row form reads a field whole as a resident row, whose per-column tile `.row()` takes; it has no per-row operand for `.col()`; a stream-form tile function reads the field by `.col()`, one tile a call (`x * f.col()`, as group norm's apply does) |
| "a sum over rows (dim=-2) is not lowered in a tile function" | the vector unit's lowerings sum along a row; the sum over rows is a product with a tile of ones ([A sum over rows](#a-sum-over-rows)) |
| "a run-time scalar of the unit program is a float word" | a run-time scalar is a handler's float word, loaded by two `TT_SFPLOADI` the core builds from its bits; a size or an int has no such load |
| "a division by the run-time scalar s" | the unit program multiplies by a scalar; the reciprocal of a word would be a reciprocal's Newton steps a call, where the caller can pass 1 / s |
| "a tile function takes tiles of float32 or the B family ..., or of the A family ...; given float16 with float32" | an fp32 `Dst` reads the A family's datums 2^-15 off, and a 16-bit `Dst` holds no float32 |
| "takes tiles of float16 (the A family, a 16-bit Dst) and is called on a row" | the row form and the step form keep each row's value, its sums and the state word in `Dst` between their levels, which a 16-bit `Dst` would cut to fp16 (the word is an int32) |
| the load macro: "refused: fp16a Dst" (a pass's record, not a refusal) | the macro's load and store are built for the fp32 `Dst`; an A-family unit runs its rows plain |
| row form: "rows of 1 or 2 tiles" | the per-column operand tile holds two tiles of columns; a wider row takes the chunk form |
| chunk form: "N ...; a wide row's call holds M" | a chunk is 2 tiles; the chunk, the values' tile and the sums' tile take 4 of `Dst`'s 8 fp32 tiles |
| exp, exp2, tanh, erf, log: "f: no template meets relative error E over [lo, hi]" (f the function) | no template's bound meets the stated error over that range |
| step form: 1 to 3 row tiles, one row store and one state store, one row tensor, one state tile, exact sums or maxima, a slot read after the level that writes it, "the step's values do not fit the 8 work registers" | what the levels and the state layout are built for |
| "a state tile holds 4 per-row values, or 3 and a word" | 4 slots a row group |
| row form: each reduction `reduce_sum`, `reduce_max` (`exact=True`) or `reduce_min` along the row; one loaded row; `.col()` of a per-row value; `.row()` of a resident row only; levels: no band, "a sum along the row reads the row, per-row values and resident rows" | what the stat and apply phases are built for |
| row form: "N per-row values kept across the row's passes; the rows tile holds 4" | 4 slots a row group in the rows tile |
| row form: "N resident rows; Dst's 8 fp32 tiles hold M per-column tiles after the row's" | resident row k's per-column tile is `Dst` tile `cols_tile + k` |
| load macro: "the row computes with N instructions (M MAD-class); a macro arms at most one a sub-unit" | a macro has one slot each for the simple, MAD and round sub-units and one for the store; SiLU (45 instructions) and the gate (46) do not fit, and run as plain rows |
| load macro: a lane-flag instruction, a store of a value other than the last, a store more than 7 cycles after its load, more than 4 templates | the macro's slots run unguarded, its delays are 3 bits, the unit holds 4 templates |
| load macro: "N rows a macro turn do not divide a face" | a face is 16 rows; the rows stay plain (`abs(x)` alone: a turn of 3) |
| matrix_sum: at LoFi and HiFi2; "the step without its sums does not fit the registers"; "kept on the vector unit (cheaper)" | P sits in SrcB, whose low bits only phases 2 and 3 multiply; the second build must still allocate |
| max_macro: "a multiply-add just before the run"; "no second register of LReg 0 .. 3 free to alternate"; "no template free (4 a unit, less those the code writes as VD)" | the template's swap reads its registers unstalled; the loaded register is LReg 0 .. 3; a word whose `VD` is 12 + k stores template k |
| emit: "macro k runs template t, which the init does not store"; "... writes VD 12 + t in the tile's code" | the macro would run whatever template an earlier body left, or, from the second tile on, the word that overwrote it |
| emit: "W (...) has VD v: with the back door open it stores template v - 12 and runs nothing" | any vector word but `SFPCONFIG` and `SFPLOADMACRO` with a `VD` of 12 or more is a template store while `LaneConfig`'s back door is open (the ISA's `SFPCONFIG` page); only the init's template stores may have one |
| emit: "buffer B is pushed by X and Y" | a buffer's received counter takes one producer's count: a second producer's pages never reach the wait (a state kept in place is neither pushed nor popped) |

What the limits above would take, where a user would write the line: a slice in the
whole-tile form needs the row form's per-row load inside the stream form, about 100
lines.

A refused load macro is not an error: the pass records "refused: reason" and the rows
stay plain.

## On Wormhole

The unit program is Blackhole's coprocessor words, written as `TTI_` macros: on a
Wormhole core most of them still assemble, and some would compute another result. A
load on a Wormhole chip (`Session.load`, `run.addon`) refuses a class whose tile
functions have such a word, before anything is built, naming the program, the
function, the operation and the word (the chips table's `tile_refusal`):

| Word | On Wormhole |
|---|---|
| `SFPGT`, `SFPLE`, `SFPARECIP`, `SFPMUL24` | not an instruction. Written on Wormhole: `SFPGT` against the constant 0 as `SFPSETCC` of the sign (0 < x: two `SFPSETCC`); else, with two free registers, 14 words that leave the flags alone (the sign of VC - VD, negated where VC < 0, VC's where the signs differ) and one `SFPSETCC`; with one register, 14 words by the lanes of the two signs, the flags of before kept on their stack (`SFPPUSHC`, `SFPPOPC`) and the last `SFPSETCC` in their lanes. Each is exact for every input (fp32's sign-magnitude order); with no register (free as for a negated operand, below), refused, the refusal naming the spelling that needs none ([Hazards](hazards.md#a-tile-functions-comparison-with-every-register-live-on-wormhole)). `SFPARECIP` (the reciprocal's estimate) with one free register: a cubic in x's mantissa (bf16 coefficients by `SFPMULI`, `SFPADDI`) times 2^(128 - e) made from `~x`, within 2.5e-3 of 1 / x (the LUT's 5.6e-3), with the LUT's edges (inf below 2^-126, 0 at inf and NaN, x's sign); after the two Newton steps `reciprocal` is within 1.2e-7 of float64 over every mantissa, as with the LUT (simulated), and on chip 0 ([tile on Wormhole](../../experiments/language/tile_wormhole/README.md)) 1.12e-7 (card 0: 1.09e-7), `sigmoid` 1.5e-7, `silu` 1.8e-7 (1.7e-7). `SFPLE`, `SFPMUL24`: refused |
| `SFPMAD`, `SFPADD`, `SFPMUL` with `instr_mod1` bit 0 or 1 | no `NEGATE_VA`, `NEGATE_VC`: the sign is not changed. The unit writes on Wormhole a sign-complemented copy (`SFPMOV` `instr_mod1` 1) of the operand (for `NEGATE_VA`, of either factor) read in its place, in the word's own destination, an LReg 0 to 6 no word of the unit names, or one written next before any read in every lane the copy took (with the lanes' flags unchanged, or after `SFPENCC` turns every lane on; a recorded word: after each play), on every path after the word: a loop's next pass and what follows the loop, and past a function's end the next call of the tile function or of a part, with every lane on (the library calls between them, address modes, Dst bases, copies and packs, use no vector register); with none, the operand's own work register sign-complemented in place before the word and back after it (not when the word writes it; the lanes the flags leave off untouched by all three), where the word reads that register in no other field (a layer norm's `row - mean.col()` in a wide row, every register live there, on a Wormhole card: 5e-8 of float64); else refused, but for the addend -0 (`NEGATE_VC` of the constant 0), read as 0: only a product of -0 then differs (+0, Blackhole -0). A load macro's template that negates a plain-loaded operand (LReg 4 to 7) is stored without the bit, and each plain load of that register is followed by its sign-complemented copy in place, where templates that negate it alone read it; otherwise the template is refused |
| `SFPSHFT` with `instr_mod1` bit 1 or 2; `SFPCAST` with `instr_mod1` 2 or 3 | no arithmetic shift, no immediate-from-VC; no integer casts. Written on Wormhole: the immediate shift of another register as a copy and Wormhole's shift of the destination; the integer absolute value as `SFPABS`; two's complement to sign-magnitude as `SFPABS` into a free register and `SFPSETSGN` with the value's sign (the same words for every input). The arithmetic shift stays refused |
| `MVMUL` with address mode 4 to 7 (a tile product's) | the field is 2 bits; modes 4 to 7 need `ADDR_MOD_SET_Base`, which the unit clears around its products. A product is written on Wormhole as tt-llk's own Wormhole image (`matrix.wormhole_products`: the no-MOP matmul's 16 words a fidelity phase, in modes 0 to 3, the ones the library's Wormhole init sets; Blackhole's words need its modes 4 and 5, which no base setting gives there). `SFPLOAD`, `SFPSTORE` and `SFPLOADMACRO` are written on Wormhole as the mode less 4, in a function that sets the base around its vector words, as tt-llk's own vector unit start and done do |
| `STALLWAIT` with a condition bit from C3 on, other than the matrix unit's | renumbered: the unit writes the matrix unit's (Blackhole's C4, Wormhole's C7) and the vector unit's stall by their names, `ckernel::p_stall::MATH` and `STALL_SFPU`, which each chip's header numbers; another is refused |
| `REPLAY` of 0 or more than 32 words, counted with Wormhole's `SFPNOP`s (below) | Wormhole takes 0 as 32 (Blackhole 64) and wraps above 32. A region longer than that with its `SFPNOP`s is recorded on Wormhole as its longest prefix within 32 entries, and each replay is followed by the rest of its words (a thread's replay buffer holds 32) |

Hand-written vector-unit code is not the tile compiler's: on a Wormhole chip the load's
instruction check refuses by name a kernel whose build holds `SFPMAD`, `SFPADD` or
`SFPMUL` with a negate bit, or `SFPGT`, `SFPLE`, `SFPMUL24` or `SFPARECIP` as a raw
word ([Hazards](hazards.md#a-blackhole-vector-unit-word-in-a-kernel)); the words
above, in their Wormhole forms, never trip it. The attention project's vector steps
(`projects/attention/kernels/sfpu.hpp`) carry both chips' forms under `ARCH_WORMHOLE`:
its `t3` line on chip 0 writes Blackhole's output word for word; the raster project's
fill (`projects/raster/kernels/fill.hpp`) likewise, its `tiny` frame. Hand-written code that
moves Dst words through Blackhole's RISC-V window has `km::dst` instead
([runtime](runtime.md#dst-words-km_dsthpp)): on Wormhole the unpacker and the packer,
whole tiles.

Wormhole does not hold back a word reading a MAD-class result the next cycle, a word
reading the result of `SFPSHFT2`'s lane modes, any word of the simple sub-unit
(`SFPMOV`, `SFPIADD`, the bitwise, shift, exponent and mantissa words, the other
`SFPSHFT2` modes: the ISA's `SFPSHFT2` page lists them) the cycle after a lane mode
whatever it reads, nor `SFPSHFT2`, `SFP_STOCH_RND` or a half write right
after `SFPSWAP`, and runs twice the word after an `SFPSWAP` stored as a load macro
template. The unit writes an `SFPNOP` before such a word on Wormhole alone
(`unit.wormhole_run`): a word's predecessors are every word that can run just before
it (a loop's first word also follows its last; a `REPLAY` is no word); an `SFPNOP`
among recorded words is recorded too, and each `REPLAY` of them counts it on Wormhole.
Blackhole stalls for all of these itself. Without the `SFPNOP` after a lane mode, a
row form's largest and smallest value on a Wormhole card took other rows' values (an
`SFPMOV` after a rotation: the argmax gave other columns, some rows 1e9); with it, the
argmax of rows of 4, 5 and 14 tiles is exact.
A load macro's template words are not walked: the macro issues each at its sequence's
delay, and a MAD-class template's reader at least two cycles after it
(`macro._latency`), so no template reads a MAD result the next cycle; `add` and
`multiply`, a macro each, write Blackhole's words on chip 0
([tile functions on Wormhole](../../experiments/language/tile_wormhole/README.md#measured)).

The unit writes Wormhole's forms of some of these words: a Blackhole build of the
same header runs the same words. A product in Wormhole's image writes Blackhole's
output word for word, at each fidelity and operand format a class product takes
([tile functions on Wormhole](../../experiments/language/tile_wormhole/README.md#products)).

A per-column operand (`.row()`) of a 16-bit B-family format (bfloat16, bfp8_b,
bfp4_b), which goes through SrcB, into an fp32 Dst: the library's `unary_bcast<ROW>`
moves it with `MOVB2D`, which on Wormhole writes whole 32-bit Dst words only under a
32-bit SrcA format, and the library sets tf32 there for UInt16 alone; the moves wrote
16-bit rows and the call read the Dst tile as it was (`x * w.row()`, w bfloat16: rows
0 to 15 the earlier tile's words, 16 to 31 others). `core/km_bcast.hpp`, included by
`km_worker.hpp`, specializes `unary_bcast<ROW>` for an fp32 Dst on Wormhole: SrcA's
format tf32 around the moves of such a tile, and Float32 with the override off after
(the library's own state after its 32-bit broadcast). The tile compiler's text is the
same on both chips, and Blackhole builds the library's own. Measured on a Wormhole chip
(one tile, one core, x bfloat16, after a float32 tile in the same Dst tile): `x *
w.row()` with w bfloat16, bfp8_b or bfp4_b exact, 1,024 of 1,024 lanes equal to numpy
on the stored values, as `.col()`; float32 and float16 (A family, a 16-bit Dst)
unchanged.

## Checks

After the passes, each check repairs what it can and prints a verdict: `mad-reader`
(an `SFPNOP` between a multiply-add and a reader the unit does not hold back: `SFPIADD`,
`SFPSHFT`, `SFPAND`, `SFPOR`, `SFPSWAP`, `SFPGT`, `SFPLE`, `SFPSHFT2` lane modes,
`SFPSETSGN` / `SFPSETEXP` / `SFPSETMAN` without an immediate, the half writes of
`SFPLOADI`, `SFPCONFIG` reading LReg 0, as the ISA's `SFPMAD` page lists them; a loop
body's last instruction and its first are checked as a pair too, the wrap), `config-nop`, `constants` (set before use, LReg 11 restored to -1.0),
`predication` (every lane on at the end), `dst-load` (the matrix unit's writes finished
before the first `SFPLOAD`), `immediates`, `dst-window` (every load and store of the
vector code addresses a `Dst` tile the call is given: a whole-tile body its operands'
and results' tiles, the row, chunk and step forms the 8 of `Dst`; a walk of rows covers
the one tile its address names; past them the build is refused), and in the row form
`lanes` (each per-row slot
stored complete, the same value in the 8 lanes of a lane row) and `broadcast` (each
stored vector followed back to the loads it reads). `emit` adds three that refuse:
`macro-templates` (each template a macro runs is the last word of the init to write its
`VD` 12 + k, and no word of the tile's code writes it: the tile's code repeats, and the
card's init runs once a stream), `back-door` (no other word has a `VD` of 12 or more)
and `one-producer` (each buffer the unpack CPU waits for
or the pack CPU pushes has one producer). The rules no check covers yet are printed as
"not checked".

## The cost printed

`cost(cpu)` adds up a price for each instruction, each loop pass and each stall it
predicts; the calls (`copy_tile`, `pack_tile`, the syncs) are listed and not priced.
Every price names the one-core measurement it comes from
([tile_probes](../../experiments/core/tile_probes/README.md), section 8):

| Term | Cycles |
|---|---|
| a word pushed | 1 |
| a word replayed | 1.004 |
| a pass of a loop the core runs | N + 2 |
| a pass of a band's loop, a band's test of the rows | 0 (the band on the card, above) |
| a multiply-add result read by the next instruction | 1 stall (not when the reader is a store) |
| an `SFPSHFT2` lane mode | 1 stall (the ISA's statement) |
| a word built at run time | 4.14 |
| a word from a table | 9.37 |
| one `SFPLOADMACRO` row | 1.046 |
| an instruction other than `SFPNOP` right after an `SFPSWAP` | 1 stall (the ISA's statement) |

The matrix unit's words are priced by `unit.matrix_cost(words)` (probe 11 and the
rows of section 8): one word a cycle for `MVMUL`, `ELWMUL`, `ELWADD`, `MOVA2D`,
`MOVB2D`; a word adding into a `Dst` block waits until 6 cycles after that block's last
write (K words apart: max(1, 6 / K) cycles a word; 6 or more blocks rotating: 1); 8
cycles from the last word to a sync. The moves overwrite and do not wait.
`unit.rotate_blocks(words)` is the schedule rule that follows: each block's words keep
their order (its sum rounds the same) and a block is added to again as late as the
order allows. The library's `matmul_block` and `matmul_block_no_mop` issue the same
words (`matrix.tile_products`): per fidelity phase 16 `MVMUL`, `Dst` blocks 0 .. 7 then
0 .. 7 again, then a `SETRWC` releasing a Src bank; `matrix.block_cost` prices them,
41.0 cycles for one tile product at HiFi2, 73.0 at HiFi4, 24.0 at LoFi, and down to
33.5 a tile and K step at HiFi2 in a 4 x 2 block of 4 K steps.

Against the card (math CPU, between two `tensix_sync()`, less the empty span), cycles a
tile:

| Body | Estimate | Card | Error |
|---|---|---|---|
| SiLU | 1593.6 | 1592 | +0.1% |
| add | 182.6 | 183.5 | -0.5% |
| add, load macro | 91.6 | 93 | -1.5% |
| scale by a constant | 150.4 | 155 | -3.0% |
| scale, load macro | 59.5 | 62 | -4.0% |
| gate `silu(a) * b` | 1657.6 | 1656.5 | +0.1% |
| row norm (a row of 2 tiles), first rules | 753.0 | 771.5 | -2.4% |
| row norm, with interleave and common_values | 677.0 | 689.5 | -1.8% |
| SiLU, resident constants | 1533.6 | 1532 | +0.1% |
| gate, resident constants | 1597.6 | 1597 | +0.0% |
| exp step, accurate (one tile, a per-row operand) | 1113.5 | 1115 | -0.1% |
| exp step at 2e-3 (flash) | 443.2 | 444 | -0.2% |
| softmax step at 2e-3 (3 score tiles and the state) | 2350.0 | 2369 | -0.8% |
| softmax step, accurate | 4950.0 | 5630 | -12% |
| softmax step, + constants held for the step | 2291.0 | 2311 | -0.9% |
| softmax step, + LReg 11 a constant register | 2289.0 | 2308 | -0.8% |
| softmax step, + interleave filling the stall slots | 2015.0 | 2034 | -0.9% |
| softmax step, + max macro | 1939.0 | 2045 | -5.2% |
| softmax step, + row sums on the matrix unit: first part | 1659.0 | 1761 | -5.8% |
| the same, second part (from the products' issue) | 246.0 | 366 | -33% |
| exp step at 2e-3, + the store's address mode | 401.0 | 402 | -0.2% |
| exp2 at 2e-3 (one tile), the clamp against LReg 12 | 478.1 | 478.0 | +0.0% |
| the same, the clamp's `VD` a work register | 510.2 | 511.0 | -0.2% |
| softmax step, the clamp's `VD` a work register: first part | 1777.0 | 1878.5 | -5.4% |
| the same, second part | 246.0 | 368 | -33% |
| `a * rsqrt(s.col())` | 487.4 | 490.0 | -0.5% |
| `sigmoid(a + s.col())` | 1453.5 | 1454.5 | -0.1% |

The accurate softmax step is 26 KB of straight-line code; the 12% is not explained by
the price list (a candidate, not measured: instruction fetch past what the core
holds). The max macro (the hand body's form) saved nothing on the card where the price
list gives it 76 cycles: its 88 load-and-max pairs cost about 3 cycles each either way,
not explained. The second part of the matrix row sums waits for the unpacker of P (a
second copy of P through a buffer), which the price list does not see. The emitted tile
product measured the same span as the library call (1147.0 and 1145.5 cycles a unit,
both bound by the reader's tile reads, not by the 34 words).

The cost of a stream, row or step program covers the vector unit only, but for a wide
row (the chunk form: softmax, RMS norm, layer norm over more than 2 tiles), whose
printed cycles hold the float32 copies of the row into `Dst`, one a tile a pass over
the row (126 cycles each, below), and its fields' tiles beside them. The class's report
gives each call's cycles in microseconds too, at the running clock of 1,350 MHz. A whole
unit also pays the copies into `Dst` and the pack, which the card shows to be most of an
add or a scale.

Measured on the card around the vector unit (a one-core loop of 16 or 32 tiles, the
median of 4 repeats; `experiments/language/tile_cost`, measured 2026-11-18, card 1,
1,350 MHz):

| Term | Cycles (or us) | Measured |
|---|---|---|
| a tile unpacked through SrcA (bfloat16, bfp8_b, bfp4_b, float32) | 45.2 to 45.8 | 2026-11-18, card 1, 1,350 MHz |
| a float32 tile unpacked straight into `Dst` | 125.8 | 2026-11-18, card 1, 1,350 MHz |
| a tile packed: bfloat16 / bfp8_b / bfp4_b / float32 | 33.4 / 35.3 / 34.1 / 49.2 | 2026-11-18, card 1, 1,350 MHz |
| a loop over a body, a bfloat16 tile through SrcA | the body + 34, + about 30 a further tile | 2026-11-18, card 1, 1,350 MHz |
| the same, a float32 tile straight into `Dst` (does not hide behind the body) | the body + 126 to 130 a tile | 2026-11-18, card 1, 1,350 MHz |
| acquire, commit, wait and release with no work | 20.6 | 2026-11-18, card 1, 1,350 MHz |
| a page's turn through unpack, math and pack: one page in flight / two / three | 169.0 / 86.6 / 76.2 (float32, one page: 201.9) | 2026-11-18, card 1, 1,350 MHz |
| unpack / pack / both reconfigured, the same format | +41.3 / +121.2 / +120.9; to another format +131 | 2026-11-18, card 1, 1,350 MHz |
| a product a tile, loop over the products: LoFi / HiFi2 / HiFi4, 1 x 1 x 4 block | 32.4 / 40.8 / 72.8 (the list above: LoFi 24.0, HiFi2 41.0, HiFi4 73.0) | 2026-11-18, card 1, 1,350 MHz |
| the same, 2 x 2 x 4 block | 19.3 / 36.4 / 68.3 | 2026-11-18, card 1, 1,350 MHz |
| a resident float32 field read by `.col()`: the first / the second, a tile | 152 / 283 (its fill 1.06 us) | 2026-11-18, card 1, 1,350 MHz |
| a command's fixed term: 1 core / 8 / 36 | 3.7 / 3.9 / 5.0 us | 2026-11-18, card 1, 1,350 MHz |

The product's operand format (bfloat16, bfp8_b, bfp4_b) does not change its cycles
(HiFi2, 1 x 1 x 4: 40.8 to 41.2). The bodies the price list prices within 4%
on the card are 13 of 17; the small ones are off where the 34-cycle loop
term is a large share: square +20%, add and multiply +11%, maximum -8%, compare and
select -5%.

### What a tile function costs

A rule that predicts a command's microseconds from the printed cycles (`experiments/language/tile_cost`,
measured 2026-11-18, card 1, 1,350 MHz): a command takes its fixed term F (3.7 to 5.0 us) plus,
for each tile a core streams, the larger of its loop and its bytes at 29.5 GB/s; the
loop is the body + 34 + 30 a further copy through SrcA, or the body + 132 + 130 a
further copy for float32 tiles straight into `Dst`; a field read by `.col()` adds 152
(the first) or 283 (the second) cycles a tile and its fill 1.06 us, or, held in `Dst`
for the stream, 0.72 us a command (below); a wide row adds 126 cycles a tile a pass for
its copies and 20.6 a chunk a pass for its syncs; a token take of the step form (a state
or a field of rows) pays the turn of two pages in flight (86.6) when the last take was
of another row (the loop over rows inside the loop over chunks), of one (169.0) when it
was of the same row. Predicted against measured, the median of 6 warm commands (the
first is 0.1 to 1.0 us slower):

| Program | Model us | Card us | Error | Measured |
|---|---|---|---|---|
| SiLU, 8 cores x 8 tiles | 12.8 | 13.0 | -1.2% | 2026-11-18, card 1, 1,350 MHz |
| GELU, sigmoid form | 14.7 | 14.9 | -1.1% | 2026-11-18, card 1, 1,350 MHz |
| GELU, erf form, 16 tiles | 36.6 | 36.9 | -0.9% | 2026-11-18, card 1, 1,350 MHz |
| residual SiLU | 13.6 | 14.1 | -3.6% | 2026-11-18, card 1, 1,350 MHz |
| per-channel rows, fields held | 6.5 | 6.9 | -6.5% | 2026-11-18, card 1, 1,350 MHz |
| per-channel columns, fields held | 6.5 | 6.9 | -6.5% | 2026-11-18, card 1, 1,350 MHz |
| shift | 11.4 | 11.3 | +0.9% | 2026-11-18, card 1, 1,350 MHz |
| convolution | 31.2 | 28.7 | +8.6% | 2026-11-18, card 1, 1,350 MHz |
| squares | 5.6 | 5.4 | +2.9% | 2026-11-18, card 1, 1,350 MHz |
| column sums | 11.5 | 13.8 | -17.0% | 2026-11-18, card 1, 1,350 MHz |
| lane sum | 4.4 | 4.2 | +3.8% | 2026-11-18, card 1, 1,350 MHz |
| apply (group norm), fields held | 12.9 | 12.4 | +3.6% | 2026-11-18, card 1, 1,350 MHz |
| attention scores | 5.1 | 5.4 | -4.6% | 2026-11-18, card 1, 1,350 MHz |
| mask and scale | 5.6 | 5.8 | -3.2% | 2026-11-18, card 1, 1,350 MHz |
| weigh | 5.0 | 6.1 | -17.9% | 2026-11-18, card 1, 1,350 MHz |
| softmax | 14.2 | 16.6 | -14.7% | 2026-11-18, card 1, 1,350 MHz |
| RMS norm, values held | 34.7 | 30.6 | +13.4% | 2026-11-18, card 1, 1,350 MHz |
| layer norm, values held | 56.0 | 63.0 | -11.2% | 2026-11-18, card 1, 1,350 MHz |

A field a pushed stream call reads by `.col()` or `.row()` is held: the first call into
each `Dst` half loads its broadcast, the stream's releases keep `Dst`, and two empty
cycles after the stream clear both halves. The cost line says so ("its 2 field
broadcast(s) held in DST, 2 loads a stream"). A field whose tile the vector code stores
over (`SFPSTORE`, or a load macro's address: the macro may store where it loads) is
loaded each call, as is a call whose result is named. The hold took the apply
from 23.2 to 12.4 us, per-channel rows from 9.6 to 6.9 and per-channel columns from
9.0 to 6.9, values unchanged word for word (measured 2026-11-18, card 1, 1,350 MHz).

A row read in passes (more than 2 chunks of 2 tiles) holds its per-row values tile in
`Dst` through its write pass the same way: the row's first 2 chunks load it, its last
2 release `Dst` cleared. That took layer norm from 66.6 to 63.0 us and RMS norm from
33.1 to 30.6, values unchanged word for word (2026-11-18, card 1, 1,350 MHz); 3.6 of
layer norm's 10.9 us over the rule. The rule does not price that tile, so it now
over-predicts RMS norm by 13.4%. A 4-tile row (softmax) is not held.

The convolution's plain read loops one after another go out in one move (their reads
in flight together): 29.9 to 28.7 us, values unchanged word for word (2026-11-18, card
1, 1,350 MHz). The model takes 0.08 us off each loop read in the move before; its loop
term (1.5 us a loop beyond 8, fitted on an earlier build) is now 8.6% over.

10 of the 18 are within 5%. Per-channel rows and columns are off by their held-field
term, one constant fitted across rows and the apply (0.94 and 0.50 us a field). The other misses
are not explained; the suspected causes, none isolated: in column sums and weigh the
second stream's page read does not overlap the first's; in layer norm and softmax a
pass over the row costs more than its 126 cycles a tile, and RMS norm, one pass
fewer, costs less than its rule. Elementwise programs and the norms sit near the SUM of their CPUs'
times, not at the longest of them (SiLU at its bound, GELU erf and RMS norm at the sum).

A recurrence of 13 rows over 16 chunks (two token takes a step, one core) took 143.7 us a
command with one token a buffer and 117.2 us with two (932 to 761 cycles a step, 85 a
take: the turn of two pages in flight); taken over chunks inside rows, 143.2 and 142.2
us (2026-11-18, card 1, 1,350 MHz).

## The gate

An emitted body passes when it computes the same expression as the hand body it
replaces, within a stated tolerance; bit equality is not a goal. The tolerance is the
largest relative error against float64 of the same fp32 inputs, fixed before the run:
2^-23 for one fp32 rounding (add, scale), 1e-6 for SiLU and the gate, 1e-5 for the
norm (a sum of 64 squares, a 23-bit reciprocal square root, two products), and the
error the program states where it states one (2e-3 on P, alpha and l for the softmax
step, as the hand body's exp delivers). The hand bodies' own errors are reported
against the same float64 reference. `@km.tile_function(tolerance=)` is printed with the
body's cost in the class's report; the build does not check it.

For tolerances, not for bit checks: the matrix unit's sum is not one rounding of the
exact sum, and the packer's fp32 to bf16 at round-to-nearest sends ties to the larger
magnitude. A tile product of bf16 operands at HiFi2 is held to 2^-4 against float64
(SrcB's last mantissa bit is multiplied only in phases 2 and 3: about 2^-8 a term).
