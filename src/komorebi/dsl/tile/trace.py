"""The tile-level syntax: the functions and proxy values a kernel body calls while it
is traced. Each call records a node of the tile IR (komorebi.dsl.tile.ir); nothing
runs on a device here. Moved from Kohaku-TT's `dsl/tile/trace.py` (same owner,
Apache 2.0) with its names changed.
"""

import functools
import operator

from komorebi.dsl.tile.ir import (
    BF16,
    F32,
    SAID,
    Block,
    Grid,
    Int,
    Node,
    PlanError,
    Range,
    Store,
    TensorParam,
    ValueParam,
    View,
    as_int,
    caller_line,
    fail,
    imin,
)

bf16, f32 = BF16, F32
_STACK = []


def tracing():
    """True inside a trace (a tile function's body being recorded)."""
    return bool(_STACK)


def _ir():
    if not _STACK:
        fail("tile.load, tile.store and tile.grid belong inside a traced kernel body")
    return _STACK[-1]


class Tensor:
    """Annotation of an input tensor of a kernel."""


class Out:
    """Annotation of an output tensor: its sizes and dtype are those of the first
    input unless the call names `out_dtype`."""


class Runtime:
    """Annotation of a runtime value, ``tile.Runtime[float]`` or
    ``tile.Runtime[int]``: a new value compiles nothing."""

    def __class_getitem__(cls, item):
        return _Typed(cls, item)


class Static:
    """Annotation of a value fixed per kernel class, ``tile.Static[int]``."""

    def __class_getitem__(cls, item):
        return _Typed(cls, item)


class _Typed:
    def __init__(self, kind, item):
        self.kind, self.item = kind, item


class Auto:
    """Candidates of a static value: the first whose program verifies and fits L1."""

    def __init__(self, *candidates):
        if not candidates:
            raise ValueError("komorebi.dsl.tile: auto() needs a candidate")
        self.candidates = candidates

    def __repr__(self):
        return f"auto{self.candidates}"


def auto(*candidates):
    """A static default tried in the order of `candidates`."""
    return Auto(*candidates)


class _Tiles:
    def __init__(self, tensor):
        self.tensor = tensor

    def __getitem__(self, at):
        if isinstance(at, slice):
            if at.start is None or at.stop is None:
                fail("a run of tiles is x.tiles[a:b] or x.tiles[a:b:step]")
            lo, hi = as_int(at.start), as_int(at.stop)
            step = None if at.step in (None, 1) else as_int(at.step)
            return View(self.tensor, "flat", lo, (lo, hi), step)
        if not isinstance(at, tuple):
            return View(self.tensor, "tile", as_int(at))
        if len(at) != 2:
            fail(
                "a view is x.tiles[t], x.tiles[r, :], x.tiles[r, c] or x.tiles[r, a:b]"
            )
        row, col = at
        if isinstance(row, slice) and col == slice(None):
            if row.start is None or row.stop is None or row.step not in (None, 1):
                fail("a block of tile rows is x.tiles[a:b, :]")
            lo, hi = as_int(row.start), as_int(row.stop)
            return View(self.tensor, "rows", lo, (lo, hi))
        if col == slice(None):
            return View(self.tensor, "row", as_int(row))
        if isinstance(col, slice):
            if col.step not in (None, 1) or col.start is None or col.stop is None:
                fail("a column range of tiles is a:b with no step")
            cols = (as_int(col.start), as_int(col.stop))
            return View(self.tensor, "cols", as_int(row), cols)
        return View(self.tensor, "at", as_int(row), (as_int(col), as_int(col) + 1))


class TensorProxy:
    """A tensor while the kernel is traced: `x.tiles[...]`, `x.dtype`."""

    def __init__(self, param):
        self.param = param
        self.tiles = _Tiles(param)

    @property
    def dtype(self):
        """The tensor's dtype in this kernel class."""
        return self.param.dtype

    @property
    def name(self):
        return self.param.name


def _tensor(x):
    if not isinstance(x, TensorProxy):
        fail(f"{x!r} is not a tensor of the kernel")
    return x.param


def num_tiles(x, dim=None):
    """Tiles of `x` (the last two dims padded to 32): all of them, or along `dim`
    (-1: tiles per row, -2: tile rows over every leading dim)."""
    if dim is None:
        return Int("size", value=("tiles", _tensor(x).name, None))
    if dim in (-1, 1):
        return Int("size", value=("row_tiles", _tensor(x).name, None))
    if dim in (-2, 0):
        return num_tile_rows(x)
    fail("num_tiles takes dim -1 or -2")


def num_tile_rows(x):
    """Tile rows of `x`: 32 rows of the last dim's width, leading dims folded in."""
    return Int("size", value=("tile_rows", _tensor(x).name, None))


def size(x, dim):
    """Size `dim` of tensor `x`: a runtime value."""
    return Int("size", value=("size", _tensor(x).name, int(dim)))


def cdiv(a, b):
    """(a + b - 1) // b."""
    return (as_int(a) + as_int(b) - 1) // as_int(b)


def grid(count, block=1, group=None):
    """Units 0 .. count - 1 split over cores, `block` at a time: `for t in
    tile.grid(n):`. `group=g`: each unit (a tile row) runs on g cores, each taking a
    slice of the row's tiles (1: one core per row; None: the plan picks). The body
    runs once, with the unit as a symbolic value."""
    ir = _ir()
    if ir.grid is not None:
        fail("one tile.grid per kernel")
    for name, value in (("block", block), ("group", 1 if group is None else group)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            fail(f"a grid's {name} is a static int >= 1, not {value!r}")
    ir.grid = Grid(as_int(count), block, line=caller_line())
    ir.grid.group = group
    yield ir.grid.unit


class Grid2d:
    """Units (i, j) of `rows` x `cols`: `for i, j in g.units():`."""

    def __init__(self, ir):
        self.ir = ir

    def units(self):
        """Yields the unit (row i, column j) once, as symbolic values."""
        yield Int("unit", value="i"), Int("unit", value="j")

    @property
    def row(self):
        """The units of one grid row (i fixed): `share=g.row`."""
        return "row"

    @property
    def col(self):
        """The units of one grid column (j fixed): `share=g.col`."""
        return "col"


def grid2d(rows, cols):
    """A 2-D grid of units (i, j): `for i, j in tile.grid2d(rows=R, cols=C).units():`.
    Units sharing a column j run on the same cores, which keep j's weights."""
    ir = _ir()
    if ir.grid is not None:
        fail("one tile.grid per kernel")
    ir.grid = Grid(as_int(rows), 1, line=caller_line())
    ir.grid.cols = as_int(cols)
    return Grid2d(ir)


def range(count):
    """A device loop `for k in tile.range(n):` (n a runtime integer); its body runs
    once while tracing, with `k` symbolic."""
    ir = _ir()
    if ir.grid is None or ir.loop is not None:
        fail("tile.range sits inside the grid loop, one level deep")
    var = Int("loop", value="k")
    ir.loop = Range(as_int(count), var, caller_line())
    yield var


class Accumulator(Block):
    """A sum kept in the registers across a tile.range loop: `acc += a @ b`."""

    __slots__ = ("shape",)

    def __init__(self, shape):
        super().__init__(Node("acc", (), {"shape": tuple(shape)}))
        self.shape = tuple(shape)

    def __iadd__(self, value):
        ir = _ir()
        node = _node(value)
        if node.kind != "matmul":
            fail("an accumulator adds products: acc += a @ b")
        if ir.loop is None:
            fail("acc += a @ b sits inside a tile.range loop")
        if ir.accumulate is not None:
            fail("one accumulation per kernel")
        ir.accumulate = (self.node, node)
        return self


def accumulator(shape, dtype=F32):
    """A (rows, cols) block of fp32 sums in the destination registers."""
    if dtype != F32:
        fail("an accumulator is fp32")
    if len(shape) != 2 or shape[0] != 1 or not 1 <= shape[1] <= 4:
        fail("accumulators are (1, n) blocks with n <= 4 (the fp32 registers)")
    return Accumulator(shape)


def load(view, pad=None, share=None):
    """A block read from DRAM: `view` is x.tiles[t] or x.tiles[r, :]; `pad` declares
    the value past a ragged edge (reductions need it); `share=g.col` (or `g.row`):
    the units of a grid column (row) take the block one core read and multicast."""
    _check_view(view)
    if view.tensor.output:
        fail(f"{view.tensor.name} is an output; it is stored, not loaded")
    if share not in (None, "row", "col"):
        fail("share= is g.row or g.col of the kernel's tile.grid2d")
    ir = _ir()
    if share is not None and ir.grid is not None and ir.grid.cols is None:
        fail("share= names the cores of a tile.grid2d row or column")
    return Block(Node("load", (), {"view": view, "pad": pad, "share": share}))


def resident(view):
    """A block read once per core and kept for the whole kernel (a weight row)."""
    _check_view(view)
    if view.index.device:
        fail("a resident view is the same on every unit (no unit in its index)")
    return Block(Node("resident", (), {"view": view}))


def store(view, value):
    """Writes block `value` to `view` of an output tensor."""
    _check_view(view)
    if not view.tensor.output:
        fail(f"{view.tensor.name} is an input; a kernel stores into tile.Out tensors")
    ir = _ir()
    if ir.grid is None:
        fail("tile.store belongs inside the tile.grid loop")
    ir.stores.append(Store(view, _node(value), caller_line()))


def _check_view(view):
    if not isinstance(view, View):
        fail(f"{view!r} is not a view: write x.tiles[...]")


WHERE = "km.where(a > b, x, y)"


class Comparison:
    """`a > b` (and `<`, `>=`, `<=`, `==`, `!=`) of blocks or a block and a number:
    the first argument of `where`, and nothing else."""

    __slots__ = ("kind", "a", "b")

    def __init__(self, kind, a, b):
        self.kind, self.a, self.b = kind, a, b

    def __bool__(self):
        fail(
            "a comparison of tiles has no Python truth value (no if, and, or, "
            f"chained comparison): pick by it with {WHERE}"
        )


def _refused(self, *args):
    fail(f"a comparison of tiles is a lane test, not a value: write {WHERE}")


for _name in ("add", "sub", "mul", "truediv", "matmul"):
    setattr(Comparison, f"__{_name}__", _refused)
    setattr(Comparison, f"__r{_name}__", _refused)
Comparison.__neg__ = Comparison.__abs__ = _refused


def _node(value):
    """`value` (a Block, a number, a runtime value or an Int size) as a Node."""
    if isinstance(value, Block):
        return value.node
    if isinstance(value, Comparison):
        fail(f"a comparison of tiles is a lane test, not a value: write {WHERE}")
    if isinstance(value, ValueParam):
        if value.kind != "float":
            return Node("size", (), {"value": Int("param", value=value.name)})
        return Node("param", (), {"value": value})
    if isinstance(value, Int):
        if value.device:
            fail("a block operand is a host value, not one of the unit")
        return Node("size", (), {"value": value})
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Node("const", (), {"value": float(value)})
    fail(f"{value!r} is not a block, a number or a runtime value")


def _op(kind, *args, **attrs):
    return Block(Node(kind, [_node(a) for a in args], attrs))


def _binary(kind, swap=False):
    def method(self, other):
        if isinstance(other, TensorProxy):
            return NotImplemented
        return _op(kind, other, self) if swap else _op(kind, self, other)

    return method


def _slice(self, at):
    """`blk[..., lo:hi]` or `blk[:, lo:hi]`: columns lo .. hi - 1 of a row block."""
    if (
        not isinstance(at, tuple)
        or len(at) != 2
        or at[0] not in (Ellipsis, slice(None))
    ):
        fail("a block slice is blk[..., lo:hi] along the last dim")
    cut = at[1]
    if not isinstance(cut, slice) or cut.step not in (None, 1):
        fail("a block slice is blk[..., lo:hi] with no step")
    lo = as_int(0 if cut.start is None else cut.start)
    hi = None if cut.stop is None else as_int(cut.stop)
    return Block(Node("slice", [self.node], {"lo": lo, "hi": hi}))


Block.__add__ = _binary("add")
Block.__radd__ = _binary("add", True)
Block.__sub__ = _binary("sub")
Block.__rsub__ = _binary("sub", True)
Block.__mul__ = _binary("mul")
Block.__rmul__ = _binary("mul", True)
Block.__truediv__ = _binary("div")
Block.__matmul__ = _binary("matmul")
Block.__rtruediv__ = _binary("div", True)
Block.__neg__ = lambda self: _op("neg", self)
Block.__abs__ = lambda self: _op("abs", self)
Block.__getitem__ = _slice
Block.__bool__ = lambda self: fail(
    f"a block has no Python truth value: use {WHERE} / km.maximum"
)


def _power(self, n):
    if not isinstance(n, int) or not 1 <= n <= 8:
        fail(f"x ** {n!r}: n is a whole number from 1 to 8", way=POWER_WAY)
    return functools.reduce(operator.mul, [self] * n)


class NotOfABlock(PlanError, AttributeError):
    """A method of a torch tensor or a numpy array, asked of a block."""


#: What is written for a torch function in a tile function, by its name.
WRITTEN = {
    **{
        name: f"km.{name}(x)"
        for name in (
            *("exp", "exp2", "log", "sqrt", "rsqrt", "reciprocal", "sigmoid", "silu"),
            *("tanh", "erf", "relu", "square", "floor"),
        )
    },
    **{name: f"km.{name}(a, b)" for name in ("maximum", "minimum")},
    **{"where": "km.where(a > b, x, y)", "abs": "abs(x)", "neg": "-x", "pow": "x ** 2"},
    **{"add": "a + b", "sub": "a - b", "mul": "a * b", "div": "a / b"},
    "gelu": "0.5 * x * (1 + km.erf(x * 0.70710678))",
    "sum": "km.reduce_sum(row).col() in a class whose stream gives rows",
}


POWER_WAY = "write km.sqrt(x), km.reciprocal(x), or km.exp(km.log(x) * n) for x > 0"


def _way(name):
    """What is written for the torch function `name`."""
    written = WRITTEN.get(name)
    return f"write {written}" if written else "make it of km's functions"


def _method(self, name):
    if name.startswith("__"):
        raise AttributeError(name)
    error = NotOfABlock(
        f"{SAID}what a tile function is given has no .{name} (at {caller_line()})"
    )
    error.way = _way(name)
    raise error


def _torch_function(cls, function, types, args=(), kwargs=None):
    name = getattr(function, "__name__", str(function))
    fail(
        f"torch's {name} takes tensors, not what a tile function is given",
        way=_way(name),
    )


Block.__pow__ = _power
Block.__getattr__ = _method
Block.__torch_function__ = classmethod(_torch_function)
Block.__float__ = lambda self: fail(
    "a tile function runs once, to be read: an element has no value in it yet, for "
    "float(x) or math's functions",
    way="write km.exp(x) and its like, and km.where(a > b, x, y) for a choice",
)


def _compare(kind):
    def method(self, other):
        if isinstance(other, TensorProxy):
            return NotImplemented
        return Comparison(kind, self, other)

    return method


Block.__gt__, Block.__lt__ = _compare("gt"), _compare("lt")
Block.__ge__, Block.__le__ = _compare("ge"), _compare("le")
Block.__eq__, Block.__ne__ = _compare("eq"), _compare("ne")
Block.cast = lambda self, dtype: _op("cast", self, dtype=_dtype(dtype))
Block.all = lambda self: _op("all", self)
Block.all.__doc__ = "A per-unit value (a whole-block reduction) over every element."
Block.each = lambda self, k: _op("each", self, k=as_int(k))
Block.each.__doc__ = (
    "Tile j of the stored run reads tile j // k of this block (per-channel values)."
)
Block.T = property(lambda self: _op("transpose", self))
Block.T.__doc__ = "The block transposed: the right operand of `q @ k.T`."
Block.row = lambda self: _op("row", self)
Block.col = lambda self: _op("col", self)
Block.tile = lambda self, k: _op("tile", self, index=as_int(k))
Block.tile.__doc__ = (
    "Tile `k` of a row block (k a tile.range variable): a matmul operand."
)
Block.even = property(lambda self: _op("even", self))
Block.odd = property(lambda self: _op("odd", self))
Block.row.__doc__ = "The block's first row repeated over its rows (a row broadcast)."
Block.col.__doc__ = "The block's first column repeated over its columns."


def _dtype(dtype):
    if dtype not in (BF16, F32):
        fail(f"dtype {dtype!r}: the tile level takes tile.bf16 and tile.f32")
    return dtype


def _unary(kind, doc):
    def fn(x):
        return _op(kind, x)

    fn.__name__, fn.__doc__ = kind, doc
    return fn


def _transcendental(kind, doc):
    def fn(x, error=None, over=None, exact_at_zero=False):
        attrs = {} if error is None else {"error": float(error)}
        if over is not None:
            if error is None:
                fail(f"{kind}: an input range is stated with an error")
            attrs["over"] = (float(over[0]), float(over[1]))
        if exact_at_zero:
            attrs["exact_at_zero"] = True
        return _op(kind, x, **attrs)

    fn.__name__, fn.__doc__ = kind, doc
    return fn


exp = _transcendental(
    "exp",
    "e^x on the vector unit; `error`: the relative error the program accepts over "
    "inputs in `over` (lo, hi), the cheapest template meeting it (default accurate); "
    "`exact_at_zero`: 1 exactly at 0 (a factor that must be none when x is 0).",
)
exp2 = _transcendental(
    "exp2",
    "2^x on the vector unit; `error`, `over` as for exp (2e-3 over (-inf, 0]: "
    "Kohaku-TT's flash attention exp).",
)
sigmoid = _unary("sigmoid", "1 / (1 + e^-x) on the vector unit.")
silu = _unary("silu", "x * sigmoid(x) on the vector unit.")
tanh = _transcendental(
    "tanh", "tanh(x) on the vector unit; `error`, `over` as for exp (one template)."
)
erf = _transcendental(
    "erf", "erf(x) on the vector unit; `error`, `over` as for exp (one template)."
)
log = _transcendental(
    "log",
    "The natural log of x > 0 on the vector unit; `error`, `over` as for exp (one "
    "template).",
)
sqrt = _unary("sqrt", "The square root on the vector unit.")
rsqrt = _unary("rsqrt", "1 / sqrt(x) on the vector unit.")
reciprocal = _unary("recip", "1 / x on the vector unit.")
relu = _unary("relu", "max(x, 0).")
square = _unary("square", "x * x.")


def maximum(a, b):
    """The lanewise larger of `a` and `b`."""
    return _op("max", a, b)


def where(cond, a, b):
    """`a` in the lanes where comparison `cond` (`x > y`, `<`, `>=`, `<=`, `==`,
    `!=` of blocks, or a block and a number) holds, `b` elsewhere; the vector unit
    compares in fp32's total order (-0 < +0)."""
    if not isinstance(cond, Comparison):
        fail(f"where's first argument is a comparison of tiles: {WHERE}")
    return _op("where", cond.a, cond.b, a, b, compare=cond.kind)


# |x| from which every float32 is an integer: x + 2^23 - 2^23 rounds below it.
WHOLE = 8388608.0


def floor(x):
    """The largest integer not above `x`, lanewise: x rounded to nearest by the
    2^23 sum (exact below 2^23), less 1 where that is above x; x itself from 2^23 up
    (inf and NaN included)."""
    if not isinstance(x, Block):
        fail(f"floor takes a block, not {x!r}")
    m = where(x < 0.0, -WHOLE, WHOLE)
    r = (x + m) - m
    return where(abs(x) < WHOLE, where(r - x > 0.0, r - 1.0, r), x)


def lagging_max(m, r, lag):
    """A softmax reference allowed to lag: `r` where it exceeds `m` by more than
    `lag` (a static float), else `m`; exp of a score less this reference then stays
    below e^lag (2^lag in base 2). The flash form rescales only when it moves."""
    if isinstance(lag, bool) or not isinstance(lag, (int, float)) or lag < 0:
        fail(f"a lag is a static float >= 0, not {lag!r}")
    return _op("lagmax", m, r, lag=float(lag))


def minimum(a, b):
    """The lanewise smaller of blocks `a` and `b`, or the smaller of two integers of
    the kernel (an Int: e.g. a block's row count, `tile.minimum(B, n - j * B)`)."""
    if all(isinstance(x, (int, Int)) and not isinstance(x, bool) for x in (a, b)):
        return imin(as_int(a), as_int(b))
    return _op("min", a, b)


class Carry(Block):
    """A value carried across the iterations of a tile.range loop: it reads as the
    previous iteration's value (its `init` before the first); `c.next(value)` sets
    the next one. After the loop it reads as the last value."""

    __slots__ = ()

    def next(self, value):
        """Sets the value the next iteration (and the code after the loop) reads."""
        ir = _ir()
        if ir.loop is None:
            fail("carry.next(...) sits inside the tile.range loop")
        if any(c is self.node for c, _ in ir.carries):
            fail("a carried value takes one .next(...) per iteration")
        ir.carries.append((self.node, _node(value)))


def carry(init):
    """A value carried across a tile.range loop, starting at constant `init` in every
    element: `m = tile.carry(-1e30)`, then `m.next(...)` inside the loop."""
    ir = _ir()
    if ir.grid is None or ir.loop is not None:
        fail("tile.carry is made inside the grid loop, before its tile.range")
    if isinstance(init, bool) or not isinstance(init, (int, float)):
        fail("a carry starts at a constant number")
    return Carry(Node("carry", (), {"init": float(init)}))


def mask_scores(s, masks, q, k, keys, causal=0):
    """Score block `s` (query tile rows from head-relative tile row `q`, key tiles
    from `k`) with the scores of keys past `keys` (a ragged last key tile) and, when
    `causal`, of keys after their query set to -1e30: adds one tile of `masks` (see
    komorebi.dsl.tile.score_masks) per score tile."""
    return Block(
        Node(
            "mask",
            [_node(s)],
            {
                "tensor": _tensor(masks),
                "q": as_int(q),
                "k": as_int(k),
                "keys": as_int(keys),
                "causal": int(causal),
            },
        )
    )


# a sum over rows has no lowering; the refusal names the way that builds
ROWS_SUM = "a sum over rows (dim=-2) is not lowered in a tile function"
ROWS_SUM_WAY = (
    "sum the rows by a product with a tile of ones on the left (acc += "
    "self.product(ones, x), fp32 in Dst), then along the row in the row form (row * "
    "0.0 + km.reduce_sum(row, exact=True).col()); tile.md, 'A sum over rows'"
)


def reduce_sum(x, dim=-1, exact=False):
    """The sum of `x` along its last dim, one value per row (a column block: use
    `.col()` to broadcast it back): on the matrix unit (a loaded row, about 19 bits),
    or with `exact=True` in fp32 on the vector unit (any row block)."""
    if dim in (-2, 0):
        fail(ROWS_SUM, way=ROWS_SUM_WAY)
    if dim not in (-1, 1):
        fail("reduce_sum is along the last dim (dim=-1 or 1)")
    return _op("reduce", x, op="sum", exact=bool(exact), dim=-1)


def reduce_max(x, dim=-1, exact=False):
    """The largest value of loaded row `x` along its last dim, one value per row, on
    the matrix unit (rows of whole tiles: padding is not masked), or with
    `exact=True` on the vector unit (any row block)."""
    if dim not in (-1, 1):
        fail("reduce_max is along the last dim (dim=-1 or 1)")
    return _op("reduce", x, op="max", exact=bool(exact), dim=-1)


def reduce_min(x, dim=-1, exact=True):
    """The smallest value of row `x` along its last dim, one value per row, on the
    vector unit (the row form)."""
    if dim not in (-1, 1):
        fail("reduce_min is along the last dim (dim=-1 or 1)")
    if not exact:
        fail("reduce_min is on the vector unit: exact=True")
    return _op("reduce", x, op="min", exact=True, dim=-1)


# what a class writes for a formula's row statistic
ROW_WAY = (
    "in a class a row is read whole, from km.Stream(..., row=WIDE), and its sum is "
    "km.reduce_sum(row, exact=True).col(); tile.md, 'Row form'"
)


def _row(op, x):
    """A statistic of the whole row that each element stands in, the same for all of
    them. Only a formula on whole tensors knows its rows: refused in a class."""
    if _STACK and _STACK[-1] is not None:
        fail(f"row_{op} is of a formula on whole tensors", way=ROW_WAY)
    return _op("row_stat", x, op=op)


def row_sum(x):
    """The sum of `x` over the last dim of a formula's result, for every element."""
    return _row("sum", x)


def row_mean(x):
    """The mean of `x` over the last dim of a formula's result, for every element."""
    return _row("mean", x)


def row_max(x):
    """The largest `x` along the last dim of a formula's result, for every element."""
    return _row("max", x)


def row_min(x):
    """The smallest `x` along the last dim of a formula's result, for every element."""
    return _row("min", x)


class State:
    """A state tile loaded with `load_state`: `st[k]` is per-row value k (k < 4),
    one value per row held as the lanes of slot k of the tile."""

    __slots__ = ("node",)

    def __init__(self, node):
        self.node = node

    def __getitem__(self, k):
        if not isinstance(k, int) or not 0 <= k < STATE_SLOTS:
            fail(f"a state tile has slots 0 .. {STATE_SLOTS - 1}, not {k!r}")
        return Block(Node("slot", (self.node,), {"slot": k}))


STATE_SLOTS = 4  # per-row values a state tile holds (a word takes the last slot)


def load_state(view):
    """A state tile read as per-row values (see State): `view` is x.tiles[t]."""
    _check_view(view)
    if view.kind != "tile":
        fail("a state tile is one tile: x.tiles[t]")
    return State(load(view).node)


def word_max(x):
    """Per-row value `x` reduced to one word, the largest over the tile's rows (> 0
    when any row's is): stored by store_state(word=...), read by a core as a word."""
    return _op("word", x, op="max")


def store_state(view, values, word=None):
    """Writes per-row values `values` (slots 0 ..) and the word `word` (from
    word_max, in the last slot) as one state tile of output `view`."""
    values = list(values)
    if len(values) > STATE_SLOTS - (word is not None):
        fail("a state tile holds 4 per-row values, or 3 and a word")
    args = [_node(v) for v in values] + ([] if word is None else [_node(word)])
    if word is not None and args[-1].kind != "word":
        fail("word= takes tile.word_max(...)")
    store(view, Block(Node("state", tuple(args), {"word": word is not None})))


def cat(blocks, dim=-1):
    """Row blocks side by side along the last dim (tile-aligned pieces)."""
    if dim not in (-1,):
        fail("tile.cat joins blocks along the last dim (dim=-1)")
    blocks = list(blocks)
    if len(blocks) < 2:
        fail("tile.cat takes two blocks or more")
    return _op("cat", *blocks)


def pairs(even, odd):
    """A block of column pairs: `even` in the even columns, `odd` in the odd ones."""
    return _op("pairs", even, odd)


class Tracer:
    """Records one kernel class: `with Tracer(ir):` around the body's call."""

    def __init__(self, ir):
        self.ir = ir

    def __enter__(self):
        _STACK.append(self.ir)
        return self.ir

    def __exit__(self, *exc):
        _STACK.pop()


__all__ = [
    "Auto",
    "Out",
    "Runtime",
    "Static",
    "Tensor",
    "TensorParam",
    "TensorProxy",
    "Tracer",
    "ValueParam",
    "auto",
    "bf16",
    "cat",
    "cdiv",
    "exp",
    "erf",
    "exp2",
    "f32",
    "floor",
    "grid",
    "lagging_max",
    "load",
    "load_state",
    "log",
    "maximum",
    "minimum",
    "num_tile_rows",
    "num_tiles",
    "pairs",
    "reciprocal",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "relu",
    "resident",
    "row_max",
    "row_mean",
    "row_min",
    "row_sum",
    "rsqrt",
    "sigmoid",
    "silu",
    "size",
    "sqrt",
    "square",
    "store",
    "store_state",
    "tanh",
    "where",
    "word_max",
]
