"""A batch method's matrices on the host: its products and tile functions in numpy,
each kept between two lines in the format a core keeps it in."""

import math
import types

import numpy as np

from komorebi import formats
from komorebi.device.tensor import Tensor
from komorebi.dsl import compiler
from komorebi.dsl import program as made
from komorebi.dsl.compile import shared
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.batch import refused_here
from komorebi.dsl.threads.front import HALF
from komorebi.dsl.tile import trace
from komorebi.dsl.tile.ir import Block, KernelIR, Node, PlanError
from komorebi.errors import ProgramError
from komorebi.program import description

COMPARE = {
    "gt": np.greater, "lt": np.less, "ge": np.greater_equal, "le": np.less_equal,
    "eq": np.equal, "ne": np.not_equal,
}  # fmt: skip
# What a tile function does to each value by itself, by its node's kind.
LANES = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "max": np.maximum,
    "min": np.minimum,
    "neg": np.negative,
    "abs": np.abs,
    "exp": np.exp,
    "exp2": np.exp2,
    "sigmoid": lambda x: 1 / (1 + np.exp(-x)),
    "silu": lambda x: x / (1 + np.exp(-x)),
    "tanh": np.tanh,
    "erf": np.vectorize(math.erf, otypes=[np.float32]),
    "log": np.log,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: 1 / np.sqrt(x),
    "recip": lambda x: 1 / x,
    "relu": lambda x: np.maximum(x, 0),
    "square": np.square,
}


def in_tiles(name, matrix, values, every=False):
    """`values` of matrix `name` as its tiles take them: rounded, zeros around them;
    `every`: the one row in each row of the tiles."""
    values = np.asarray(values, np.float32)
    if values.shape != matrix.shape:
        raise ProgramError(
            f"{name}: an array of shape {matrix.shape}, got {values.shape}"
        )
    values = values.reshape(matrix.rows, -1)
    if matrix.format.dtype == "bfloat16":  # half to even
        values = formats.bf16_values(formats.bf16_bits(values))
    padded = np.zeros([32 * n for n in matrix.tiles], np.float32)
    padded[: 32 if every else matrix.rows, : matrix.columns] = values
    return padded


class Matrix:
    """A matrix of a program on the host: its values as its format keeps them."""

    def __init__(self, name, matrix):
        self.name, self.matrix = name, matrix
        self.write(np.zeros(matrix.shape, np.float32))

    def write(self, values):
        padded = in_tiles(self.name, self.matrix, values)
        dtype = self.matrix.format.dtype
        raw, shape = formats.to_bytes(padded, dtype, "tile")
        kept = formats.from_bytes(raw, shape, dtype, "tile")
        self.kept = kept[: self.matrix.rows, : self.matrix.columns]

    def read(self):
        return self.kept.reshape(self.matrix.shape).copy()


def compiled(lowered, folder, matrices):
    """Compiles the batch method's lines as a make on a card does, which refuses what a
    core does not do; `folder` threads.hpp's, `matrices` the program's by name."""
    cls = lowered.batch_class(description.Program, folder, ())
    made.prepare(cls)
    tensors = {
        name: unbacked(matrices[name].matrix) for name in lowered.batch[1].weights
    }
    with refused_here():
        shared.attempted(
            cls.__name__,
            lambda step: compiler.compile_class(cls, {}, tensors, step=step),
        )


def unbacked(matrix):
    """A matrix's tensor as the compiler reads one: its shape, no memory."""
    page = formats.tile_bytes(matrix.format.dtype)
    buffer = types.SimpleNamespace(
        address=0, page_size=page, aligned_page_size=page, accessor_args=lambda: [0, 0]
    )
    shape = [32 * n for n in matrix.tiles]
    return Tensor(buffer, shape, matrix.format.dtype, "tile")


def packed(values):
    """fp32 sums as a core packs them to bfloat16: half away from zero."""
    bits = np.asarray(values, np.float32).view(np.uint32)
    return ((bits + np.uint32(0x8000)) & np.uint32(0xFFFF0000)).view(np.float32)


class Answers:
    """A batch method's answers to its questions' rows, by the lines the `batch` (a
    Batch) noted and the `states` of the program."""

    def __init__(self, batch, states):
        self.batch, self.states = batch, states
        self.traced = {
            product.made: self.trace(product, product.through)
            for product in batch.products
            if product.through is not None
        }

    def trace(self, product, function):
        """(the node of its parameter, of its result) of a tile function of one matrix;
        a function that does more than one value's work is refused."""
        given = Node("given")
        ir = KernelIR(function.name, [], [], {})
        try:
            with trace.Tracer(ir):
                made = trace._node(function.function(Block(given)))
        except PlanError as error:
            self.refuse(product, function, str(error))
        waiting = [made]
        while waiting:
            node = waiting.pop()
            if node.kind not in (*LANES, "where", "const", "given"):
                self.refuse(product, function, f"{node.kind} at {node.line}")
            waiting += node.args
        return given, made

    def refuse(self, product, function, why):
        self.batch.refuse(
            product.node,
            f"on the host {function.name} is worked out value by value, and it is not "
            f"of that kind: {why}",
            "run it on a card, or for the host derive a class that writes "
            f"{self.batch.name} without @km.{spelling('batch_questions')}, one "
            "question to its answer",
        )

    def through(self, traced, values):
        """`values` through a traced tile function, each step rounded to fp32."""
        given, made = traced
        known = {id(given): values}

        def of(node):
            if id(node) not in known:
                known[id(node)] = np.asarray(work(node), np.float32)
            return known[id(node)]

        def work(node):
            if node.kind == "const":
                return node.attrs["value"]
            args = [of(each) for each in node.args]
            if node.kind == "where":
                left, right, *either = args
                return np.where(COMPARE[node.attrs["compare"]](left, right), *either)
            return LANES[node.kind](*args)

        return np.broadcast_to(of(made), values.shape)

    def __call__(self, words):
        """The answers' words, a row a question, to the rows' `words`."""
        kind = self.batch.row_kind
        if kind.element is HALF:
            rows = formats.bf16_values(words.view(np.uint16)[:, : kind.count])
        else:
            rows = formats.bf16_values(formats.bf16_bits(words.view(np.float32)))
        fields = {self.batch.filled: rows}
        with np.errstate(all="ignore"):  # an inf or a NaN is a value, as on a core
            for product in self.batch.products:
                weights = self.states[product.weights].kept
                sums = fields[product.left].astype(np.float64) @ weights
                if product.bias:
                    sums = sums + self.states[product.bias].kept
                made = sums.astype(np.float32)
                if product.made in self.traced:
                    made = self.through(self.traced[product.made], made)
                last = product.made == self.batch.answer
                fields[product.made] = made if last else packed(made)
        return np.ascontiguousarray(fields[self.batch.answer], np.float32)
