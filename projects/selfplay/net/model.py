"""The network in numpy: products on 32 x 32 tiles, 32 positions a tile row. Layers are
(w, b), w (inputs, outputs), ReLU between them: 128 inputs (the player to move's discs,
then the other's); 96 outputs: a logit a square, the value before tanh, 31 unused."""

import numpy as np

TILE = 32
INPUTS, OUTPUTS, VALUE = 128, 96, 64
SIZES = {
    "small": (256, 256),
    "medium": (512, 512),
    "large": (512, 512, 512),
    "card": (255, 255, 255, 255),  # and a unit of 1 a layer: for_card()
}
# Cycles a tile product with float32 sums, blocks of 2 x 2 x 4 tiles
# (experiments/language/tile_cost).
PRODUCT_CYCLES = {"HiFi2": 36.4, "HiFi4": 68.3}
TILE_BYTES = {"bfloat16": 2048, "bfp8_b": 1088}


def cost(hidden):
    """Tile products of one evaluation of 32 positions, and the weights' tiles."""
    widths = [-(-w // TILE) for w in (INPUTS, *hidden, OUTPUTS)]
    products = sum(a * b for a, b in zip(widths, widths[1:]))
    return products, products + sum(widths[1:])  # a row of bias tiles a layer


def load(path):
    """A saved network: arrays w0, b0, w1, b1, ..."""
    with np.load(path) as z:
        return [(z[f"w{i}"], z[f"b{i}"]) for i in range(len(z.files) // 2)]


def save(path, layers):
    names = {f"w{i}": w for i, (w, _) in enumerate(layers)}
    np.savez(path, **names, **{f"b{i}": b for i, (_, b) in enumerate(layers)})


def features(positions):
    """Positions (n, 4 uint32) as (n, 128) zeros and ones, float32."""
    raw = np.ascontiguousarray(positions, "<u4").view(np.uint8)
    return np.unpackbits(raw, axis=1, bitorder="little").astype(np.float32)


def forward(positions, layers):
    """The values (n) and logits (n, 64) in float32."""
    x = features(positions)
    for w, b in layers[:-1]:
        x = np.maximum(x @ w + b, 0)
    w, b = layers[-1]
    y = x @ w + b
    return np.tanh(y[:, VALUE]), y[:, :VALUE]


# ---- the card's arithmetic -----------------------------------------------------------


def to_bfloat16(x):
    """Rounded to bfloat16's 8 significant bits, half to even, as float32."""
    m, e = np.frexp(np.asarray(x, np.float64))
    return np.ldexp(np.rint(np.ldexp(m, 8)), e - 8).astype(np.float32)


def bits(x):
    """The 16 bits of values already rounded to bfloat16."""
    return (np.ascontiguousarray(x, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def to_bfp8_b(x):
    """Rows of 16 values that share their largest exponent, 7 bits each."""
    rows = np.asarray(x, np.float64).reshape(-1, 16)
    _, e = np.frexp(np.abs(rows).max(1, keepdims=True))
    units = np.clip(np.rint(np.ldexp(rows, 7 - e)), -127, 127)
    return np.ldexp(units, e - 7).astype(np.float32).reshape(np.shape(x))


def cut(x, digits):
    """The top `digits` significant bits, the rest dropped: what a fidelity uses."""
    m, e = np.frexp(x)
    return np.ldexp(np.trunc(np.ldexp(m, digits)), e - digits).astype(np.float32)


def weight_tiles(layers, dtype="bfloat16"):
    """The weights as the card holds them, (tiles, 32, 32): each layer's K rows of N
    tiles in row-major order, then N bias tiles, the bias in row 0."""
    rounded = to_bfloat16 if dtype == "bfloat16" else to_bfp8_b
    out = []
    for w, b in layers:
        rows, columns = w.shape[0] // TILE, w.shape[1] // TILE
        tiles = w.reshape(rows, TILE, columns, TILE).transpose(0, 2, 1, 3)
        out.append(rounded(tiles.reshape(-1, TILE, TILE)))
        bias = np.zeros((columns, TILE, TILE), np.float32)
        bias[:, 0] = b.reshape(columns, TILE)
        out.append(to_bfloat16(bias))
    return np.concatenate(out)


def emulate(positions, tiles, hidden, fidelity="HiFi2"):
    """forward() as the card computes it from weight_tiles(): bfloat16 between layers,
    the weight in SrcB and the bits the fidelity multiplies, float32 sums."""
    x = features(positions)
    digits = 7 if fidelity == "HiFi2" else 8
    widths = [w // TILE for w in (INPUTS, *hidden, OUTPUTS)]
    at = 0
    for layer, (rows, columns) in enumerate(zip(widths, widths[1:])):
        w = tiles[at : at + rows * columns].reshape(rows, columns, TILE, TILE)
        w = w.transpose(0, 2, 1, 3).reshape(rows * TILE, columns * TILE)
        b = tiles[at + rows * columns : at + (rows + 1) * columns, 0].reshape(-1)
        at += (rows + 1) * columns
        x = x @ cut(w, digits) + b
        if layer < len(hidden):
            x = to_bfloat16(np.maximum(x, 0))
    return to_bfloat16(np.tanh(x[:, VALUE])), to_bfloat16(x[:, :VALUE])


CENTRE = (27, 28, 35, 36)  # taken from the start: never a move
COLUMNS = [*(s for s in range(64) if s not in CENTRE), VALUE]


def for_card(layers):
    """othello.py's weights: products alone, with answers of 60 logits times 256 and the
    value times 512, which the search takes as whole numbers. A layer has a unit more,
    always 1, whose weights are the next layer's biases; in the inputs that 1 is square
    27, which one of the players always holds."""
    made = []
    for i, (w, b) in enumerate(layers):
        if i == 0:
            w = w.copy()
            w[[27, 64 + 27]] += b
            one = np.zeros((len(w), 1), np.float32)
            one[[27, 64 + 27]] = 1
        else:
            w = np.concatenate([w, b[None]])
            one = np.eye(len(w), dtype=np.float32)[:, -1:]
        if i == len(layers) - 1:
            w = w[:, COLUMNS] * np.array([256] * 60 + [512], np.float32)
        else:
            w = np.concatenate([w, one], 1)
        made.append(to_bfloat16(w))
    return made


def evaluator(layers):
    """The card's player as the games take it, its products at HiFi2: positions ->
    (values before tanh, logits), bfloat16 bits."""
    weights = [cut(w, 7) for w in for_card(layers)]

    def evaluate(positions):
        x = features(positions)
        for w in weights[:-1]:
            x = to_bfloat16(np.maximum(x @ w, 0))
        x = x @ weights[-1]
        logits = np.zeros((len(x), 64), np.float32)
        logits[:, COLUMNS[:-1]] = x[:, :60] / 256
        return bits(to_bfloat16(x[:, 60] / 512)), bits(to_bfloat16(logits))

    return evaluate
