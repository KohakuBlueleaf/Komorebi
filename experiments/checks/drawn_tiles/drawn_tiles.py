"""Drawn tile expressions of sums, products, negations and constants: the card
against numpy, equal in every element. See README.md.

    python drawn_tiles.py --count 400 --seed 0
"""

import argparse
import importlib.util
import pathlib
import sys

import numpy as np

import komorebi as km

NAMES = "abc"
CONSTANTS = (-3.0, -2.0, -1.0, -0.5, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
A_CLASS = 25  # expressions of one program, a handler each
TILES = 4
SIDE = 32 * TILES
BUILD = pathlib.Path(__file__).resolve().parents[3] / "build" / "drawn_tiles"

HANDLER = """
    @km.tile_function
    def f{k}({names}):
        return {text}

    @km.handler
    def go{k}(self, a: km.Tensor, b: km.Tensor, c: km.Tensor, y: km.Tensor):
        out = km.Stream(y.pages(0, {tiles}), write=True, block=2)
        for {names}t in {streams}:
            out.push(self.f{k}({names}t))
"""


def drawn(dice, operations):
    """The text of an expression of so many sums, differences, products, negations."""
    if operations == 0:
        if dice.random() < 0.25:
            return repr(float(dice.choice(CONSTANTS)))
        return str(dice.choice(list(NAMES)))
    if dice.random() < 0.2:
        return f"-({drawn(dice, operations - 1)})"
    left = int(dice.integers(operations))
    sides = drawn(dice, left), drawn(dice, operations - 1 - left)
    return f"({sides[0]} {dice.choice(['+', '-', '*'])} {sides[1]})"


def expressions(seed, count):
    """`count` different expressions with an operand in each, most of them short:
    one operation a sub-unit is what a load macro takes."""
    dice, found = np.random.default_rng(seed), {}
    while len(found) < count:
        operations = int(dice.choice([1, 2, 3, 4, 5], p=[0.1, 0.5, 0.2, 0.1, 0.1]))
        text = drawn(dice, operations)
        if used(text):
            found[text] = None
    return list(found)


def used(text):
    return [name for name in NAMES if name in text]


def source(texts):
    """A module of one class: a tile function and a handler for each text."""
    parts = ["import komorebi as km\n\n\nclass Drawn(km.Program):"]
    for k, text in enumerate(texts):
        names = used(text)
        streams = [f"km.Stream({n}.pages(0, {TILES}), block=2)" for n in names]
        loop = streams[0] if len(names) == 1 else f"zip({', '.join(streams)})"
        part = HANDLER.format(
            k=k, text=text, names=", ".join(names), streams=loop, tiles=TILES
        )
        for old in (f"for {', '.join(names)}t in", f"({', '.join(names)}t)"):
            part = part.replace(old, old.replace(", ", "t, "))
        parts.append(part)
    return "\n".join(parts)


def class_of(texts, folder, number):
    path = folder / f"drawn_{number}.py"
    path.write_text(source(texts))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module.Drawn


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    dice, shape = np.random.default_rng(args.seed + 1), (32, SIDE)
    given = {n: dice.integers(-7, 8, shape).astype(np.float32) for n in NAMES}
    texts, wrong = expressions(args.seed, args.count), []
    parts = [texts[at : at + A_CLASS] for at in range(0, len(texts), A_CLASS)]
    folder = BUILD / f"{args.seed}_{args.count}"  # the same at a prebuild and its run
    folder.mkdir(parents=True, exist_ok=True)
    classes = [class_of(some, folder, n) for n, some in enumerate(parts)]
    with km.Session() as session:
        tensors = [session.tensor(given[n], "float32", "tile") for n in NAMES]
        tensors.append(session.empty(shape, "float32", "tile"))
        for cls, some in zip(classes, parts, strict=True):
            program = cls(**dict(zip("abcy", tensors)), session=session)
            results = []
            run = session.load(program, deadline=5.0, wait=1.0)
            for k in range(len(some)):
                handler = getattr(cls, f"go{k}")
                run.wait(run.submit(handler, (0, 1), args=tensors, exclusive=True))
                results.append(np.array(session.read(tensors[-1])[0]))
            run.stop()
            wrong += checked(some, results, given)
    for text, found, right in wrong:
        print(f"WRONG {text}: {found:g} where {right:g} is right")
    print(f"{len(texts)} expressions, seed {args.seed}: {len(wrong)} wrong")
    return 1 if wrong else 0


def checked(texts, results, given):
    """The expressions whose result differs from numpy's: (text, found, right)."""
    out = []
    for text, raw in zip(texts, results, strict=True):
        wide = {name: values.astype(np.float64) for name, values in given.items()}
        right = eval(text, {}, wide)
        assert (right == right.astype(np.float32)).all(), text  # exact in float32
        faces = np.frombuffer(raw.tobytes(), np.float32).reshape(1, TILES, 2, 2, 16, 16)
        found = faces.transpose(0, 2, 4, 1, 3, 5).reshape(32, SIDE)
        if (found != right).any():
            at = tuple(np.argwhere(found != right)[0])
            out.append((text, found[at], right[at]))
    return out


if __name__ == "__main__":
    sys.exit(main())
