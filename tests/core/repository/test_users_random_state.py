"""The package draws nothing from the generators a user seeds: Python's, numpy's and
torch's global ones (no card)."""

import ast
from pathlib import Path

import pytest

import komorebi

OWN = {  # a generator of one's own
    "random": {"Random", "SystemRandom"},
    "numpy.random": {"default_rng", "Generator", "PCG64", "SeedSequence"},
}
DRAWS = {"manual_seed", "seed", "rand", "randn", "randint", "randperm", "bernoulli"}
DRAWS |= {"normal", "multinomial", "rand_like", "randn_like", "randint_like"}


def dotted(node, names):
    """`np.random.rand` as "numpy.random.rand", by the file's imports; else ""."""
    if isinstance(node, ast.Name):
        return names.get(node.id, "")
    if isinstance(node, ast.Attribute):
        base = dotted(node.value, names)
        return base and f"{base}.{node.attr}"
    return ""


def global_draws(text):
    """The lines of `text` that call one of the global generators."""
    tree, names = ast.parse(text), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for each in node.names:
                top = each.name.partition(".")[0]
                names[each.asname or top] = each.name if each.asname else top
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for each in node.names:
                names[each.asname or each.name] = f"{node.module}.{each.name}"
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        module, _, name = dotted(node.func, names).rpartition(".")
        own = any(word.arg == "generator" for word in node.keywords)
        drawn = module == "torch" and name in DRAWS and not own
        if drawn or (module in OWN and name not in OWN[module]):
            found.append(node.lineno)
    return found


@pytest.mark.parametrize(
    "line, found",
    [
        ("import random\nrandom.getrandbits(8)", [2]),
        ("from random import randrange as r\nr(8)", [2]),
        ("import random\nrandom.Random(1).random()", []),
        ("import numpy as np\nnp.random.rand(3)", [2]),
        ("import numpy as np\nnp.random.default_rng(0).random()", []),
        ("import torch\ntorch.randn(3)", [2]),
        ("import torch\ntorch.randn(3, generator=own)", []),
    ],
)
def test_the_scan_tells_a_global_generator_from_an_own_one(line, found):
    assert global_draws(line) == found


def test_no_module_draws_from_a_generator_the_user_seeds():
    folder = Path(komorebi.__file__).parent
    found = [
        f"{path.relative_to(folder)}:{line}"
        for path in sorted(folder.rglob("*.py"))
        for line in global_draws(path.read_text())
    ]
    assert not found, f"use secrets, or a generator of its own: {', '.join(found)}"
