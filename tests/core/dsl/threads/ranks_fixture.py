"""A class's threads run without a card, two ways: its generated C++ over the ranks of a
host program (ranks.cpp), its lines as Python runs them, one thread after another."""

import ast
import builtins
import inspect
import subprocess
from pathlib import Path

import numpy as np

import komorebi as km
from komorebi.dsl import program as made
from komorebi.dsl.compile.source import source_of
from komorebi.dsl.threads import program
from komorebi.dsl.threads.cut import cut_owner
from komorebi.dsl.threads.front import F32, Merge, Object, fields_of
from komorebi.dsl.threads.moving import Moving
from komorebi.dsl.threads.owner import Owner, km_name, returned
from komorebi.dsl.threads.placement import placements

HERE = Path(__file__).resolve().parent
INCLUDE = HERE.parents[3] / "src" / "komorebi_native" / "include"
FLAGS = ["-std=c++17", "-O1", "-g", "-Wall", "-Werror", "-fno-strict-aliasing"]
CHECKS = ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]


def on_ranks(
    folder,
    cls,
    thread,
    count,
    *args,
    ranks=3,
    place=None,
    copies=None,
    quota=8,
    seed=1,
    **given,
):
    """{state: its values} after the run on `ranks` ranks of the host program."""
    constants, values = made.constants_given(cls, {}, given)
    owner = Owner(cls, constants)
    threads = cut_owner(owner)
    lowered = Moving(owner, threads)
    placed = placements(cls.__name__, owner, ranks, place or {}, copies or {})
    folder = Path(folder)
    (folder / "threads.hpp").write_text(lowered.header(cls.__name__, ranks, placed))
    command = ["g++", *FLAGS, *CHECKS, "-I", str(INCLUDE), "-I", str(folder)]
    built = subprocess.run(
        [*command, str(HERE / "ranks.cpp"), "-o", str(folder / "ranks")],
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    rows = []
    for name, each in placed.items():
        zeros = np.zeros(each.shape, each.dtype)
        rows.append(each.rows(values.get(name, zeros)))
        if each.cxx == "km::Table":
            rows.append(np.tile(each.table(), (ranks, 1)))
    words = program.arguments(threads[thread], count, args)
    method = list(threads).index(thread) + 1
    message = lowered.message_bytes() // 4
    out = [ranks, quota, method, message, seed, len(words), *words, len(rows)]
    parts = [np.array(out, np.uint32)]
    for row in rows:
        parts += [np.array([row.size], np.uint32), row.ravel()]
    np.concatenate(parts).tofile(folder / "in")
    ran = subprocess.run(
        [str(folder / "ranks"), str(folder / "in"), str(folder / "out")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if ran.returncode == 3 and ran.stdout.startswith("fault"):
        _, site, seen = ran.stdout.split()
        raise program.fault(lowered.unit.sites, int(site), int(seen))
    assert ran.returncode == 0, ran.stdout + ran.stderr
    after = np.fromfile(folder / "out", np.uint32)
    status, after = after[: 4 * ranks].reshape(ranks, 4), after[4 * ranks :]
    assert status[:, program.ENDED].sum() == count and not status[:, program.LEFT].any()
    found = {}
    for name, each in placed.items():
        size = ranks * each.part * each.width
        found[name], after = each.values(after[:size].reshape(ranks, -1)), after[size:]
        after = after[ranks * each.count :] if each.cxx == "km::Table" else after
    return found


# the lines as Python runs them


class Words(ast.NodeTransformer):
    """The five words with their places' names: `km.emit(self.X[i], v)` becomes
    `km.emit(self, "X", i, v)`, which plain functions can do."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if km_name(node.func) in ("emit", "ask"):
            place, *values = node.args
            named = [ast.Name("self", ast.Load()), ast.Constant(place.value.attr)]
            node.args = [*named, place.slice, *values]
        return ast.fix_missing_locations(node)


class Plain:
    """`km` for the lines in Python: a go is where the thread already is, an emit meets
    its place at once, an answer is the method's."""

    def __init__(self, merges):
        self.merges = merges

    def __getattr__(self, name):
        return getattr(km, name)

    def go(self, place):
        pass

    def emit(self, program, name, index, value):
        state, merge = getattr(program, name), self.merges.get(name)
        kind = merge.name if isinstance(merge, Merge) else "store"
        if merge is not None and not isinstance(merge, Merge):
            state[index] = merge(program, state[index], value)
            return
        how = {"add": np.add, "min": np.minimum, "max": np.maximum}.get(kind)
        value = np.asarray(value, state.dtype)
        state[index] = value if how is None else how(state[index], value)

    def ask(self, program, name, index, *values):
        kind = returned(getattr(type(program), name))
        found = getattr(program, name)(*values)
        return found if kind is None or hasattr(kind, "count") else typed(kind, found)


def typed(kind, value):
    return np.float32(value) if kind is F32 else np.uint32(value)


def holding(cls):
    """A held class whose objects begin with every field 0."""

    def zero(kind):
        if isinstance(kind, Object):
            return holding(kind.cls)()
        if hasattr(kind, "count"):
            return kind(np.zeros(kind.count))
        return typed(kind, 0)

    def make(*args):
        held = cls.__new__(cls)
        for name, kind in fields_of(cls).items():
            setattr(held, name, zero(kind))
        if "__init__" in vars(cls):
            held.__init__(*args)
        return held

    return make


def in_python(cls, thread, count, *args, **given):
    """{state: its values} after threads 0 to count - 1 in Python, one by one."""
    constants, values = made.constants_given(cls, {}, given)
    owner = Owner(cls, constants)
    program = type("Program", (), dict(owner.helpers))()
    vars(program).update(constants)
    for name, placed in owner.placed.items():
        kind, shape = placed.type, [owner.count(name)]
        shape += [kind.count] if hasattr(kind, "count") else []
        dtype = np.float32 if F32 in (kind, getattr(kind, "element", None)) else "u4"
        zeros = np.zeros(shape, dtype)
        setattr(program, name, np.array(values.get(name, zeros), dtype))
    function = owner.threads[thread].function
    tree, _, _ = source_of(function)
    tree.decorator_list = []
    module = ast.Module([Words().visit(tree)], [])
    scope = dict(function.__globals__)
    scope.update(
        km=Plain(owner.merges),
        range=lambda *ends: map(np.uint32, builtins.range(*ends)),
    )
    for name, value in list(scope.items()):
        if inspect.isclass(value) and inspect.get_annotations(value):
            scope[name] = holding(value)
    exec(compile(module, inspect.getsourcefile(function), "exec"), scope)
    takes = inspect.signature(function).parameters
    kinds = [function.__annotations__[name] for name in list(takes)[2:]]
    given_args = [
        np.float32(a) if k in (float, km.fp32) else np.uint32(a)
        for a, k in zip(args, kinds, strict=True)
    ]
    with np.errstate(over="ignore"):
        for index in range(count):
            scope[thread](program, np.uint32(index), *given_args)
    return {name: getattr(program, name) for name in owner.placed}
