"""A class's threads run without a card, two ways: its generated C++ over the ranks of a
host program (ranks.cpp), its lines as Python runs them, one thread after another."""

import ast
import builtins
import inspect

import numpy as np

import komorebi as km
from komorebi.dsl import program as made
from komorebi.dsl.compile.source import source_of
from komorebi.dsl.threads.front import F32, Merge, Object
from komorebi.dsl.threads.making import host
from komorebi.dsl.threads.owner import Owner, km_name, returned

host.FLAGS += ["-g", "-Werror"]
host.FLAGS += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]


def on_ranks(cls, thread, count, *args, ranks=3, quota=8, **given):
    """{state: its values} after the run on `ranks` ranks of the host program."""
    made = cls.on_host(ranks=ranks, **given)
    made.live = quota * ranks  # fewer than a make takes: the threads still end
    made.run(thread, count, *args)
    return {name: state.read() for name, state in made.states.items()}


# the lines as Python runs them


class Words(ast.NodeTransformer):
    """The five words with their places' names: `km.emit(self.X[i], v)` becomes
    `km.emit(self, "X", i, v)`, which plain functions can do; a wait a yield of the
    thread it is for."""

    def visit_Call(self, node):
        self.generic_visit(node)
        if km_name(node.func) in ("emit", "ask", "send"):
            place, *values = node.args
            named = [ast.Name("self", ast.Load()), ast.Constant(place.value.attr)]
            node.args = [*named, place.slice, *values]
        if km_name(node.func) == "wait":
            place = node.args[0]
            name = ast.Constant(place.value.attr)
            node = ast.Yield(ast.Tuple([name, place.slice], ast.Load()))
        return ast.fix_missing_locations(node)


class Plain:
    """`km` for the lines in Python: a go is where the thread already is, an emit meets
    its place at once, an answer is the method's."""

    def __init__(self, merges):
        self.merges = merges
        self.me = None  # the thread that runs: its method, its index
        self.sent = {}  # (from, to) -> the values not waited for yet

    def send(self, program, name, index, value):
        self.sent.setdefault((self.me, (name, int(index))), []).append(value)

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


def in_python(cls, thread, count, *args, **given):
    """{state: its values} after threads 0 to count - 1 in Python, one by one, one that
    waits put aside until its value is there."""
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
    plain, going = Plain(owner.merges), []
    for name in thread if isinstance(thread, list) else [thread]:
        function = owner.threads[name].function
        takes = inspect.signature(function).parameters
        kinds = [function.__annotations__[each] for each in list(takes)[2:]]
        given_args = [
            np.float32(a) if k in (float, km.fp32) else np.uint32(a)
            for a, k in zip(args, kinds, strict=True)
        ]
        lines = in_plain_lines(function, plain)
        going += [((name, index), lines, given_args) for index in range(count)]
    with np.errstate(over="ignore"):
        waiting = []
        for me, lines, given_args in going:
            plain.me = me
            ran = lines(program, np.uint32(me[1]), *given_args)
            if inspect.isgenerator(ran):
                waiting.append((me, ran, None))
        while waiting:
            waiting = [one for each in waiting for one in on(plain, *each)]
    return {name: getattr(program, name) for name in owner.placed}


def in_plain_lines(function, plain):
    """The thread as a Python function, its five words those of `plain`."""
    tree, _, _ = source_of(function)
    tree.decorator_list = []
    module = ast.Module([Words().visit(tree)], [])
    scope = dict(function.__globals__)
    scope.update(km=plain, range=lambda *ends: map(np.uint32, builtins.range(*ends)))
    for name, value in list(scope.items()):
        if inspect.isclass(value) and inspect.get_annotations(value):
            scope[name] = Object(value)
    exec(compile(module, inspect.getsourcefile(function), "exec"), scope)
    return scope[function.__name__]


def on(plain, me, ran, source):
    """[the thread again], as far on as the values sent to it lead; [] at its end."""
    plain.me = me
    try:
        if source is None:
            source = next(ran)
        while values := plain.sent.get(((source[0], int(source[1])), me)):
            source = ran.send(values.pop(0))
    except StopIteration:
        return []
    return [(me, ran, source)]
