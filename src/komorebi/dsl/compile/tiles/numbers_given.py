"""Numbers given to a tile function: `self.norm(row, 32 * self.WIDE)`. A parameter
whose argument (or default) the build knows as a number is bound before the handler is
lowered: the function is traced with that number, an immediate of its code."""

import ast
import inspect

from komorebi.dsl.compile import expressions, tile_lookup
from komorebi.dsl.compile.source import refuse

OPERATIONS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b,
}


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def local_names(definition):
    """The names a handler's lines give a value of the run: its parameters and what
    it assigns."""
    args = definition.args
    names = {a.arg for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]}
    return names | {
        node.id
        for node in ast.walk(definition)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


def number(frame, node, local):
    """The number an expression is at the build: a literal, a constant of the class or
    of the module, or arithmetic of them; else None."""
    if isinstance(node, ast.Constant):
        return node.value if is_number(node.value) else None
    if expressions.is_class_constant(frame, node):
        if node.attr not in frame.compiled.class_constants:
            expressions.class_constant(frame, node)  # refused: solved later
        value = frame.compiled.class_constants[node.attr]
        return value if is_number(value) else None
    if isinstance(node, ast.Name) and node.id not in local:
        value = frame.plan.get(node.id, frame.names.get(node.id))
        return value if is_number(value) else None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = number(frame, node.operand, local)
        return None if value is None else -value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
        sides = [number(frame, side, local) for side in (node.left, node.right)]
        if None in sides:
            return None
        try:
            return OPERATIONS[type(node.op)](*sides)
        except (ArithmeticError, ValueError) as error:
            refuse(
                frame.where, node, f"`{ast.unparse(node)}`: {error}", "give a number"
            )
    return None


def bind(frame, call, local):
    """The call with its known numbers bound to the function (`tile_function_of` finds
    it on the node) and only its tiles left as arguments."""
    function = tile_lookup.tile_function_of(frame, call)
    if function is None or any(isinstance(arg, ast.Starred) for arg in call.args):
        return
    parameters = list(inspect.signature(function.function).parameters.values())
    names = [p.name for p in parameters]
    given = dict(zip(names, call.args))
    if len(call.args) > len(names) or any(
        k.arg not in names or k.arg in given for k in call.keywords
    ):
        return  # refused where the call is lowered
    given |= {k.arg: k.value for k in call.keywords}
    values = {name: number(frame, node, local) for name, node in given.items()}
    values |= {
        p.name: p.default
        for p in parameters
        if p.name not in given and is_number(p.default)
    }
    values = {name: value for name, value in values.items() if value is not None}
    tiles = [name for name in names if name in given and name not in values]
    if not values or not tiles:
        return
    call.km_function = function.given(values)
    call.args, call.keywords = [given[name] for name in tiles], []


def lower(frame):
    """Every call of a tile function in the handler with its numbers bound."""
    local = local_names(frame.definition)
    for node in ast.walk(frame.definition):
        if isinstance(node, ast.Call):
            bind(frame, node, local)
