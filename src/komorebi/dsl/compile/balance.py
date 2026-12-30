"""The check at a handler's end that each buffer is filled as often as it is freed on
every path: under the same ifs, in the same loops. Else a core that skips one of the
two leaves pages behind, and the next program it loads waits for them for good."""

import ast
import re
from collections import Counter

from komorebi.dsl.compile.cxx import camel
from komorebi.dsl.compile.pages import field_fills
from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compile.source import refuse
from komorebi.dsl.front.names import spelling
from komorebi.dsl.front.nodes import Block, Group, Line

FREED = re.compile(r"\b(?:cb_pop_front|km::broadcast_done)\((\w+),")
FILLED = re.compile(r"\bcb_push_back\((\w+),|\bkm::fill_field\([^;{]*, (\w+)\)\)")
CAST = re.compile(r"\b(\w+)\.(?:cast|arrive|take)\(")  # take: a cast in turns
# blocks of the generated code's own: a stream's loops, a give-up's tests
OWN = re.compile(r"for \(uint32_t km_|if \(km_ok\)")


def buffers_of(frame):
    """{C++ buffer: what the class calls it} of what a line fills and another frees:
    the fields this handler fills, and its broadcasts' blocks. Not a field compute
    writes: a flag of its own (frame.packed) says whether there is one to free, and
    written() looks at the lines that take it."""
    named = {}
    for field in frame.filled:  # a km_ field is a reduce's own, its lines in one place
        kept = field in frame.packed or field_fills.kept_field(frame, field)
        if not (field.startswith("km_") or kept):
            named[f"kField{camel(field)}"] = f"self.{field}"
    for name, buffer in frame.cast_buffers.items():
        named[buffer] = f"{name}'s block"
    return named


def events(nodes, found, casts=None, path=(), line=""):
    """(buffer, path, line) of each fill (`casts` given: broadcast -> buffer) or free
    in the tree: the path its ifs and loops, each (its C++, its line)."""
    last = None
    for node in nodes:
        if isinstance(node, Group):
            named = node.comment if node.comment.startswith("line ") else line
            events(node.children, found, casts, path, named)
        elif isinstance(node, Block):
            opening = node.opening.replace("km_ok && ", "")
            if opening == "else {" and last is not None:
                opening = f"!{last}"
            elif opening.startswith("if (!(") and opening.endswith(")) {"):
                opening = f"!if ({opening[6:-4]}) {{"
            else:
                last = opening
            own = OWN.match(opening) is not None
            inside = path if own else (*path, (opening, line))
            events(node.children, found, casts, inside, line)
        elif isinstance(node, Line):
            if casts is None:
                names = set(FREED.findall(node.text))
            else:
                # a fill on both movers is told by A's line, a block by its cast (the
                # pushes after a last block pad the window)
                pushed = FILLED.findall(node.text) if node.mover != "B" else []
                names = {a or b for a, b in pushed} - set(casts.values())
                names |= {casts[n] for n in CAST.findall(node.text) if n in casts}
            found += [(name, path, line) for name in names]
    return found


def paths(found, buffer):
    """How often each path of `buffer` runs, the two sides of an if as one."""
    count = Counter(
        tuple(sorted(opening for opening, _ in path))
        for name, path, _ in found
        if name == buffer
    )
    merged = True
    while merged:
        merged = False
        for path in list(count):
            for at, opening in enumerate(path):
                rest = path[:at] + path[at + 1 :]
                other = tuple(sorted((*rest, f"!{opening}")))
                both = min(count[path], count[other]) if other in count else 0
                if both > 0:
                    count[path] -= both
                    count[other] -= both
                    count[rest] += both
                    merged = True
    return +count


def said(found, buffer):
    """Where a buffer is filled or freed: `once under line 9: if ...`, for a refusal."""
    told = []
    for name, path, line in found:
        if name == buffer:
            around = " in ".join(f"`{at}`" for _, at in reversed(path))
            told.append((line or "the end") + (f", under {around}" if around else ""))
    return "; ".join(told) or "nowhere"


def is_field(node, field):
    return (
        isinstance(node, ast.Attribute)
        and node.attr == field
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    )


def targets(node, field):
    """The `self.<field>` of each `self.<field>.write(...)` under a node."""
    return [
        call.func.value
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == spelling("write")
        and is_field(call.func.value, field)
    ]


def written(body, field, before=False):
    """(whether a run of the statements leaves self.<field> written, the first line
    that takes it on a path that did not write it): a loop as one that runs a turn;
    a take before the loop's own write is of the turn before, and not judged."""
    taken = None
    for node in body:
        inner = [getattr(node, part, []) for part in ("body", "orelse")]
        heads = [node] if not any(inner) else ast.iter_child_nodes(node)
        heads = [head for head in heads if not any(head in part for part in inner)]
        into = [at for head in heads for at in targets(head, field)]
        if not before and taken is None:
            uses = (at for head in heads for at in ast.walk(head))
            taken = next(
                (u for u in uses if is_field(u, field) and u not in into), None
            )
        before = before or bool(into)
        if isinstance(node, ast.If):
            ends = [written(part, field, before) for part in inner]
            before = all(end for end, _ in ends)
        elif inner[0]:
            into = [id(at) for at in targets(node, field)]
            uses = [at for part in inner[0] for at in ast.walk(part)]
            uses = [at for at in uses if is_field(at, field)]
            first = min(uses, key=lambda at: at.lineno, default=None)
            earlier = bool(into) and id(first) not in into
            ends = [written(inner[0], field, before or earlier)]
            before = ends[0][0]
        else:
            continue
        taken = taken or next((at for _, at in ends if at is not None), None)
    return before, taken


def checked(frame, movement, compute):
    """Refuses a handler with a buffer filled on other paths than it is freed, or
    with a field of compute's taken where it may not be written."""
    for field in frame.packed:
        body = frame.definition.body
        first = next((at for node in body for at in targets(node, field)), None)
        taken = written(body, field)[1] if first is not None else None
        if taken is not None:
            refuse(
                frame.where,
                taken,
                f"self.{field} is taken here also by a core that did not write it "
                f"(line {first.lineno} writes it under an if), which waits for it for "
                "good",
                "put this line under the same if, or write the field on the other "
                "path too, of km.tile.zeros say",
            )
    named = buffers_of(frame)
    filled = events(movement, [], frame.cast_buffers)
    filled += events(compute, [], {})  # a field compute zeroes
    freed = events(compute, [])
    for buffer, name in named.items():
        if paths(filled, buffer) == paths(freed, buffer):
            continue
        at = next((line for n, _, line in filled if n == buffer and line), "its lines")
        raise Refused(
            f"{frame.where.cls}.{frame.where.handler}, {at}: {name} is not filled as "
            f"often as it is freed on every path (filled: {said(filled, buffer)}; "
            f"freed: {said(freed, buffer)}): a core that takes one path only keeps "
            "pages in its buffer, and its next program waits for them for good; "
            "write the line that fills it and the lines that take it under the same "
            "if and in the same loops"
        )
