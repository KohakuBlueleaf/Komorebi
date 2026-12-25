"""A message's arrays, and a packet's messages handled together: `for batch in
self.arrive(batch=32)`, a field's rows filled from an array of each message, and the
rows of a field compute wrote set in the messages that answer."""

import ast
import math

from komorebi.dsl.compile import expressions
from komorebi.dsl.compile.cxx import camel
from komorebi.dsl.compile.pages import field_fills
from komorebi.dsl.compile.records import Value
from komorebi.dsl.compile.source import WAIT_INPUT, check_name, refuse, wait
from komorebi.dsl.front.names import spelling
from komorebi.dsl.front.nodes import Block, Line

ROWS = 32  # a batch's most messages: a tile's rows, a packet's messages
GAVE_UP = "if (!km_ok) {\n    return;  // the run gave up\n}"


def message_value(name, cls):
    """The Value of a message of class `cls` named `name`."""
    return Value("message", name, words=cls.words, message=cls)


def batch_size(frame, loop):
    """n of `self.arrive(batch=n)`, or None of a loop without it."""
    given = [k.value for k in loop.iter.keywords if k.arg == spelling("batch")]
    if len(given) != len(loop.iter.keywords):
        refuse(
            frame.where,
            loop,
            f"self.{spelling('arrive_messages')} takes {spelling('batch')}= alone",
            f"write self.{spelling('arrive_messages')}({spelling('batch')}={ROWS})",
        )
    if not given:
        return None
    size = expressions.constant_int(frame, given[0])
    if not 1 <= size <= ROWS:
        refuse(
            frame.where,
            loop,
            f"a batch of {size}: a packet holds 1 to {ROWS} messages, and a tile "
            f"{ROWS} rows",
            f"write {spelling('batch')}={ROWS}",
        )
    return size


def batch_block(frame, loop, cls, size):
    """The lines of a batch handler, run once a packet that has messages of it."""
    compiled = frame.compiled
    if compiled.batch is not None:
        refuse(
            frame.where,
            loop,
            f"{compiled.batch[0]} takes its messages in batches already",
            "make one handler of a class a batch's",
        )
    if size != ROWS and not cls.body_bytes:
        refuse(
            frame.where,
            loop,
            f"a batch of {size} of messages without a body: a packet of them has up "
            f"to {ROWS}",
            f"write {spelling('batch')}={ROWS}",
        )
    if not isinstance(loop.target, ast.Name):
        refuse(frame.where, loop, "one batch name", "write for batch in self.arrive(")
    name = loop.target.id
    check_name(frame.where, loop, name)
    compiled.batch = (frame.method.name, size)
    frame.scope[name] = Value("batch", name, message=cls)
    _, lines = frame.statements(loop.body)
    frame.scope.pop(name)
    runtime = getattr(compiled.cls, "message_runtime", None)
    if runtime is not None:
        lines = [Line(runtime.batch), *lines, Line(runtime.batch_end)]
    return Block(
        "if (km_batched != 0) {",
        "}",
        [*lines, Line(GAVE_UP, {"km_ok"})],
        {"km_messages", "km_ok"},
    )


def batch_named(frame, node):
    """The Value of the batch `node` names, or None."""
    value = isinstance(node, ast.Name) and frame.scope.get(node.id)
    return value if value and value.kind == "batch" else None


def messages_of_batch(frame, node):
    """(batch, row name or None, message name) of `for message in batch` or `for row,
    message in enumerate(batch)`; None of another loop."""
    iterator, target = node.iter, node.target
    batch = batch_named(frame, iterator)
    if batch is not None and isinstance(target, ast.Name):
        return batch, None, target.id
    if (
        isinstance(iterator, ast.Call)
        and isinstance(iterator.func, ast.Name)
        and iterator.func.id == "enumerate"
        and len(iterator.args) == 1
        and not iterator.keywords
        and batch_named(frame, iterator.args[0]) is not None
        and isinstance(target, ast.Tuple)
        and len(target.elts) == 2
        and all(isinstance(name, ast.Name) for name in target.elts)
    ):
        return batch_named(frame, iterator.args[0]), *(n.id for n in target.elts)
    return None


def message_loop(frame, node, batch, row, name):
    """Each message of a batch, copied from the packet; the fields its lines read are
    waited for before the loop, their L1 address on every compute CPU."""
    for given in (row, name):
        if given is not None:
            check_name(frame.where, node, given)
    before = []
    outer, frame.field_rows = frame.field_rows, {}
    for item in ast.walk(node):
        field_ = expressions.tiles_read(frame, item)
        if field_ is not None and field_ not in frame.field_rows:
            before.append(field_waited(frame, item, field_))
    if before:
        before.append(Line(GAVE_UP, {"km_ok"}))
    index = row or "km_row"
    if row is not None:
        frame.scope[row] = Value("int", row)
    frame.scope[name] = message_value(name, batch.message)
    _, lines = frame.statements(node.body)
    frame.scope.pop(name)
    if row is not None:
        frame.scope.pop(row)
    frame.field_rows = outer
    head = f"for (uint32_t {index} = 0; {index} < km_batched; {index}++) {{"
    runtime = getattr(frame.compiled.cls, "message_runtime", None)
    if runtime is not None:  # the threads' answers, made in the message they go in
        made = Line(runtime.answering(name, f"km_packet[km_batch[{index}]]"))
        lines = [made, *lines, Line(runtime.answered)]
        loop = Block(head, "}", lines, {"km_messages"})
        return [], [*before, Line("#if defined(TRISC_PACK)"), loop, Line("#endif")]
    copy = Line(message_copied(name, batch.message, f"km_batch[{index}]"))
    loop = Block(head, "}", [copy, *lines], {"km_messages"})
    return [], [*before, Line(message_held(name)), loop]


def message_held(name):
    """The C++ of a loop's one message array, made before it: 0 past the words its
    class names, in each message it is copied from too."""
    return f"uint32_t {name}[kMessageWords] = {{}};"


def message_copied(name, cls, place):
    """The C++ that copies the words of its class from message `place` of the packet
    into the array `name`, and names its body (where an answer's is written)."""
    sizes = {word: array.size for word, array in cls.arrays.items()}
    end = max(first + sizes.get(word, 1) for word, first in cls.words.items())
    text = (
        f"const volatile tt_l1_ptr uint32_t* km_incoming = km_packet[{place}];\n"
        f"km::take_words<{end}>({name}, km_incoming);"
    )
    if cls.body_bytes:
        text += f"\nkm::Body {expressions.body_name(name)} = km_packet.body({place});"
    return text


def field_waited(frame, node, field_):
    """The wait for a field compute wrote above, whose rows a batch's messages read."""
    stored = frame.compiled.fields[field_]
    if field_ not in frame.packed:
        refuse(
            frame.where,
            node,
            f"self.{field_} is not written above in this handler",
            f"write self.{field_}.write(acc) before the loop over the batch",
        )
    if stored.format.dtype not in ("float32", "bfloat16"):
        refuse(
            frame.where,
            node,
            f"self.{field_} is {stored.format.dtype}: its values are not words",
            "declare it km.fp32 or km.bf16",
        )
    frame.field_rows[field_] = f"km_tiles_{field_}"
    wait(frame.where, frame.compiled.waits, node, "compute", WAIT_INPUT)
    buffer = f"kField{camel(field_)}"
    return Line(
        f"const uint32_t km_tiles_{field_} = km::field_tiles(compute, km_ok, "
        f"{buffer}, {buffer}Pages);",
        {"km_ok"},
    )


def slice_length(frame, sides):
    """The length of the slice `a:b` as the build knows it (ints, or `a + n` for b)."""
    first, end = sides.lower, sides.upper
    if first is None or end is None or sides.step is not None:
        return None
    low, high = expressions.folded_int(frame, first), expressions.folded_int(frame, end)
    if low is not None and high is not None:
        return high - low
    if (
        isinstance(end, ast.BinOp)
        and isinstance(end.op, ast.Add)
        and ast.dump(end.left) == ast.dump(first)
    ):
        return expressions.folded_int(frame, end.right)
    return None


def set_array(frame, node, target):
    """`message.array = self.y[row, a:b]` (a row's values of a field compute wrote) or
    `= page[a:b]` (words of a fetched page): the array set, a body's in place; `= None`:
    the message goes on without its body."""
    name, cls, array = expressions.array_named(frame, target)
    kind, source = cls.arrays[array], node.value
    if kind.body and isinstance(source, ast.Constant) and source.value is None:
        text = f"{expressions.body_name(name)}.bytes = 0;  // it goes on without"
        return [], [Line(text, {name})]
    field_ = expressions.tiles_read(frame, source)
    page = isinstance(source, ast.Subscript) and expressions.fetched_page(frame, source)
    sides = source.slice.elts[1] if field_ else getattr(source, "slice", None)
    if not (field_ or page) or not isinstance(sides, ast.Slice):
        refuse(
            frame.where,
            node,
            f"{name}.{array} is set from a row of a field or from a page's words",
            f"write {name}.{array} = self.y[row, 0:{kind.count}] or "
            f"= page[0:{kind.size}]",
        )
    wanted = kind.count if field_ else kind.size
    if slice_length(frame, sides) != wanted:
        refuse(
            frame.where,
            node,
            f"{name}.{array} takes {wanted} "
            + ("values" if field_ else "words")
            + f", and `{ast.unparse(source)}` is not that many as the build knows it",
            f"slice a:a + {wanted}",
        )
    first = expressions.integer(frame, sides.lower)
    to = expressions.array_words(name, cls, array)
    if field_:
        stored = frame.compiled.fields[field_].format
        if stored != kind.format:
            refuse(
                frame.where,
                node,
                f"self.{field_} is {stored.dtype} and {name}.{array} "
                f"{kind.format.dtype}",
                "declare both in one format",
            )
        (
            expressions.tile_value(frame, node, field_)
            if field_ not in frame.field_rows
            else None
        )
        row = expressions.integer(frame, source.slice.elts[0])
        text = (
            f"km::tiles_to_row({frame.field_rows[field_]}, {row}, {first}, "
            f"{kind.count}, {stored.itemsize}, {to});"
        )
    else:
        text = (
            f"for (uint32_t km_word = 0; km_word < {kind.size}; km_word++) {{\n"
            f"    {to}[km_word] = {source.value.id}[{first} + km_word];\n"
            "}"
        )
    uses = expressions.uses(frame, source) | {name}
    if not kind.body:
        return [], [Line(text, uses)]
    if name in frame.made:
        refuse(
            frame.where,
            node,
            f"{name} is a new message: a body is written in place of the body of a "
            "message in hand",
            "set it in the message that arrived, and forward that",
        )
    frame.bodies_set.add(name)
    bytes_ = f"{expressions.body_name(name)}.bytes = {4 * kind.size};"
    return [], [Line(f"PACK(({{\n{text}\n}}));\n{bytes_}", uses)]


def fill_rows(frame, node, field_, source):
    """`self.x.write(batch.array)`: row i of the field's tiles from the array of the
    batch's message i, zeros after its values; the rows past the batch as they were."""
    cls, array = frame.scope[source.value.id].message, source.attr
    kind = cls.arrays.get(array)
    stored = frame.compiled.fields[field_]
    tiles = math.prod(stored.shape[:-2])
    if kind is None:
        refuse(
            frame.where,
            node,
            f"{array} is no array of {cls.__name__}",
            f"declare {array}: km.{spelling('values')}[km.bf16, n] or "
            f"km.{spelling('body')}[km.bf16, n]",
        )
    fillers = frame.compiled.field_users.get(field_, ([], []))[0]
    if fillers or field_ in frame.compiled.own:
        refuse(
            frame.where,
            node,
            f"self.{field_} is filled from a stream or a body's",
            "give the batch a field of its own",
        )
    if stored.format != kind.format or kind.count > ROWS * tiles:
        refuse(
            frame.where,
            node,
            f"{array} is {kind.count} values of {kind.format.dtype} a message, and "
            f"self.{field_} {tiles} tile(s) of {stored.format.dtype}: a row of "
            f"{ROWS * tiles}",
            f"declare self.{field_}: km.L1[km.{format_name(kind)}, "
            f"{-(-kind.count // ROWS)}, 32, 32]",
        )
    field_fills.producer(frame, node, field_, "product")
    buffer, held = packed_field(frame, field_)
    place = "km_batch[km_row]"
    freed = (
        f"if ({held}) {{  // the last write's pages: their products are done\n"
        f"    cb_pop_front({buffer}, {buffer}Pages);\n"
        "}\n"
    )
    if hasattr(kind, "filled_by"):  # rows a function works out from the messages
        text = (
            f"{freed}{kind.filled_by}(compute, km_messages, km_ok, {buffer}, "
            f"{buffer}Pages, km_batched, [&](uint32_t km_row) {{\n"
            f"    return km_packet[{place}];\n"
            f"}});\n{held} = km_ok;"
        )
        return [], [Line(text, {"km_ok", "km_messages"})]
    values = (
        f"km_packet.body({place}).words()"
        if kind.body
        else f"km_packet[{place}] + k{cls.__name__}{camel(array)}"
    )
    text = (
        f"{freed}km::fill_rows(compute, km_ok, {buffer}, {buffer}Pages, km_batched, "
        f"{kind.count}, {kind.format.itemsize}, [&](uint32_t km_row) {{\n"
        f"    return {values};\n"
        "});\n"
        f"{held} = km_ok;"
    )
    return [], [Line(text, {"km_ok", "km_messages"})]


def packed_field(frame, field_):
    """(the buffer of a field compute writes, its flag: pages pushed and not freed),
    the flag declared at the handler's start and its pages freed at its end."""
    buffer, held = f"kField{camel(field_)}", f"km_packed_{field_}"
    if field_ not in frame.packed:
        frame.packed[field_] = held
        frame.opening.append(
            Line(f"bool {held} = false;  // self.{field_}'s pages pushed, not freed")
        )
        frame.closing.append(
            Line(f"if ({held}) {{\n    cb_pop_front({buffer}, {buffer}Pages);\n}}")
        )
    return buffer, held


def format_name(kind):
    return {"float32": "fp32", "bfloat16": "bf16", "uint32": "u32"}[kind.format.dtype]


def sent(name, cls, method, rank, handler):
    """The C++ of km_messages.<method>(rank, message[, handler]) of message `name`,
    with its body when it has one."""
    plain = f"{rank}, {name}" + (f", {handler}" if handler else "")
    if not cls.body_bytes:
        return f"km_messages.{method}({plain})"
    body = expressions.body_name(name)
    named = f"{rank}, {name}, {handler or 'km_messages.handler()'}"
    return (
        f"({body}.bytes != 0 ? km_messages.{method}({named}, {body})\n"
        f"    : km_messages.{method}({plain}))"
    )
