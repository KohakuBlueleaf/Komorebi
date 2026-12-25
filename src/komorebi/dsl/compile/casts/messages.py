"""A handler's messages: a dynamic handler's message loop (the cases of a class's
dynamic handlers), a message sent or forwarded, a direct call, and the seeding
branch."""

import ast

from komorebi.dsl.compile import expressions, scope
from komorebi.dsl.compile.casts import batches
from komorebi.dsl.compile.cxx import camel
from komorebi.dsl.compile.pages import ranges
from komorebi.dsl.compile.records import Move, Value
from komorebi.dsl.compile.source import (
    Where,
    check_name,
    file_of,
    line_text,
    refuse,
    self_call,
    source_of,
)
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.front.nodes import Block, Glue, Line


def arrive_loop(frame, node):
    """`for message in self.arrive():` each message given to this core, in packets
    (copied from the queue), each then forwarded, consumed or left."""
    size = batches.batch_size(frame, node)
    if takes_pages(node):
        refuse(
            frame.where,
            node,
            "the RUN command's handler takes its messages from the queue, with no page",
            "take the pages in a handler self.fetch(..., to=) names",
        )
    args = node.iter.args
    cls = None
    if len(args) == 1:
        cls = message_class(frame, node, ast.Call(func=args[0], args=[], keywords=[]))
    elif not args:
        known = [
            v for v in frame.names.values()
            if isinstance(v, type) and issubclass(v, front.Message)
            and v is not front.Message
        ]  # fmt: skip
        cls = known[0] if len(known) == 1 else None
    if cls is None:
        refuse(
            frame.where,
            node,
            "the loop's message class is not known",
            "write self.arrive(Visit), Visit a km.Message of the module",
        )
    messages_of(frame, cls)
    batch = []
    if size is not None:  # its messages gathered, handled after the packet's others
        batch = [batches.batch_block(frame, node, cls, size)]
        name, body = message_of_others(frame), [Line(GATHERED)]
    else:
        name, _ = target_name(frame, node)
        frame.scope[name] = batches.message_value(name, cls)
        _, body = frame.statements(node.body)
        frame.scope.pop(name)
    if frame.compiled.folded:
        body = [handler_cases(frame, name, cls, body, batch)]
    if name is not None:
        body = [Line(batches.message_copied(name, cls, "km_arrived")), *body]
    inner = [
        Block(
            "for (uint32_t km_arrived = 0; "
            "km_arrived < km_packet.count; km_arrived++) {",
            "}",
            body,
        )
    ]
    runtime = getattr(frame.compiled.cls, "message_runtime", None)
    if runtime is not None:  # a class made of threads: its other messages are theirs
        frame.compiled.body_includes["compute"].append(runtime.include)
        inner = [Line(runtime.packet)]
    if batch:
        gathered = "uint8_t km_batch[km::kMessagesPacket];\nuint32_t km_batched = 0;"
        inner = [Line(gathered), *inner, *batch]
    outer = Block(
        "while (km::Packet km_packet = km_messages.next()) {",
        "}",
        [*inner, Line("km_messages.done(km_packet);")],
        {"km_messages"},
    )
    if runtime is not None:
        return [], [Line(runtime.begin), outer, Line(runtime.end)]
    if name is not None:
        return [], [Line(batches.message_held(name)), outer]
    return [], [outer]


GATHERED = "km_batch[km_batched++] = km_arrived;"


def message_of_others(frame):
    """The message's name in the loops of a class's other dynamic handlers, beside a
    RUN command's handler that takes batches; None when there is none."""
    for folded in frame.compiled.folded.values():
        return target_name(frame, arrive_of(source_of(folded.function)[0]))[0]
    return None


def batched(frame):
    """Whether a loop of the class's dynamic handlers takes batches."""
    methods = (frame.method, *frame.compiled.folded.values())
    loops = (arrive_of(source_of(method.function)[0]) for method in methods)
    return any(loop is not None and loop.iter.keywords for loop in loops)


def arrives(frame):
    """Whether the handler has `for message in self.arrive():` (it is dynamic:
    compute's lines alone, the runtime's movers carry the messages)."""
    for node in ast.walk(frame.definition):
        if isinstance(node, ast.For) and self_call(node.iter, "arrive_messages"):
            return True
    return False


def direct_call(frame, node, name, call, kind="direct_message"):
    """`went = self.direct(rank, message)`: 1 when the message went into its slot
    at rank (a declared pair), 0 when the slot was busy and nothing was sent;
    `went = self.send(rank, message)`: 0 when this core had no quota left."""
    if not frame.dynamic:
        refuse(frame.where, node, "a message call is a dynamic handler's", "use one")
    method = "direct" if kind == "direct_message" else "send"
    sent, uses = message_sent(frame, node, call, kind, method)
    text = f"({sent} ? 1u : 0u)"
    if name in frame.scope:
        if frame.scope[name].kind != "int" or name not in frame.assigned:
            refuse(frame.where, node, f"{name} is already defined", "use a new name")
        return [], [Line(f"{name} = {text};", uses | {name})]
    frame.scope[name] = Value("int", name)
    declared = "uint32_t" if name in frame.assigned else "const uint32_t"
    # a line, not glue: the call sends, so it stays when the name goes unread
    return [], [Line(f"{declared} {name} = {text};", uses)]


def target_name(frame, loop):
    """The names of a message loop's target: (message, page), the page None in
    `for message in self.arrive():`."""
    names = loop.target.elts if takes_pages(loop) else [loop.target]
    if not all(isinstance(name, ast.Name) for name in names):
        refuse(
            frame.where,
            loop,
            "one message name (and the name of its page)",
            "write for message in self.arrive(), or for message, page in it",
        )
    for name in names:
        check_name(frame.where, loop, name.id)
    return (names[0].id, names[1].id if len(names) == 2 else None)


def takes_pages(loop):
    """Whether a message loop is `for message, page in self.arrive():`: its handler
    takes the messages self.fetch sends on."""
    return isinstance(loop.target, ast.Tuple) and len(loop.target.elts) == 2


def page_handler(frame, name):
    """Whether dynamic handler `name` of the class takes pages."""
    folded = frame.compiled.folded.get(name)
    return folded is not None and takes_pages(arrive_of(source_of(folded.function)[0]))


def fetch_pages(frame, node, pages):
    """The km::FetchPages of `t.pages(first, n)`, and the names it reads."""
    if not frame.dynamic:
        refuse(
            frame.where,
            node,
            "a fetch is a dynamic handler's: the reader of its message loop reads the "
            "page",
            f"read it with km.{spelling('stream')}({ast.unparse(pages)}) here",
        )
    if not (ranges.is_range(frame, pages) and isinstance(pages, ast.Call)):
        refuse(
            frame.where,
            node,
            f"`{ast.unparse(pages)}` is no page range of a tensor",
            f"write self.{spelling('fetch')}(t.{spelling('pages')}(i, 1), ...), t a "
            "tensor parameter of the RUN command's handler",
        )
    value = ranges.range_of(frame, pages)
    example = frame.tensors.get(value.tensor)
    if not getattr(example, "in_dram", False) or value.items is not None:
        refuse(
            frame.where,
            node,
            f"a fetch reads whole pages of a DRAM tensor, and {value.tensor} is "
            "not one the program is made with",
            f"make the program with {value.tensor}=a tensor in DRAM and name its "
            f"{spelling('pages')}",
        )
    if not value.count.isdigit() or int(value.count) < 1:
        refuse(
            frame.where,
            node,
            "the count of a fetch's pages sizes its L1 slots: an int the build knows",
            f"write {value.tensor}.{spelling('pages')}(first, 1)",
        )
    page_bytes = example.aligned_page_bytes
    compiled = frame.compiled
    compiled.fetch_bytes = max(compiled.fetch_bytes, page_bytes * int(value.count))
    compiled.moves.append(
        Move(
            compiled.dynamic,  # the command whose cores read it
            node.lineno,
            line_text(frame.where, node),
            value.tensor,
            "fetch",
        )
    )
    text = (
        f"km::FetchPages{{{value.tensor}, {page_bytes}u, {value.first}, "
        f"{value.count}u}}"
    )
    return text, expressions.uses(frame, pages) | {value.tensor, "km_messages"}


def fetch(frame, node, call):
    """`self.fetch(t.pages(i, 1), message, to=Class.handler)`: the message goes on as
    handler on this core once the pages are in L1; the core takes other messages."""
    to = [k for k in call.keywords if k.arg == spelling("to")]
    if len(call.args) != 2 or len(to) != 1 or len(call.keywords) != 1:
        refuse(
            frame.where,
            node,
            "pages, a message and the handler it goes on as (to=)",
            f"write self.{spelling('fetch')}(t.{spelling('pages')}(i, 1), m, "
            f"to={frame.compiled.name}.handler), or page = "
            f"self.{spelling('fetch')}(t.{spelling('pages')}(i, 1)) to wait for it",
        )
    pages, uses = fetch_pages(frame, node, call.args[0])
    message = message_named(frame, node, call.args[1])
    handler = handler_named(frame, node, to[0].value)
    if not page_handler(frame, to[0].value.attr):
        refuse(
            frame.where,
            node,
            f"{to[0].value.attr} takes no page",
            f"write its loop `for {message}, page in "
            f"self.{spelling('arrive_messages')}():`",
        )
    return [], [
        Line(f"km_messages.fetch({pages}, {message}, {handler});", uses | {message})
    ]


def fetch_now(frame, node, name, call):
    """`page = self.fetch(t.pages(i, 1))`: the pages in L1, waited for (the core does
    nothing else meanwhile); valid until the next such line."""
    if len(call.args) != 1 or call.keywords:
        refuse(
            frame.where,
            node,
            "a fetch given a name waits for its pages and goes on in this handler",
            f"write {name} = self.{spelling('fetch')}(t.{spelling('pages')}(i, 1))",
        )
    if name in frame.scope:
        refuse(frame.where, node, f"{name} is already defined", "use a new name")
    pages, uses = fetch_pages(frame, node, call.args[0])
    frame.scope[name] = Value("page", name, mover="compute")
    text = (
        f"const km::Body km_fetched_{name} = km_messages.fetch_now({pages});\n"
        f"if (!km_fetched_{name}) {{\n    return;  // the run gave up\n}}\n"
        f"[[maybe_unused]] const volatile tt_l1_ptr uint32_t* {name} = "
        f"km_fetched_{name}.words();"
    )
    return [], [Line(text, uses)]


def compute_alone(frame):
    """Refuses a line of a dynamic handler that a mover would run."""
    for node in ast.walk(frame.definition):
        moving = isinstance(node, ast.Call) and (
            expressions.construct(frame, node)
            in ("stream", "reduce", "all_reduce", "broadcast")
            or isinstance(node.func, ast.Attribute)
            and node.func.attr in (spelling("push"), spelling("fill"))
            or any(k.arg == spelling("on") for k in node.keywords)
        )
        if moving:
            refuse(
                frame.where,
                node,
                "a dynamic handler is compute's lines alone: the runtime's movers "
                "carry its messages",
                "move pages in a handler of another class",
            )


def dynamic_start(frame, compute):
    """A dynamic handler: one in a class, no moves; its message loop's state, the
    rank and size of the loop's ranks."""
    if frame.compiled.dynamic is not None:
        refuse(
            frame.where,
            frame.definition,
            f"{frame.compiled.dynamic} is the class's dynamic handler already",
            "make one class for each dynamic handler",
        )
    frame.compiled.dynamic = frame.method.name
    compute_alone(frame)
    compute.insert(
        0, Glue("km::Messages km_messages(compute, command);", {"km_messages"})
    )
    compute[1] = Glue(
        "const uint32_t km_rank = km_messages.rank();", {"km_rank"}, {"km_messages"}
    )
    compute.append(
        Glue(
            "const uint32_t km_size = km_messages.count();",
            {"km_size"},
            {"km_messages"},
        )
    )


def handler_cases(frame, name, cls, body, batch):
    """The message loop's body of a class of several dynamic handlers: a case of
    each, by the handler the message names (its own loop's, compiled here with its
    own lines and names; the one that takes batches gathers its messages, its lines
    added to `batch`); a message of no handler of the class is consumed."""
    cases = [handler_case(frame.method.name, body)]
    for folded in frame.compiled.folded.values():
        saved = (frame.method, frame.definition, frame.where, frame.scope)
        assigned = frame.assigned
        frame.method = folded
        frame.definition, lines, first = source_of(folded.function)
        file = file_of(folded.function)
        frame.where = Where(frame.compiled.name, folded.name, lines, first, file)
        frame.compiled.handler_files[folded.name] = file
        frame.scope = {}
        frame.assigned = scope.assigned_names(frame)
        try:
            compute_alone(frame)
            loop = arrive_of(frame.definition)
            for parameter in frame.definition.args.args[1:]:  # the RUN command's
                frame.scope[parameter.arg] = saved[-1][parameter.arg]
            size = batches.batch_size(frame, loop)
            if size is not None:
                batch.append(batches.batch_block(frame, loop, cls, size))
                cases.append(handler_case(folded.name, [Line(GATHERED)]))
                continue
            message, page = target_name(frame, loop)
            if message != name:
                refuse(
                    frame.where,
                    loop,
                    f"the loops of one class's dynamic handlers name their "
                    f"message alike ({name})",
                    f"write for {name} in self.arrive()",
                )
            frame.scope[name] = batches.message_value(name, cls)
            pages = []
            if page is not None:
                frame.scope[page] = Value("page", page, mover="compute")
                pages = [
                    Glue(
                        f"const volatile tt_l1_ptr uint32_t* {page} = "
                        "km_packet.page(km_arrived).words();",
                        {page},
                    )
                ]
            _, lines = frame.statements(loop.body)
            lines = [*pages, *lines]
        finally:
            frame.method, frame.definition, frame.where, frame.scope = saved
            frame.assigned = assigned
        cases.append(handler_case(folded.name, lines))
    cases.append(Line("default:\n    km_messages.consume();", {"km_messages"}))
    return Block("switch (km_messages.handler()) {", "}", cases, {"km_messages"})


def handler_case(name, lines):
    """The case of handler `name` in the message loop."""
    return Block(f"case kHandler{camel(name)}: {{", "}", [*lines, Line("break;")])


def handler_named(frame, node, value):
    """The C++ of `to=Class.handler`: a dynamic handler of this class."""
    named = (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and value.value.id == frame.compiled.name
        and value.attr in (*frame.compiled.folded, frame.compiled.dynamic)
    )
    if not named:
        refuse(
            frame.where,
            node,
            f"to= names a dynamic handler of {frame.compiled.name}",
            f"write to={frame.compiled.name}.<handler>, a handler with "
            "`for message in self.arrive():`",
        )
    return f"kHandler{camel(value.attr)}"


def made_message(frame, node, name, cls, call):
    """`message = Visit(id=..., ...)`: a message of named words, the others 0."""
    if not frame.dynamic:
        refuse(
            frame.where, node, "a message is a dynamic handler's", "send it from one"
        )
    words = [word for word in cls.words if word not in cls.arrays]
    if call.args or any(k.arg not in words for k in call.keywords):
        refuse(
            frame.where,
            node,
            f"a {cls.__name__} is made of its named words",
            f"write {cls.__name__}({', '.join(f'{w}=...' for w in words)})",
        )
    messages_of(frame, cls)
    frame.scope[name] = batches.message_value(name, cls)
    text = [f"uint32_t {name}[kMessageWords] = {{}};"]
    if cls.body_bytes:
        frame.made.add(name)
        text.append(f"km::Body {expressions.body_name(name)};  // none")
    uses = set()
    for given in call.keywords:
        word = f"k{cls.__name__}{camel(given.arg)}"
        text.append(f"{name}[{word}] = {expressions.integer(frame, given.value)};")
        uses |= expressions.uses(frame, given.value)
    return [], [Line("\n".join(text), uses)]


def message_sent(frame, node, call, kind, method):
    """The C++ of self.<kind>(rank, message[, to=]), by km_messages.<method>, and the
    names it reads."""
    to = [k for k in call.keywords if k.arg == spelling("to")]
    if len(call.args) != 2 or len(call.keywords) != len(to) or len(to) > 1:
        refuse(
            frame.where,
            node,
            "a rank and a message (and the handler there, to=)",
            f"write self.{spelling(kind)}(rank, m) or "
            f"self.{spelling(kind)}(rank, m, to={frame.compiled.name}.handler)",
        )
    message = message_named(frame, node, call.args[1])
    rank = expressions.integer(frame, call.args[0])
    uses = expressions.uses(frame, call.args[0]) | {"km_messages", message}
    handler = handler_named(frame, node, to[0].value) if to else None
    there = to[0].value.attr if to else frame.method.name
    if page_handler(frame, there):
        refuse(
            frame.where,
            node,
            f"{there} takes each message with a page, which only "
            f"self.{spelling('fetch')} brings",
            f"name a handler without one (to=), or self.{spelling('fetch')}(pages, "
            f"{message}, to={frame.compiled.name}.{there})",
        )
    cls = frame.scope[message].message
    return batches.sent(message, cls, method, rank, handler), uses


def message_named(frame, node, message):
    """The name of a message given to a call; refused when it is none."""
    if not (
        isinstance(message, ast.Name)
        and frame.scope.get(message.id, Value("")).kind == "message"
    ):
        refuse(frame.where, node, "the second is a message", "give a message's name")
    return message.id


def message_call(frame, node, call, kind):
    """self.send(rank, message) (no quota left: the run given up by name),
    self.forward(rank, message), self.consume()."""
    if not frame.dynamic:
        refuse(frame.where, node, "a message call is a dynamic handler's", "use one")
    if kind == "consume":
        if call.args or call.keywords:
            refuse(frame.where, node, "consume() takes nothing", "write self.consume()")
        return [], [Line("km_messages.consume();", {"km_messages"})]
    method = "send_or_give_up" if kind == "send" else kind
    text, uses = message_sent(frame, node, call, kind, method)
    return [], [Line(f"{text};", uses)]


def message_class(frame, node, call):
    """The km.Message class `call` names, or None."""
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    found = frame.names.get(func.id) if isinstance(func, ast.Name) else None
    if isinstance(found, type) and issubclass(found, front.Message):
        return found
    return None


def messages_of(frame, cls):
    """The class's message words, for the header."""
    known = frame.compiled.messages.setdefault(cls.__name__, cls.words)
    if known != cls.words:
        refuse(frame.where, frame.definition, f"two {cls.__name__}s", "name one")
    classes = frame.compiled.message_classes
    classes[cls.__name__] = cls
    if len({bool(each.body_bytes) for each in classes.values()}) == 2:
        refuse(
            frame.where,
            frame.definition,
            f"{' and '.join(sorted(classes))}: one has a body and another none, and "
            "word 1 is the body's bytes in every message of a program with bodies",
            f"give each a km.{spelling('body')} array, or none",
        )


def seeding_branch(frame, node):
    """`if self.seeding():` the first messages, then the loop is told they are
    all sent."""
    if node.orelse:
        refuse(frame.where, node, "seeding has no else", "write the if alone")
    _, body = frame.statements(node.body)
    return [], [
        Block(
            "if (km_messages.seeding()) {",
            "}",
            [*body, Line("km_messages.seeded();")],
            {"km_messages"},
        )
    ]


def arrive_of(definition):
    """The `for message in self.arrive():` loop of a handler's def, or None."""
    for node in ast.walk(definition):
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Attribute)
            and isinstance(node.iter.func.value, ast.Name)
            and node.iter.func.value.id == "self"
            and node.iter.func.attr == spelling("arrive_messages")
        ):
            return node
    return None
