"""A batch method's lines as a handler that takes a packet's questions together, of a
class the class compiler makes: its matrices fields, a product a product of two fields,
its answer a row a question. The threads run in that handler's message loop."""

import ast
import inspect
import types
from contextlib import contextmanager
from dataclasses import dataclass

from komorebi.dsl.compile.records import Refused
from komorebi.dsl.compile.source import Where, file_of, refuse, source_of
from komorebi.dsl.compile.tiles.products import is_product
from komorebi.dsl.front import front
from komorebi.dsl.front.names import spelling
from komorebi.dsl.threads.front import F32, HALF, Array, type_of
from komorebi.dsl.threads.graph import said_method
from komorebi.dsl.threads.owner import km_name, returned, self_name
from komorebi.dsl.tile.ir import HANDLER_WAYS

FIRST = 3  # a question's word of its first value
QUESTIONS = 32  # a tile's rows
WIDE = 8  # tiles of sums DST holds: a wider product is made of several


@dataclass
class Made:
    """A matrix a line made: the field that holds it, its columns, the line."""

    field: str
    columns: int
    line: int
    read: bool = False  # by a product: kept in bfloat16


@dataclass(frozen=True)
class Product:
    """A line's product: the fields it makes and reads, the weights' and the bias's
    names, the tile function its sums go through (or None), the call."""

    made: str
    left: str
    weights: str
    bias: str | None
    through: front.TileFunction | None
    node: ast.AST


class Rows(front.Array):
    """The questions as an array of the message whose rows `filled_by` works out."""


@dataclass(frozen=True)
class Runtime:
    """The C++ of the threads in the class's message loop: its header, what a run
    begins and ends with, a packet's messages (the batch's gathered), a batch's begin,
    end and answers, on pack, each made in the message `name` it goes in."""

    include: str
    begin: str
    packet: str
    end: str
    batch = "PACK((km_threads.batch(km_batched)));"
    answered = "PACK((km_threads.answered()));"
    batch_end = "PACK((km_threads.batch_end()));"

    @staticmethod
    def answering(name, incoming):
        return (
            f"volatile uint32_t* {name} = km_threads.answering({incoming});\n"
            f"if ({name} == nullptr) {{\n"
            "    break;  // the run gave up\n"
            "}"
        )


@contextmanager
def refused_here():
    """A tile function the tile compiler refuses, with the way a batch method has."""
    try:
        yield
    except Refused as error:
        way = "work that part out in the thread, from the answer"
        if error.instead not in HANDLER_WAYS:
            raise
        raise Refused(str(error).replace(error.instead, way)) from error


def product_of(function):
    """The `a @ w` a tile function of `return a @ w` or `return a @ w + b` returns, its
    parameters in that order; None of another."""
    if is_product(function.function):
        return source_of(function.function)[0].body[-1].value
    definition = source_of(function.function)[0]
    value = getattr(definition.body[-1], "value", None)
    names = [argument.arg for argument in definition.args.args]
    if len(names) != 3 or ast.unparse(value) != "{} @ {} + {}".format(*names):
        return None
    return value.left


def biased(function):
    return len(inspect.signature(function.function).parameters) == 3


def together(functions):
    """One tile function that does each of `functions` in turn; None of none."""
    if len(functions) < 2:
        return functions[0] if functions else None

    def each_in_turn(x):
        for function in functions:
            x = function.function(x)
        return x

    each_in_turn.__name__ = "_".join(function.name for function in functions)
    return front.TileFunction(each_in_turn)


def product_alone(function, name):
    """The tile function `return a @ w` of a tile function's product, its fidelity."""
    definition, lines, first = source_of(function.function)
    definition.name = name
    definition.args.args = definition.args.args[:2]
    definition.body = [ast.copy_location(ast.Return(product_of(function)), definition)]
    definition.decorator_list = []

    def product(a, w):
        return a @ w

    product.__name__ = name
    code = function.function.__code__  # errors name the author's own line
    product.__code__ = product.__code__.replace(
        co_filename=code.co_filename, co_firstlineno=code.co_firstlineno
    )
    product.made_source = definition, lines, first
    return front.TileFunction(product, fidelity=function.fidelity)


class Batch:
    """The batch method `name` of a class: `lines` of its handler, its `fields`, the
    `weights` it reads, the C++ that fills a row from a question (`filled`)."""

    def __init__(self, owner, name, unit):
        self.owner, self.unit, self.name = owner, unit, name
        method = owner.batches[name]
        self.function = method.function
        self.definition, lines, first = source_of(self.function)
        self.source = lines, first
        self.where = Where(
            owner.cls.__name__, name, lines, first, file_of(self.function)
        )
        self.names = self.function.__globals__
        self.fields, self.lines, self.weights = {}, [], []
        self.biases = []  # of the weights: one row, added to every row
        self.products = []
        self.functions = {}  # the tile functions the handler's lines call
        self.scope, self.filled = {}, None
        said = f"km.{spelling('batch_questions')}({QUESTIONS})"
        if method.most != QUESTIONS:
            self.refuse(
                self.definition,
                f"a batch of {method.most}: a tile has {QUESTIONS} rows",
                f"write @{said}",
            )
        arguments = self.definition.args.args
        given = arguments[1:] if said_method(self.definition) else []
        kinds = [type_of(self.function.__annotations__.get(a.arg)) for a in given]
        if len(given) != 1 or kinds[0] is None:
            self.refuse(
                self.definition,
                "a batch method takes its questions, with the type of one",
                f"write def {name}(self, boards: km.{spelling('words')}[2]) -> "
                f"km.{spelling('fp32')}",
            )
        self.questions, self.question = given[0].arg, kinds[0]
        self.returns = returned(self.function)
        self.answers = getattr(self.returns, "count", 1)
        if self.returns not in (F32, Array(F32, self.answers)):
            self.refuse(
                self.definition,
                "an answer is a row's floats",
                f"write -> km.{spelling('fp32')} or -> km.{spelling('floats')}[n]",
            )
        self.body()

    def refuse(self, node, why, instead):
        refuse(self.where, node, why, instead)

    # the lines

    def body(self):
        """Each line of the method, `name = matrix` or the return."""
        body = self.definition.body
        if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            body = body[1:]
        for statement in body[:-1]:
            target = statement.targets[0] if isinstance(statement, ast.Assign) else None
            if not isinstance(target, ast.Name) or len(statement.targets) != 1:
                self.refuse(
                    statement,
                    "not a line of a batch method",
                    "write name = a matrix (km.rows, or a tile function of a product), "
                    "and return the last one",
                )
            self.scope[target.id] = self.matrix(statement.value, target.id)
        last = body[-1] if body else self.definition
        if not isinstance(last, ast.Return) or last.value is None:
            self.refuse(last, "the method ends without its answers", "return a matrix")
        made = self.matrix(last.value, "answers")
        if made.columns != self.answers:
            self.refuse(
                last,
                f"a row of {made.columns} values for an answer of {self.answers}",
                f"write -> km.{spelling('floats')}[{made.columns}], or a last matrix "
                f"of {self.answers} columns",
            )
        if made.read:
            self.refuse(
                last,
                f"{ast.unparse(last.value)} is also a product's operand, which is kept "
                "in bfloat16",
                "return a matrix no product reads",
            )
        self.fields[made.field] = front.FORMATS["fp32"], made.columns
        self.answer = made.field

    def add(self, node, text):
        """Lines of the handler, where `node` is in the method."""
        for statement in ast.parse(text).body:
            for item in ast.walk(statement):
                ast.copy_location(item, node)
            self.lines.append(statement)

    def field(self, name, columns, line):
        """A new field for a matrix a line names `name`."""
        made = f"{name}_{len(self.fields)}"
        self.fields[made] = front.FORMATS["bf16"], columns
        return Made(made, columns, line)

    def matrix(self, node, name):
        """The Made of an expression, held in a field named after `name`."""
        if isinstance(node, ast.Name) and node.id in self.scope:
            return self.scope[node.id]
        if isinstance(node, ast.Call) and km_name(node.func) == spelling(
            "question_rows"
        ):
            return self.rows(node, name)
        around, inner = [], node
        while (function := self.tile_function(inner)) and not product_of(function):
            if len(inner.args) != 1 or inner.keywords:
                self.refuse(
                    inner,
                    f"{function.name} takes {len(inner.args)} matrices, and what a "
                    "line does after its product is worked out in place",
                    "give it one matrix",
                )
            around.insert(0, function)
            inner = inner.args[0]
        rows = isinstance(inner, ast.Call) and km_name(inner.func) == spelling(
            "question_rows"
        )
        if around and (rows or getattr(inner, "id", None) in self.scope):
            self.refuse(
                node,
                f"{around[0].name} is given {ast.unparse(inner)}, which is no product",
                "call it on a product's result; what is done to the questions' values "
                f"goes into the function km.{spelling('question_rows')} calls",
            )
        if function is None or len(inner.args) != (3 if biased(function) else 2):
            self.refuse(
                node,
                f"{ast.unparse(inner)} is no matrix of a batch method",
                f"write km.{spelling('question_rows')}(...), or a tile function of a "
                "product (`return a @ w`, `return a @ w + b`) of a matrix and a "
                f"km.{spelling('copies')}[km.bf16, rows, columns]",
            )
        left = self.matrix(inner.args[0], "x")
        weights = self.weight(inner.args[1])
        rows, columns = self.owner.matrices[weights].type.rows, 0
        if left.columns != rows:
            self.refuse(
                inner,
                f"a row of {left.columns} values by a matrix of {rows} rows",
                f"declare self.{weights} with {left.columns} rows",
            )
        left.read = True
        columns = self.owner.matrices[weights].type.columns
        bias = self.bias(inner, columns) if len(inner.args) == 3 else None
        made = self.field(name, columns, node.lineno)
        through = together(around)
        if through is not None:
            self.functions[f"tile_{through.name}"] = through
        self.products.append(
            Product(made.field, left.field, weights, bias, through, node)
        )
        product = f"product_{function.name}"
        self.functions[product] = product_alone(function, product)
        tiles = -(-columns // 32)
        for first in range(0, tiles, WIDE):  # as many columns as DST holds
            count = min(WIDE, tiles - first)
            part = f"[:, {first}:{first + count}]"
            window = part if tiles > WIDE else ""
            total = f"sums_{made.field}_{first}"
            zeros = f"km.{spelling('tile')}.{spelling('zeros')}(km.fp32, {count})"
            self.add(node, f"{total} = {f'self.{bias}{part}' if bias else zeros}")
            self.add(
                node,
                f"{total} += {product}(self.{left.field}, self.{weights}{window})",
            )
            value = f"tile_{through.name}({total})" if through else total
            self.add(node, f"self.{made.field}{window}.write({value})")
        return made

    def bias(self, node, columns):
        """The name of the one row a product's tile function adds to every row."""
        name = self.weight(node.args[2])
        shape = self.owner.matrices[name].type
        if (shape.rows, shape.columns) != (1, columns):
            self.refuse(
                node,
                f"self.{name} is {' x '.join(map(str, shape.shape))}, added to rows of "
                f"{columns}",
                f"declare self.{name}: km.{spelling('copies')}[km.bf16, {columns}]",
            )
        if name not in self.biases:
            self.biases.append(name)
        return name

    def tile_function(self, node):
        """The tile function a call names (the module's, or the class's), or None."""
        if not isinstance(node, ast.Call):
            return None
        found = None
        if isinstance(node.func, ast.Name):
            found = self.names.get(node.func.id)
        elif self_name(node.func):
            found = self.owner.tile_functions.get(node.func.attr)
        elif isinstance(node.func, ast.Attribute):
            module = self.names.get(ast.unparse(node.func.value))
            found = getattr(module, node.func.attr, None)
        return found if isinstance(found, front.TileFunction) else None

    def weight(self, node):
        name = self_name(node)
        if name not in self.owner.matrices:
            self.refuse(
                node,
                f"{ast.unparse(node)} is no matrix the class holds",
                f"declare it, w: km.{spelling('copies')}[km.bf16, rows, columns]",
            )
        if name not in self.weights:
            self.weights.append(name)
        return name

    def rows(self, node, name):
        """km.rows(f(question) for question in questions), or km.rows(questions) of
        floats."""
        said = f"km.{spelling('question_rows')}"
        given = node.args[0] if len(node.args) == 1 and not node.keywords else None
        if self.filled is not None:
            self.refuse(node, "the questions' rows are made already", "use that matrix")
        if isinstance(given, ast.Name) and given.id == self.questions:
            kind, call = self.question, "km_question"
        else:
            kind, call = self.worked_out(node, given, said)
        if not isinstance(kind, Array) or kind.element not in (F32, HALF):
            self.refuse(
                node,
                "a row is floats",
                f"write {said}(f(q) for q in {self.questions}), f a function to "
                f"km.{spelling('floats')}[n]",
            )
        made = self.field(name, kind.count, node.lineno)
        self.add(node, f"self.{made.field}.write(batch.rows)")
        self.filled = made.field
        self.fill, self.row_kind = call, kind
        self.row_words = -(-kind.bytes // 4)
        return made

    def worked_out(self, node, given, said):
        """(the type, the C++) of a row `f(question)`."""
        loop = given.generators[0] if isinstance(given, ast.GeneratorExp) else None
        call = given.elt if loop is not None else None
        plain = (
            loop is not None
            and len(given.generators) == 1
            and not loop.ifs
            and isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Name)
            and loop.iter.id == self.questions
            and isinstance(call, ast.Call)
            and [ast.unparse(each) for each in call.args] == [loop.target.id]
        )
        function = None
        if plain and isinstance(call.func, ast.Name):
            function = self.names.get(call.func.id)
        elif plain and isinstance(call.func, ast.Attribute):
            module = self.names.get(ast.unparse(call.func.value))
            own = self.owner.helpers.get(self_name(call.func))
            function = own or getattr(module, call.func.attr, None)
        if not isinstance(function, types.FunctionType):
            self.refuse(
                node,
                "a row is a function of its question",
                f"write {said}(f(q) for q in {self.questions})",
            )
        lines = self.unit.row(function, self, node)
        takes = [lines.f.locals[each.arg].type for each in lines.f.arguments()]
        if takes != [self.question]:
            self.refuse(
                node,
                f"{function.__name__} does not take a {self.question.name}",
                f"give it one parameter of that type, {self.questions}'s",
            )
        return lines.returns, f"{lines.name}(km_question)"

    # the class

    def rows_function(self):
        """The C++ that fills the questions' rows, for every compute CPU."""
        kind = self.question.cxx
        return [
            "// The questions' rows, one a question.",
            "template <typename ComputeType, typename Question>",
            f"inline void rows_{self.name}(",
            "    const ComputeType& compute, km::Messages& messages, bool ok, "
            "uint32_t cb,",
            "    uint32_t columns, uint32_t rows, Question question",
            ") {",
            "    km::question_rows(compute, messages, ok, cb, columns, rows, "
            "[&](uint32_t tiles, uint32_t row) {",
            f"        {kind} km_question;",
            f"        km::Threads::get(question(row), {FIRST}, km_question);",
            f"        km::floats_to_row(tiles, row, columns, {self.fill});",
            "    });",
            "}",
        ]

    def host_row(self):
        """The members of the host's Program: a question's row, as words."""
        return [
            f"    static constexpr uint32_t kRow = {self.row_words};",
            f"    static constexpr uint32_t kAnswer = {self.answers};",
            "",
            "    // The row of the question in a message.",
            "    static void row(const volatile uint32_t* in, uint32_t* out) {",
            f"        {self.question.cxx} km_question;",
            f"        km::Threads::get(in, {FIRST}, km_question);",
            f"        km::Threads::set(out, 0, {self.fill});",
            "    }",
            "",
        ]

    def program_class(self, base, runtime, words, addresses):
        """The class, deriving `base`, that runs the threads in this method's loop: a
        message of `words` words, `addresses` the names of the tensors compute is
        given."""
        message = self.message(words)
        body = {
            "message_runtime": runtime,
            "__module__": self.owner.cls.__module__,
            "__annotations__": self.annotations(addresses),
            **self.owner.tile_functions,
        }
        handler = self.handler(message)
        body[self.name] = front.HandlerMethod(handler)
        if self.weights:
            body["load"] = front.HandlerMethod(self.loader())
        return type(self.owner.cls.__name__, (base,), body)

    def message(self, words):
        """A question as the class compiler takes it, its answer set: the frame of the
        thread that asked, then the answer."""
        kinds = {
            "frame": int,
            "answer": front.Array(front.FORMATS["fp32"], self.answers, False),
        }
        message = type("Question", (front.Message,), {"__annotations__": kinds})
        message.line_words = words
        rows = Rows(front.FORMATS["bf16"], self.fields[self.filled][1], False)
        object.__setattr__(rows, "filled_by", f"km_program::rows_{self.name}")
        message.arrays = {**message.arrays, "rows": rows}
        return message

    def annotations(self, addresses):
        made = {name: front.L1[front.FORMATS["u32"], 1] for name in addresses}
        for name in self.weights:
            matrix = self.owner.matrices[name].type
            made[name] = front.L1[matrix.format, *matrix.tiles, 32, 32]
        for name, (format_, columns) in self.fields.items():
            made[name] = front.L1[format_, 1, -(-columns // 32), 32, 32]
        return made

    def loader(self):
        """The handler that reads the weights from DRAM into the fields."""
        text = [
            f"def load(self, {', '.join(f'{w}: km.Tensor' for w in self.weights)}):"
        ]
        for name in self.weights:
            rows, columns = self.owner.matrices[name].type.tiles
            text.append(
                f"    self.{name}.{spelling('fill')}(km.{spelling('stream')}("
                f"{name}.{spelling('tiles')}[0:{rows}, 0:{columns}]))"
            )
        return self.made("\n".join(text), [])

    def handler(self, message):
        arrive = f"self.{spelling('arrive_messages')}(Question, batch={QUESTIONS})"
        text = f"""\
def {self.name}(self):
    for batch in {arrive}:
        for row, question in enumerate(batch):
            question.answer = self.{self.answer}[row, 0:{self.answers}]
"""
        return self.made(text, self.lines, Question=message, **self.functions)

    def made(self, text, lines, **names):
        """A function of the class with `lines` first in its loop, their places those of
        the method's own."""
        definition = ast.parse(text).body[0]
        for item in ast.walk(definition):
            ast.copy_location(item, self.definition)
        if lines:
            definition.body[0].body[:0] = lines
        scope = {**self.names, **names}
        module = ast.Module([ast.fix_missing_locations(definition)], [])
        exec(compile(module, self.where.file, "exec"), scope)
        function = scope[definition.name]
        function.made_source = definition, *self.source
        return function
