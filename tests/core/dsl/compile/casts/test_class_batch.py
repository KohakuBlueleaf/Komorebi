"""A packet's messages handled together: a message's arrays in its words and its body,
the field filled from them, the products, the answers from a field's row; the movers of
a class with handlers beside its loop; what is refused (no card)."""

from pathlib import Path

import numpy as np
import pytest
from chain_fixture import Pages, quiet

import komorebi as km
from komorebi import formats
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.records import Refused


class Question(km.Message):
    origin: int
    answer: km.Values[km.fp32, 2]
    features: km.Body[km.bf16, 40]


class Short(km.Message):
    origin: int
    features: km.Values[km.bf16, 26]


@km.tile_function
def project(a, w):
    return a @ w


def weight(rows, columns, address=0x100000):
    pages = Pages(2048, rows * columns, address)
    return Tensor(pages, (rows * 32, columns * 32), "bfloat16", "tile")


def made(cls):
    return cls(log=quiet, w=weight(2, 1))


def text(program, name):
    return (Path(program.built.folder) / name).read_text()


def line_of(text):
    lines = Path(__file__).read_text().splitlines()
    return next(number for number, line in enumerate(lines, 1) if text in line)


class Layer(km.Program):
    w: km.L1[km.bf16, 2, 1, 32, 32]
    given: km.L1[km.bf16, 1, 2, 32, 32]
    result: km.L1[km.fp32, 1, 1, 32, 32]

    @km.handler
    def load(self, w: km.Tensor):
        self.w.fill(km.Stream(w.tiles[0:2, 0:1]))

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Question, batch=16):
            self.given.write(batch.features)
            acc = km.tile.zeros(km.fp32, 1)
            acc += project(self.given, self.w)
            self.result.write(acc)
            for row, question in enumerate(batch):
                question.answer = self.result[row, 0:2]
                question.features = None
                self.forward(question.origin, question, to=Layer.keep)

    @km.handler
    def keep(self):
        for question in self.arrive():
            if question.answer[1] == 0:
                self.consume()
            else:
                self.forward(question.origin, question)


def test_a_messages_arrays_lie_in_its_words_and_its_body():
    assert Question.words == {"origin": 2, "answer": 3}  # word 1: the body's bytes
    assert Question.line_words == 16 and Question.body_bytes == 128
    assert Short.words == {"origin": 1, "features": 2} and Short.body_bytes == 0

    class Long(km.Message):
        first: int
        values: km.Values[km.fp32, 30]

    assert Long.line_words == 32
    with pytest.raises(km.ProgramError, match="1 to 63 words"):
        type(
            "TooLong", (km.Message,), {"__annotations__": {"v": km.Values[km.u32, 64]}}
        )
    with pytest.raises(km.ProgramError, match="a count of whole words"):
        km.Values[km.bf16, 3]


def test_a_batch_fills_a_field_and_answers_each_message():
    program = made(Layer)
    compute = text(program, "compute.cpp")
    gathered = compute.index("km_batch[km_batched++] = km_arrived;")
    filled = compute.index(
        "km::fill_rows(compute, km_ok, kFieldGiven, kFieldGivenPages"
    )
    product = compute.index("matmul_block(kFieldGiven, kFieldW, 1, 1, 0, 0, 1, 1, 2);")
    read = compute.index("km::tiles_to_row(km_tiles_result, row, 0, 2, 4, (question")
    done = compute.index("km_messages.done(km_packet);")
    assert gathered < filled < product < read < done
    assert "return km_packet.body(km_batch[km_row]).words();" in compute
    assert "km_body_question.bytes = 0;" in compute
    assert "km::value_bits((question + kQuestionAnswer), 1, 4) == 0" in compute
    assert program.message_needs == {
        "message_bytes": 64,
        "full_packets": True,
        "body_bytes": 128,
        "body_packet": 16,
    }


def test_a_class_with_handlers_beside_its_loop_has_movers_of_its_own():
    movement = text(made(Layer), "movement.cpp")
    loop = movement.index("KM_IS_DYNAMIC(km_dynamic, km::handler(command))")
    assert movement.index("km::messages_open(movement);") < loop
    assert loop < movement.index("case kHandlerLoad:")
    assert "km::messages_give(movement, command);" in movement


class Words(km.Program):
    given: km.L1[km.bf16, 1, 1, 32, 32]

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Short, batch=32):
            self.given.write(batch.features)
            for _message in batch:
                self.consume()


def test_a_batch_of_values_in_the_messages_words():
    assert "return km_packet[km_batch[km_row]] + kShortFeatures;" in text(
        Words(log=quiet), "compute.cpp"
    )


class Few(km.Program):
    @km.handler
    def evaluate(self):
        for batch in self.arrive(Short, batch=8):
            for _message in batch:
                self.consume()


class Wide(km.Program):
    given: km.L1[km.bf16, 1, 1, 32, 32]

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Question, batch=32):
            self.given.write(batch.features)  # 40 values a row of 32
            for _message in batch:
                self.consume()


class Unwritten(km.Program):
    result: km.L1[km.fp32, 1, 1, 32, 32]

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Question, batch=32):
            for row, message in enumerate(batch):
                message.answer = self.result[row, 0:2]  # nothing wrote it
                self.consume()


class Shorter(km.Program):
    given: km.L1[km.fp32, 1, 1, 32, 32]

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Question, batch=32):
            acc = km.tile.zeros(km.fp32, 1)
            self.given.write(acc)
            for row, message in enumerate(batch):
                message.answer = self.given[row, 0:1]  # one value of two
                self.consume()


@pytest.mark.parametrize(
    "cls, line, why",
    [
        (Few, "self.arrive(Short, batch=8)", "a batch of 8 of messages without a body"),
        (Wide, "# 40 values a row of 32", "features is 40 values of bfloat16"),
        (Unwritten, "# nothing wrote it", "self.result is not written above"),
        (Shorter, "# one value of two", "message.answer takes 2 values"),
    ],
)
def test_what_is_refused_names_its_line(cls, line, why):
    with pytest.raises(Refused, match=rf"line {line_of(line)}, .*{why}"):
        cls(log=quiet)


class Placed(km.Program):
    @km.handler
    def evaluate(self):
        for message in self.arrive(Short):
            self.forward(self.x, message)


def test_a_rectangles_place_in_a_class_with_a_message_loop_is_refused():
    with pytest.raises(Refused, match="Placed: self.x, self.y or a broadcast"):
        Placed(log=quiet)


def test_a_value_of_a_tiles_row_lies_in_its_face():
    """km_batch.hpp's tile_row_at against the host's tiles."""
    from_header = np.empty((32, 64), np.int64)
    for row in range(32):
        for column in range(64):
            face = column // 32 * 4 + row // 16 * 2 + column // 16 % 2
            from_header[row, column] = face * 256 + row % 16 * 16 + column % 16
    values = np.arange(32 * 64, dtype=np.float32).reshape(32, 64)
    raw = formats.to_bytes(values, "float32", "tile")[0].reshape(-1).view(np.float32)
    assert np.array_equal(raw[from_header], values)


def test_the_kernel_starts_packing_in_the_format_of_its_one_packed_field():
    """No line changes the packer's format when one field alone is packed."""
    assert "compute_kernel_hw_startup(kFieldW, kFieldResult);" in text(
        made(Layer), "compute.cpp"
    )


class Deep(km.Program):
    w: km.L1[km.bf16, 2, 2, 32, 32]
    given: km.L1[km.bf16, 1, 2, 32, 32]
    first: km.L1[km.bf16, 1, 2, 32, 32]
    second: km.L1[km.bf16, 1, 2, 32, 32]
    result: km.L1[km.fp32, 1, 2, 32, 32]

    @km.handler
    def load(self, w: km.Tensor):
        self.w.fill(km.Stream(w.tiles[0:2, 0:2]))

    @km.handler
    def evaluate(self):
        for batch in self.arrive(Question, batch=16):
            self.given.write(batch.features)
            one = km.tile.zeros(km.fp32, 2)
            one += project(self.given, self.w)
            self.first.write(one)
            two = km.tile.zeros(km.fp32, 2)
            two += project(self.first, self.w)
            self.second.write(two)
            three = km.tile.zeros(km.fp32, 2)
            three += project(self.second, self.w)
            self.result.write(three)
            for row, question in enumerate(batch):
                question.answer = self.result[row, 0:2]
                question.features = None
                self.forward(question.origin, question)


def test_sums_after_a_write_start_at_the_first_dst_tile():
    """Each write gives DST back, so a network's depth is not held to its tiles."""
    kernel = text(Deep(log=quiet, w=weight(2, 2)), "compute.cpp")
    assert kernel.count("fill_tile(0, 0.0f);") == 3
    assert "fill_tile(2, 0.0f);" not in kernel
