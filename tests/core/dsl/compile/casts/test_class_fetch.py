"""self.fetch from a class: a message goes on once its page is in L1, to a handler that
takes pages; the waiting form; what the class asks of .dynamic(); what is refused; the
give-up's text (no card)."""

from pathlib import Path

import numpy as np
import pytest
from chain_fixture import Pages, quiet

import komorebi as km
from komorebi import abi
from komorebi.device.tensor import Tensor
from komorebi.dsl.compile.records import Refused
from komorebi.program.description import messages_header
from komorebi.session import messages_gave


class Thread(km.Message):
    state: int
    steps: int


class Aligned(Pages):
    aligned_page_size = 4096


def table():
    return Tensor(Aligned(4096, 64, 0x100000), (64, 1024), "uint32", "row")


def made(cls, **given):
    return cls(log=quiet, table=table(), **given)


def compute(program):
    return (Path(program.built.folder) / "compute.cpp").read_text()


def line_of(text):
    lines = Path(__file__).read_text().splitlines()
    return next(number for number, line in enumerate(lines, 1) if text in line)


class Walk(km.Program):
    @km.handler
    def walk(self, table: km.Tensor, pages: int):
        for thread in self.arrive():
            self.fetch(table.pages(thread.state % pages, 1), thread, to=Walk.read)

    @km.handler
    def read(self, table: km.Tensor):
        for thread, page in self.arrive():
            thread.state = thread.state + page[3]
            thread.steps -= 1
            if thread.steps == 0:
                self.consume()
            else:
                self.fetch(table.pages(thread.state, 2), thread, to=Walk.read)


class Waits(km.Program):
    @km.handler
    def walk(self, table: km.Tensor):
        for thread in self.arrive():
            for step in range(3):
                page = self.fetch(table.pages(thread.state + step, 1))
                thread.steps += page[0]
            self.consume()


def test_a_message_goes_on_with_its_page():
    program = made(Walk)
    text = compute(program)
    assert (
        "km_messages.fetch(km::FetchPages{table, 4096u, (thread[kThreadState] % "
        "pages), 1u}, thread, kHandlerRead);"
    ) in text
    assert "page = km_packet.page(km_arrived).words();" in text
    assert "(thread[kThreadState] + page[3])" in text
    assert program.message_needs == {
        "message_bytes": 64,
        "fetch_pages": 8,
        "fetch_bytes": 8192,  # two pages: the most a line asks for
    }


def test_the_waiting_form_leaves_when_the_run_gave_up():
    text = compute(made(Waits))
    assert "km_fetched_page = km_messages.fetch_now(km::FetchPages{table, 4096u" in text
    assert "if (!km_fetched_page) {" in text


def test_dynamic_takes_what_the_lines_need():
    program = made(Walk).dynamic("walk", "read", fetch_pages=16)
    assert program.messages.fetch_pages == 16
    assert program.messages.fetch_bytes == 8192
    with pytest.raises(km.ProgramError, match="fetch_bytes=4096.*need 8192"):
        made(Walk).dynamic("walk", "read", fetch_bytes=4096)
    with pytest.raises(km.ProgramError, match="message_bytes=128.*need 64"):
        made(Walk).dynamic("walk", "read", message_bytes=128)


class NoPage(km.Program):
    @km.handler
    def walk(self, table: km.Tensor):
        for thread in self.arrive():
            self.fetch(table.pages(0, 1), thread, to=NoPage.walk)


class ByQueue(km.Program):
    @km.handler
    def walk(self, table: km.Tensor):
        for thread in self.arrive():
            self.forward(self.rank, thread, to=ByQueue.read)

    @km.handler
    def read(self):
        for _thread, _page in self.arrive():
            self.consume()


class ManyPages(km.Program):
    @km.handler
    def walk(self, table: km.Tensor, n: int):
        for thread in self.arrive():
            page = self.fetch(table.pages(0, n))
            thread.state = page[0]


class PlainHandler(km.Program):
    @km.handler
    def copy(self, table: km.Tensor):
        _first = self.fetch(table.pages(0, 1))


@pytest.mark.parametrize(
    "cls, line, why",
    [
        (NoPage, "to=NoPage.walk", "walk takes no page"),
        (ByQueue, "to=ByQueue.read", "read takes each message with a page"),
        (ManyPages, "table.pages(0, n)", "sizes its L1 slots"),
        (PlainHandler, "_first = self.fetch(", "a fetch is a dynamic handler's"),
    ],
)
def test_what_is_refused_names_its_line(cls, line, why):
    with pytest.raises(Refused, match=rf"line {line_of(line)}, .*{why}"):
        made(cls)


def test_the_timeout_names_a_fetch_and_why():
    h = abi.headers()
    blocks = np.zeros((1, h["KM_CONTROL_BYTES"] // 4), np.uint32)
    gave = (h["KM_CONTROL_MESSAGES"] + h["KM_MESSAGES_GAVE"]) // 4
    blocks[0, gave : gave + 4] = [h["kWhereMessagesFetch"], 70, 1, 2]
    words = [0] * h["KMD_H_WORDS"]
    words[h["KMD_H_MESSAGES_GAVE"]] = 1
    named = messages_gave.named({"x280_cores": words}, blocks, h)
    assert named["text"] == "fetch (page 70: past its tensor's last page)"
    assert set(messages_gave.FETCH) == {
        messages_header()[0][f"kFetch{why}"]
        for why in ("Size", "Range", "Far", "Late", "Many")
    }
