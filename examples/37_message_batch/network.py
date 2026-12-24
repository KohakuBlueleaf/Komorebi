"""The message batch example on a card: a two-layer network held in the L1 of a few
ranks answers questions that arrive as messages from the others. A packet's questions
are the rows of one tile: they are evaluated together. Checked against float64. See
README.md."""

import argparse
import json
import sys
import time

import numpy as np

import komorebi as km
from komorebi.bench import power

STARTED = time.monotonic()
FEATURES, HIDDEN, OUTPUTS = 128, 128, 8  # values of a question, a layer, an answer
QUESTIONS = 96  # a rank's most: their answers are words of its L1
CYCLES = QUESTIONS * OUTPUTS  # then a batch size's cycles and batches, sizes 0 to 32
BATCHES = CYCLES + 33


class Question(km.Message):
    """A question: the rank that asks, the input's row there; its values on the way to
    the network, the network's answer on the way back."""

    origin: int
    row: int
    answer: km.Values[km.fp32, OUTPUTS]
    features: km.Body[km.bf16, FEATURES]


@km.tile_function(fidelity="HiFi4")
def project(a, w):
    return a @ w


@km.tile_function
def relu(x):
    return km.relu(x)


class Network(km.Program):
    """load keeps the weights; ask, read, evaluate and keep are one run: a question's
    way from its row in DRAM to the network and back."""

    w1: km.L1[km.bf16, FEATURES // 32, HIDDEN // 32, 32, 32]
    w2: km.L1[km.bf16, HIDDEN // 32, 1, 32, 32]
    x: km.L1[km.bf16, 1, FEATURES // 32, 32, 32]  # row i: the batch's question i
    h: km.L1[km.bf16, 1, HIDDEN // 32, 32, 32]
    y: km.L1[km.fp32, 1, 1, 32, 32]
    words: km.L1[km.u32, BATCHES + 33]

    @km.handler
    def load(self, w1: km.Tensor, w2: km.Tensor):
        self.w1.fill(km.Stream(w1.tiles[0 : FEATURES // 32, 0 : HIDDEN // 32]))
        self.w2.fill(km.Stream(w2.tiles[0 : HIDDEN // 32, 0:1]))

    @km.handler
    def ask(self, inputs: km.Tensor, questions: int, window: int, servers: int):
        for word in range(BATCHES + 33):
            self.words[word] = 0
        if self.seeding():
            for index in range(window * (self.rank >= servers)):
                first = Question(origin=self.rank, row=index)
                self.send(self.rank, first)
        for question in self.arrive():
            row = (self.rank - servers) * questions + question.row
            self.fetch(inputs.pages(row, 1), question, to=Network.read)

    @km.handler
    def read(self, servers: int):
        for question, page in self.arrive():
            question.features = page[0 : FEATURES // 2]  # two values a word
            self.forward(self.rank % servers, question, to=Network.evaluate)

    @km.handler
    def evaluate(self):
        for batch in self.arrive(batch=32):
            began = km.cxx("began = km::wall();", gives=int)
            self.x.write(batch.features)
            hidden = km.tile.zeros(km.fp32, HIDDEN // 32)
            hidden += project(self.x, self.w1)
            self.h.write(relu(hidden))
            out = km.tile.zeros(km.fp32, 1)
            out += project(self.h, self.w2)
            self.y.write(out)
            for row, question in enumerate(batch):
                question.answer = self.y[row, 0:OUTPUTS]
                question.features = None
                self.forward(question.origin, question, to=Network.keep)
            ended = km.cxx("ended = km::wall();", gives=int)
            self.words[CYCLES + batch.count] += ended - began
            self.words[BATCHES + batch.count] += 1

    @km.handler
    def keep(self, inputs: km.Tensor, questions: int, window: int, servers: int):
        for question in self.arrive():
            for value in range(OUTPUTS):
                self.words[question.row * OUTPUTS + value] = question.answer[value]
            question.row += window
            if question.row < questions:
                row = (self.rank - servers) * questions + question.row
                self.fetch(inputs.pages(row, 1), question, to=Network.read)
            else:
                self.consume()


def log(message):
    """A progress line with seconds since start, flushed."""
    print(f"[{time.monotonic() - STARTED:7.2f}] {message}", flush=True)


def bfloat16(values):
    """`values` cut to bfloat16, as float32."""
    bits = np.asarray(values, np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def reference(inputs, w1, w2):
    """The network in float64."""
    hidden = np.maximum(inputs.astype(np.float64) @ w1.astype(np.float64), 0)
    return hidden @ w2.astype(np.float64)


def batch_times(words, servers, clock_mhz):
    """{batch size: [its batches, the mean microseconds of one]} over the servers."""
    cycles = words[:servers, CYCLES:BATCHES].sum(0, dtype=np.uint64)
    batches = words[:servers, BATCHES : BATCHES + 33].sum(0, dtype=np.uint64)
    return {
        int(n): [int(batches[n]), round(float(cycles[n] / batches[n]) / clock_mhz, 2)]
        for n in np.flatnonzero(batches)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--count", type=int, default=0, help="cores (0: all)")
    parser.add_argument("--servers", type=int, nargs="+", default=[4])
    parser.add_argument("--window", type=int, nargs="+", default=[8])
    parser.add_argument("--questions", type=int, default=QUESTIONS, help="a rank")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    w1 = bfloat16(rng.normal(0, FEATURES**-0.5, (FEATURES, HIDDEN)))
    w2 = np.zeros((HIDDEN, 32), np.float32)
    w2[:, :OUTPUTS] = bfloat16(rng.normal(0, HIDDEN**-0.5, (HIDDEN, OUTPUTS)))
    runs = []
    with km.Session(log=log) as session:
        grid, cores = session.grid, session.grid[0] * session.grid[1]
        inputs = bfloat16(rng.normal(0, 1, (cores * args.questions, FEATURES)))
        halves = (inputs.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
        rows = session.tensor(halves.view(np.uint32), "uint32")
        weights = [session.tensor(w, "bfloat16", "tile") for w in (w1, w2)]
        words = np.zeros((cores, BATCHES + 33), np.uint32)
        words = session.tensor(words, "uint32", shard_grid=grid)
        program = Network(
            w1=weights[0], w2=weights[1], inputs=rows, words=words, log=log
        ).dynamic(
            "ask",
            "read",
            "evaluate",
            "keep",
            max_live=1 << 13,
            queue_messages=1 << 13,
        )
        run = session.load(program, deadline=5.0, wait=1.0)
        count = args.count or session.ranks
        ranks = count - program.messages.counters
        run.wait(run.submit(Network.load, (0, count), args=weights))
        for servers in args.servers:
            asked = (ranks - servers) * args.questions
            expected = reference(inputs[:asked], w1, w2[:, :OUTPUTS])
            for window in args.window * args.repeat:
                given = (rows, args.questions, window, servers)
                event = run.wait(
                    run.submit(Network.ask, (0, count), args=given, exclusive=True)
                )
                (raw,) = session.read(words)  # the program stays loaded
                got = raw.view(np.uint32)
                answers = got[servers:ranks, : args.questions * OUTPUTS].copy()
                answers = answers.view(np.float32).reshape(asked, OUTPUTS)
                error = np.abs(answers - expected) / np.abs(expected).max()
                record = {
                    "servers": servers,
                    "window": window,
                    "event": event.kind,
                    "questions": asked,
                    "largest_error": float(f"{error.max():.3g}"),
                    "rms_error": float(f"{np.sqrt((error**2).mean()):.3g}"),
                    "microseconds": round(event.microseconds, 1),
                    "questions_a_second": round(asked / event.microseconds * 1e6),
                    "batches": batch_times(got, servers, 1350),
                }
                # the hidden layer is kept in bfloat16: 8 significant bits
                record["ok"] = event.kind == "done" and bool(error.max() < 2**-8)
                runs.append(record)
                log(json.dumps(record))
        run.stop()
    ok = all(one["ok"] for one in runs)
    print(json.dumps(power.clocked({"ok": ok, "runs": runs})), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
