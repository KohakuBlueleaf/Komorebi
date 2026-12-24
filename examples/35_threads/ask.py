"""Example 37's pool written straight: a thread a question, asked of the few cores that
hold a network of two layers; the questions that reach a core together are the rows of
one matrix. Checked against numpy. See README.md."""

import argparse
import sys

import numpy as np

import komorebi as km

INPUTS, HIDDEN, OUTPUTS = 128, 128, 8
WORDS = INPUTS // 32  # a question: a bit an input


@km.tile_function(fidelity="HiFi4")
def layer(x, weights):
    return x @ weights


@km.tile_function
def relu(x):
    return km.relu(x)


def bits(question: km.Words[WORDS]) -> km.Floats[INPUTS]:
    values = km.Floats[INPUTS]()
    for word in range(WORDS):
        rest = question[word]
        for bit in range(32):
            values[word * 32 + bit] = rest & 1
            rest >>= 1
    return values


class Pool(km.Program):
    QUESTIONS = km.constant(1024)
    questions: km.Home[km.Words[WORDS], QUESTIONS]
    answers: km.Home[km.Floats[OUTPUTS], QUESTIONS]
    w1: km.Copies[km.bf16, INPUTS, HIDDEN]
    w2: km.Copies[km.bf16, HIDDEN, OUTPUTS]

    @km.batch(32)
    def network(self, questions: km.Words[WORDS]) -> km.Floats[OUTPUTS]:
        x = km.rows(bits(question) for question in questions)
        return layer(relu(layer(x, self.w1)), self.w2)

    @km.thread
    def asks(self, i: km.u32):
        km.go(self.questions[i])
        question: km.Words[WORDS] = self.questions[i]
        answer: km.Floats[OUTPUTS] = km.ask(self.network[i], question)
        km.emit(self.answers[i], answer)


def rounded(values):
    """To bfloat16's 8 bits, half away from zero, as the packer keeps a matrix between
    two layers (none here is negative)."""
    mantissa, exponent = np.frexp(values)
    return np.ldexp(np.floor(np.ldexp(mantissa, 8) + 0.5), exponent - 8)


def log(line):
    print(line, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--servers", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--frames", type=int, default=32, help="questions out a core")
    parser.add_argument("--each", type=int, default=96, help="questions a core asks")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    # small whole numbers, which the matrix unit adds without an error
    w1 = rng.integers(-1, 2, (INPUTS, HIDDEN))
    w2 = rng.integers(-1, 2, (HIDDEN, OUTPUTS))
    exact = True
    with km.Session(log=log) as session:
        ranks = args.ranks or session.ranks - 2
        for servers in args.servers:
            askers = ranks - servers
            count = askers * args.each
            own = [i % askers for i in range(count)]  # where thread i starts
            questions = rng.integers(0, 1 << 32, (count, WORDS), np.uint32)
            program = Pool(
                session,
                ranks=ranks,
                place={
                    "network": range(askers, ranks),  # which ask none
                    "questions": own,
                    "answers": own,
                },
                frames=args.frames,
                QUESTIONS=count,
                questions=questions,
                w1=w1,
                w2=w2,
            )
            event = program.run(Pool.asks, count)
            x = questions[:, :, None] >> np.arange(32, dtype=np.uint32) & 1
            hidden = rounded(np.maximum(x.reshape(count, INPUTS) @ w1, 0))
            same = bool((program.answers.read() == (hidden @ w2)).all())
            exact = exact and same
            print(
                f"{askers} cores ask {count:,} questions of {servers}: "
                f"{count / event.microseconds:.2f} million a second, "
                f"{program.batch:.1f} together, the network's cores busy "
                f"{100 * program.busy[askers:].mean():.0f} %, "
                f"{'exact' if same else 'NOT exact'}"
            )
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
