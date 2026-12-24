"""Questions of a thread each to a network of the size a player of Othello needs: 128
inputs, three hidden layers of 512 with biases, 61 answers, weights in bfp8_b. Checked
against numpy. See README.md."""

import argparse
import sys

import ask
import numpy as np

import komorebi as km

INPUTS, HIDDEN, OUTPUTS = 128, 512, 61
WORDS = ask.WORDS


@km.tile_function(fidelity="HiFi2")
def layer(x, w, b):
    return x @ w + b


class Wide(km.Program):
    QUESTIONS = km.constant(1024)
    questions: km.Home[km.Words[WORDS], QUESTIONS]
    answers: km.Home[km.Floats[OUTPUTS], QUESTIONS]
    best: km.Home[km.u32, QUESTIONS]  # the place of an answer's largest value
    w1: km.Copies[km.bfp8_b, INPUTS, HIDDEN]
    w2: km.Copies[km.bfp8_b, HIDDEN, HIDDEN]
    w3: km.Copies[km.bfp8_b, HIDDEN, HIDDEN]
    w4: km.Copies[km.bfp8_b, HIDDEN, OUTPUTS]
    b1: km.Copies[km.bf16, HIDDEN]
    b2: km.Copies[km.bf16, HIDDEN]
    b3: km.Copies[km.bf16, HIDDEN]
    b4: km.Copies[km.bf16, OUTPUTS]

    @km.batch(32)
    def network(self, questions: km.Words[WORDS]) -> km.Floats[OUTPUTS]:
        x = km.rows(ask.bits(question) for question in questions)
        first = ask.relu(layer(x, self.w1, self.b1))
        second = ask.relu(layer(first, self.w2, self.b2))
        third = ask.relu(layer(second, self.w3, self.b3))
        return layer(third, self.w4, self.b4)

    @km.thread
    def asks(self, i: km.u32):
        km.go(self.questions[i])
        question: km.Words[WORDS] = self.questions[i]
        answer: km.Floats[OUTPUTS] = km.ask(self.network[i], question)
        best = 0
        for place in range(OUTPUTS):
            if answer[place] > answer[best]:
                best = place
        km.emit(self.best[i], best)
        km.emit(self.answers[i], answer)


def weights(rng, exact):
    """Every matrix by name: a few weights of 1 and -1 a column, whose sums no format
    rounds (`exact`), or normal ones."""
    made = {}
    shapes = [(INPUTS, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, HIDDEN), (HIDDEN, OUTPUTS)]
    for layer_, (rows, columns) in enumerate(shapes, 1):
        if exact:
            w = rng.integers(-1, 2, (rows, columns)) * (
                rng.random((rows, columns)) < 4 / rows
            )
            b = rng.integers(-8, 9, columns)
        else:
            w = rng.normal(size=(rows, columns)) / np.sqrt(rows)
            b = rng.normal(size=columns) / 10
        made |= {f"w{layer_}": w, f"b{layer_}": b}
    return made


def answers(questions, given):
    """The network in float64."""
    x = questions[:, :, None] >> np.arange(32, dtype=np.uint32) & 1
    x = x.reshape(len(questions), INPUTS).astype(np.float64)
    for layer_ in range(1, 5):
        x = x @ given[f"w{layer_}"] + given[f"b{layer_}"]
        x = np.maximum(x, 0) if layer_ < 4 else x
    return x


def log(line):
    print(line, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--servers", type=int, default=12)
    parser.add_argument("--frames", type=int, default=32, help="questions out a core")
    parser.add_argument("--each", type=int, default=96, help="questions a core asks")
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    good = True
    with km.Session(log=log) as session:
        ranks = args.ranks or session.ranks - 2
        askers = ranks - args.servers
        count = askers * args.each
        own = [i % askers for i in range(count)]  # where thread i starts
        questions = rng.integers(0, 1 << 32, (count, WORDS), np.uint32)
        for exact in (True, False):
            given = weights(rng, exact)
            program = Wide(
                session,
                ranks=ranks,
                place={
                    "network": range(askers, ranks),
                    "questions": own,
                    "answers": own,
                    "best": own,
                },
                frames=args.frames,
                QUESTIONS=count,
                questions=questions,
                **given,
            )
            event = program.run(Wide.asks, count)
            wanted = answers(questions, given)
            found = program.answers.read()
            error = found - wanted
            relative = np.sqrt((error**2).mean() / (wanted**2).mean())
            good = good and (not error.any() if exact else relative < 0.02)
            good = good and bool((program.best.read() == found.argmax(1)).all())
            print(
                f"{askers} cores ask {count:,} questions of {args.servers}: "
                f"{count / event.microseconds:.2f} million a second, "
                f"{program.batch:.1f} together; "
                + (
                    f"{(error != 0).sum()} of {error.size:,} answers not exact"
                    if exact
                    else f"error {relative:.2e} of the answers' root mean square"
                )
            )
            del program
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
