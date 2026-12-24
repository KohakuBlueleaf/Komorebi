"""Connect four against itself: many games a core, each a thread that keeps its search
tree and asks other cores what a position is worth. See README.md."""

import argparse
import functools
import sys

import connect
import numpy as np
from connect import Tree

import komorebi as km


class SelfPlay(km.Program):
    SIMULATIONS = km.constant(32)
    GAMES = km.constant(64)
    # a game's winner, its moves, and the sum of every answer it was given
    results: km.Home[km.Floats[3], GAMES]

    def worth(self, board: km.Words[2]) -> km.fp32:
        return connect.evaluate(board)

    @km.thread
    def game(self, seed: km.u32):
        tree: km.Held[Tree] = Tree(seed)
        total = 0.0
        while not tree.over:
            for _ in range(self.SIMULATIONS):
                leaf = tree.select()
                value: km.fp32 = km.ask(self.worth[seed + leaf], tree.board(leaf))
                tree.backup(leaf, value)
                total += value
            tree.play()
        km.emit(self.results[seed], km.Floats[3](tree.winner, tree.moves, total))


HIDDEN = 128


@km.tile_function(fidelity="HiFi4")
def layer(x, weights):
    return x @ weights


@km.tile_function
def relu(x):
    return km.relu(x)


class NetworkPlay(SelfPlay):
    """The same games, their positions judged by a network: the questions that reach a
    core together are the rows of one matrix."""

    w1: km.Copies[km.bf16, connect.PLANES, HIDDEN]
    w2: km.Copies[km.bf16, HIDDEN, HIDDEN]
    w3: km.Copies[km.bf16, HIDDEN, 1]

    @km.batch(32)
    def worth(self, boards: km.Words[2]) -> km.fp32:
        x = km.rows(connect.planes(board) for board in boards)
        first = relu(layer(x, self.w1))
        second = relu(layer(first, self.w2))
        return layer(second, self.w3)


def random_weights(seed=1):
    """Weights of -1, 0 and 1, the last layer's over 4096: the sums are small whole
    numbers, which the matrix unit adds without an error."""
    rng = np.random.default_rng(seed)
    shapes = {
        "w1": (connect.PLANES, HIDDEN),
        "w2": (HIDDEN, HIDDEN),
        "w3": (HIDDEN, 1),
    }
    weights = {name: rng.integers(-1, 2, shape) for name, shape in shapes.items()}
    return {**weights, "w3": weights["w3"] / 4096}


def rounded(values):
    """To bfloat16's 8 bits, half away from zero, as the packer keeps a matrix between
    two layers (none here is negative)."""
    mantissa, exponent = np.frexp(values)
    return np.ldexp(np.floor(np.ldexp(mantissa, 8) + 0.5), exponent - 8)


def network(weights, board):
    """The network's answer as the card works it out."""
    x = np.array([word >> bit & 1 for word in (board[0], board[0] ^ board[1])
                  for bit in range(32)], np.float64)  # fmt: skip
    first = rounded(np.maximum(x @ weights["w1"], 0))
    second = rounded(np.maximum(first @ weights["w2"], 0))
    return np.float32((second @ weights["w3"])[0])


def played(seed, simulations, worth):
    """The same game played in Python: its winner, its moves, its answers' sum."""
    tree = km.Held[Tree](seed)
    total = np.float32(0)
    while not tree.over:
        for _ in range(simulations):
            leaf = tree.select()
            value = np.float32(worth(tree.board(leaf)))
            tree.backup(leaf, value)
            total += value
        tree.play()
    return tree.winner, tree.moves, total


def log(line):
    print(line, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--each", type=int, default=8, help="games a core, in all")
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument(
        "--frames", type=int, nargs="+", default=[1, 4, 8], help="games a core at once"
    )
    parser.add_argument(
        "--network", type=int, default=0, help="cores that hold a network (0: playouts)"
    )
    parser.add_argument(
        "--check", type=int, default=64, help="games played again in Python"
    )
    args = parser.parse_args()
    cls, place, weights, worth = SelfPlay, {}, {}, connect.evaluate
    exact, results = True, None
    with km.Session(log=log) as session:
        ranks = args.ranks or session.ranks - 2
        players = ranks - args.network
        if args.network:
            cls, weights = NetworkPlay, random_weights()
            place = {"worth": range(players, ranks)}  # which play no games
            worth = functools.partial(network, weights)
        print(cls.report())
        games = players * args.each
        for frames in args.frames:
            program = cls(
                session,
                ranks=ranks,
                place=place,
                frames=frames,
                GAMES=games,
                SIMULATIONS=args.simulations,
                **weights,
            )
            event = program.run(cls.game, games)
            found = program.results.read()
            results = found if results is None else results
            exact = exact and bool((found == results).all())
            text = (
                f"{players} cores play {games} games, {frames} at once: "
                f"{event.microseconds / 1000:,.1f} ms, busy "
                f"{100 * program.busy[:players].mean():.0f} % of it"
            )
            if args.network:
                text += (
                    f"; {args.network} with the network, busy "
                    f"{100 * program.busy[players:].mean():.0f} %, "
                    f"{program.batch:.1f} questions together"
                )
            print(text)
    few = min(args.check, games)
    with np.errstate(over="ignore"):  # words wrap at 2^32
        wanted = [played(seed, args.simulations, worth) for seed in range(few)]
    exact = exact and bool((results[:few] == np.array(wanted)).all())
    print(
        f"{'exact' if exact else 'NOT exact'}: every run the same, and the first "
        f"{few} games as Python plays them; winners "
        f"{np.bincount(results[:, 0].astype(int), minlength=3).tolist()}, "
        f"{results[:, 1].mean():.1f} moves a game"
    )
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
