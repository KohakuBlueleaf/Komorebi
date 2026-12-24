"""Connect four against itself: many games a core, each a thread that keeps its search
tree and asks other cores what a position is worth. See README.md."""

import argparse
import sys

import connect
import numpy as np
from connect import Tree

import komorebi as km


class SelfPlay(km.Program):
    SIMULATIONS = km.constant(32)
    GAMES = km.constant(64)
    results: km.Home[km.Words[2], GAMES]  # a game's winner and its moves

    def worth(self, board: km.Words[2]) -> km.fp32:
        return connect.evaluate(board)

    @km.thread
    def game(self, seed: km.u32):
        tree: km.Held[Tree] = Tree(seed)
        while not tree.over:
            for _ in range(self.SIMULATIONS):
                leaf = tree.select()
                value: km.fp32 = km.ask(self.worth[seed + leaf], tree.board(leaf))
                tree.backup(leaf, value)
            tree.play()
        km.emit(self.results[seed], km.Words[2](tree.winner, tree.moves))


def played(seed, simulations):
    """The same game played in Python: its winner and its moves."""
    tree = km.Held[Tree](seed)
    while not tree.over:
        for _ in range(simulations):
            leaf = tree.select()
            tree.backup(leaf, connect.evaluate(tree.board(leaf)))
        tree.play()
    return tree.winner, tree.moves


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ranks", type=int, help="cores (default: every one)")
    parser.add_argument("--each", type=int, default=8, help="games a core, in all")
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument(
        "--frames", type=int, nargs="+", default=[1, 4, 8], help="games a core at once"
    )
    parser.add_argument(
        "--check", type=int, default=64, help="games played again in Python"
    )
    args = parser.parse_args()
    print(SelfPlay.report())
    exact, results = True, None
    with km.Session() as session:
        ranks = args.ranks or session.ranks - 2
        games = ranks * args.each
        for frames in args.frames:
            program = SelfPlay(
                session,
                ranks=ranks,
                frames=frames,
                GAMES=games,
                SIMULATIONS=args.simulations,
            )
            event = program.run(SelfPlay.game, games)
            found = program.results.read()
            results = found if results is None else results
            exact = exact and bool((found == results).all())
            print(
                f"{ranks} ranks, {games} games, {frames} a core at once: "
                f"{event.microseconds / 1000:,.1f} ms, the cores busy "
                f"{100 * program.busy.mean():.0f} % of it"
            )
    few = min(args.check, games)
    with np.errstate(over="ignore"):  # words wrap at 2^32
        wanted = [played(seed, args.simulations) for seed in range(few)]
    exact = exact and bool((results[:few] == np.array(wanted)).all())
    print(
        f"{'exact' if exact else 'NOT exact'}: every run the same, and the first "
        f"{few} games as Python plays them; winners "
        f"{np.bincount(results[:, 0], minlength=3).tolist()}, "
        f"{results[:, 1].mean():.1f} moves a game"
    )
    sys.exit(0 if exact else 1)


if __name__ == "__main__":
    main()
