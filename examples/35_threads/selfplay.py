"""Connect four against itself: many games a core, each a thread that keeps its search
tree and asks other cores what a position is worth. See README.md."""

import connect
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


if __name__ == "__main__":
    print(SelfPlay.report())
