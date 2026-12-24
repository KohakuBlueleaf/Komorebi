"""The fixed set of solved endgames, from a seeded script: positions of games between
two alpha-beta players of depth 2 after random openings, kept where a move can throw the
result away. `python projects/selfplay/reference/endgames.py OUT.npz`."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.train import native, play

EMPTIES = (8, 10, 12, 14)


def make(each, seed=7):
    """`each` positions with each number of empties of EMPTIES: the positions, the discs
    with best play, and every move's (127: not legal)."""
    openings = native.random_positions(16 * each, 10, seed)
    players = np.full((len(openings), 2), -2)
    turns, _ = play.play([], openings, players, 1)
    empties = 64 - np.bitwise_count(turns["position"]).sum(1)
    kept = []
    for n in EMPTIES:
        positions = np.unique(turns["position"][empties == n], axis=0)
        positions = np.random.default_rng(seed + n).permutation(positions)
        best, moves = native.solve(positions, exact=False)
        loses = ((moves != 127) & (moves < best[:, None])).any(1)
        kept.append(positions[loses][:each])
    positions = np.concatenate(kept)
    return positions, *native.solve(positions)


if __name__ == "__main__":
    rows = dict(zip(("positions", "best", "moves"), make(256)))
    np.savez(sys.argv[1], **rows)
    print({name: row.shape for name, row in rows.items()})
