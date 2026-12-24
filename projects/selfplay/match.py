"""The card against the alpha-beta player: every game at once, a search for each game
where the card is to move. python projects/selfplay/match.py NETWORK.npz"""

import argparse
import sys
from pathlib import Path

import numpy as np

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from projects.selfplay import othello
from projects.selfplay.net import model
from projects.selfplay.train import native, play

PASS = 64


def match(search, openings, depths):
    """The card's score, 0 to 1, against each depth: from every opening it plays both
    sides. `search(positions)` gives the card's moves."""
    games = len(depths) * 2 * len(openings)
    depth = np.repeat(depths, 2 * len(openings))
    position = np.tile(np.repeat(openings, 2, 0), (len(depths), 1))
    cards = np.arange(games) % 2 == 0  # whether the card is to move
    over = np.zeros(games, bool)
    while not over.all():
        move = np.full(games, PASS)
        can = native.legal_moves(position).any(1) & ~over
        for at in (can & cards, *(can & ~cards & (depth == d) for d in depths)):
            if at.any():
                chosen = (
                    search(position[at])
                    if cards[at].all()
                    else play.alpha_beta(position[at], int(depth[at][0]))
                )
                move[at] = chosen
        for i in np.flatnonzero(~over):
            position[i] = native.play(position[i], move[i])
        cards ^= ~over
        after = np.array([native.play(p, PASS) for p in position])
        over |= ~(
            native.legal_moves(position).any(1) | native.legal_moves(after).any(1)
        )
    own, other = (
        np.bitwise_count(position[:, half : half + 2]).sum(1).astype(int)
        for half in (0, 2)
    )
    won = np.sign(own - other) * np.where(cards, 1, -1)
    return (won.reshape(len(depths), -1).mean(1) + 1) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", help="a network of train/run.py --size large")
    parser.add_argument("--games", type=int, default=400, help="a depth")
    parser.add_argument("--depths", type=int, nargs="+", default=[2, 4, 6])
    parser.add_argument("--simulations", type=int, default=128)
    args = parser.parse_args()
    openings = native.random_positions(args.games // 2, 8, 1)
    with km.Session() as session:
        program = othello.make(session, args.network)
        batch, microseconds, asked = [], 0, []

        def search(positions):
            nonlocal microseconds
            event, found = othello.think(program, positions, args.simulations)
            microseconds += event.microseconds
            batch.append(program.batch)
            asked.append((positions, found[:, 0]))
            return found[:, 0]

        scores = match(search, openings, args.depths)
    for depth, score in zip(args.depths, scores, strict=True):
        print(f"alpha-beta of depth {depth}: {score:.3f} in {args.games} games")
    positions, moves = (np.concatenate(at)[:2000] for at in zip(*asked, strict=True))
    evaluate = model.evaluator(model.load(args.network))
    turns, _ = play.play(
        [evaluate],
        positions,
        np.zeros((len(positions), 2)),
        args.simulations,
        most_plies=1,
    )
    same = turns["move"][np.argsort(turns["game"])] == moves
    print(
        f"{len(moves):,} searches in {len(batch)} runs, {microseconds / 1000:,.0f} ms, "
        f"{np.mean(batch):.1f} questions together; the host's search finds the same "
        f"move in {100 * same.mean():.1f} %"
    )


if __name__ == "__main__":
    main()
