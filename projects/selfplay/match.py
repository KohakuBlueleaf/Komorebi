"""The card against alpha-beta or another network: every game at once, a search for each
game where the card is to move. python projects/selfplay/match.py NETWORK.npz"""

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from projects.selfplay import othello
from projects.selfplay.net import model
from projects.selfplay.train import native, play

PASS = 64


def match(search, openings, opponents):
    """The card's score, 0 to 1, against each opponent: from every opening it plays both
    sides. A player gives the moves of positions."""
    games = len(opponents) * 2 * len(openings)
    opponent = np.repeat(np.arange(len(opponents)), 2 * len(openings))
    position = np.tile(np.repeat(openings, 2, 0), (len(opponents), 1))
    cards = np.arange(games) % 2 == 0  # whether the card is to move
    over = np.zeros(games, bool)
    while not over.all():
        move = np.full(games, PASS)
        can = native.legal_moves(position).any(1) & ~over
        turns = [(search, can & cards)]
        turns += [(p, can & ~cards & (opponent == i)) for i, p in enumerate(opponents)]
        for player, at in turns:
            if at.any():
                move[at] = player(position[at])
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
    return (won.reshape(len(opponents), -1).mean(1) + 1) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("network", help="a network of train/run.py --size large")
    parser.add_argument("--games", type=int, default=400, help="an opponent")
    parser.add_argument("--depths", type=int, nargs="*", default=[2, 4, 6])
    parser.add_argument("--against", nargs="*", default=[], help="other networks")
    parser.add_argument("--simulations", type=int, default=128)
    args = parser.parse_args()
    openings = native.random_positions(args.games // 2, 8, 1)
    opponents = [partial(play.alpha_beta, depth=depth) for depth in args.depths]
    names = [f"alpha-beta of depth {depth}" for depth in args.depths] + args.against
    with km.Session() as session:
        program = othello.make(session, args.network)
        held, runs, asked = args.network, [], []

        def search(network, positions):
            nonlocal held
            if network != held:
                othello.put(program, network)
                held = network
            event, found = othello.think(program, positions, args.simulations)
            short = (found[:, 2] < args.simulations).sum()
            runs.append((event.microseconds, program.batch, len(positions), short))
            if network == args.network:
                asked.append((positions, found[:, 0]))
            return found[:, 0]

        opponents += [partial(search, network) for network in args.against]
        scores = match(partial(search, args.network), openings, opponents)
    for name, score in zip(names, scores, strict=True):
        print(f"{name}: {score:.3f} in {args.games} games")
    microseconds, batch, searches, short = np.array(runs).T
    print(
        f"{searches.sum():,.0f} searches in {len(runs)} runs, "
        f"{microseconds.sum() / 1000:,.0f} ms, {batch.mean():.1f} questions together; "
        f"{short.sum():.0f} searches cut short"
    )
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
    print(f"the host's search finds the same move in {100 * same.mean():.1f} %")


if __name__ == "__main__":
    main()
