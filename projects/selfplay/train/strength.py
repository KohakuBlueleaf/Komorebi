"""What saved networks are worth: `python projects/selfplay/train/strength.py NET ...`
prints each one's scores against alpha-beta and the first one, its solved endgames, and
the error of the card's arithmetic, --card a match against that too."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.net import model
from projects.selfplay.reference import endgames
from projects.selfplay.train import native, play


def evaluator(layers):
    """The network in float32, its answers rounded to bfloat16 for the games."""

    def evaluate(positions):
        value, logits = model.forward(positions, layers)
        return tuple(model.bits(model.to_bfloat16(x)) for x in (value, logits))

    return evaluate


def card_error(layers, dtype, fidelity, positions):
    """The emulation against float32: the value's RMS and largest error, and how often
    the most likely legal move is the same."""
    hidden = [len(b) for _, b in layers[:-1]]
    value, logits = model.forward(positions, layers)
    tiles = model.weight_tiles(layers, dtype)
    got_value, got_logits = model.emulate(positions, tiles, hidden, fidelity)
    moves = native.legal_moves(positions)
    legal = (moves[:, :, None] >> np.arange(32, dtype=np.uint32) & 1).reshape(-1, 64)
    first, got_first = (
        np.where(legal, x, -np.inf).argmax(1) for x in (logits, got_logits)
    )
    error = got_value - value
    return {
        "value_rms": float(np.sqrt(np.mean(error**2))),
        "value_most": float(np.abs(error).max()),
        "logit_rms": float(np.sqrt(np.mean((got_logits - logits)[legal == 1] ** 2))),
        "same_move": float((first == got_first).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", nargs="+", type=Path)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--games", type=int, default=400, help="a match")
    parser.add_argument("--depths", type=int, nargs="*", default=[2, 4, 6, 8])
    parser.add_argument("--threads", type=int, default=play.THREADS)
    parser.add_argument("--card", action="store_true")
    args = parser.parse_args()
    solved = endgames.make(512)
    positions = np.concatenate(
        [native.random_positions(512, plies, 11) for plies in range(6, 54, 6)]
    )
    first = evaluator(model.load(args.networks[0]))
    for path in args.networks:
        layers = model.load(path)
        network = evaluator(layers)
        players, pairs = [network, first], [(0, -depth) for depth in args.depths]
        pairs.append((0, 1))
        if args.card:
            players.append(model.evaluator(layers, "bfp8_b", "HiFi2"))
            pairs.append((2, 0))
        options = (args.simulations, args.threads)
        scores = play.match(players, pairs, args.games, *options)
        kept, signs = play.endgames(network, *solved, *options)
        row = {
            "network": path.name,
            "alpha_beta": dict(zip(args.depths, scores)),
            "against_first": scores[len(args.depths)],
            "card_against_float": scores[-1] if args.card else None,
            "endgame_moves": kept,
            "endgame_signs": signs,
            "card_error": {
                f"{dtype} {fidelity}": card_error(layers, dtype, fidelity, positions)
                for dtype in model.TILE_BYTES
                for fidelity in model.PRODUCT_CYCLES
            },
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
