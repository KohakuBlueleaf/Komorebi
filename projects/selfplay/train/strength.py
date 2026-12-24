"""What a saved network is worth: `python projects/selfplay/train/strength.py NET.npz`
prints its scores against alpha-beta, its solved endgames, and the error of the card's
arithmetic, in about a minute on a GPU."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.net import model
from projects.selfplay.reference import endgames
from projects.selfplay.train import learn, native, play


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
    parser.add_argument("network", type=Path)
    parser.add_argument("--device", default="cuda:0", help="the network's in float32")
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--games", type=int, default=400, help="a match")
    parser.add_argument("--depths", type=int, nargs="*", default=[2, 4, 6])
    parser.add_argument("--threads", type=int, default=play.THREADS)
    args = parser.parse_args()
    network = learn.evaluator(learn.load(args.network, args.device))
    options = (args.simulations, args.threads)
    pairs = [(0, -depth) for depth in args.depths]
    scores = play.match([network], pairs, args.games, *options)
    solved = endgames.make(512)
    best = np.sign(solved[1])
    positions = np.concatenate(
        [native.random_positions(500, plies, 11) for plies in range(6, 54, 6)]
    )
    layers = model.load(args.network)
    row = {
        "alpha_beta": dict(zip(args.depths, scores)),
        "endgames": play.endgames(network, *solved, *options),
        "won_drawn_lost": [float((best == result).mean()) for result in (1, 0, -1)],
        "card_error": {
            f"{dtype} {fidelity}": card_error(layers, dtype, fidelity, positions)
            for dtype in model.TILE_BYTES
            for fidelity in model.PRODUCT_CYCLES
        },
    }
    print(json.dumps(row, indent=1))


if __name__ == "__main__":
    main()
