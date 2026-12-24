"""The training loop: self-play, training, a match of the new network with the one that
plays, kept when it wins clearly. `python projects/selfplay/train/run.py OUT --help`."""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.net import model
from projects.selfplay.reference import endgames
from projects.selfplay.train import learn, play

MATCH = 400  # games against the network before; the new one needs CLEAR of the points
CLEAR = 0.55
DEPTHS = (2, 4, 6)


def alone(gpu):
    """True when no process computes on the GPU but this one."""
    query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    pids = subprocess.run([*query, "-i", str(gpu)], capture_output=True, text=True)
    return pids.returncode == 0 and len(pids.stdout.split()) <= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--size", choices=model.SIZES, default="medium")
    parser.add_argument("--minutes", type=float, default=120)
    parser.add_argument("--games", type=int, default=8192, help="a generation")
    parser.add_argument("--simulations", type=int, default=128, help="a move")
    parser.add_argument("--steps", type=int, default=2000, help="a generation")
    parser.add_argument("--window", type=int, default=20, help="generations kept")
    parser.add_argument("--threads", type=int, default=play.THREADS)
    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # nvidia-smi's numbers
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.out.mkdir(parents=True, exist_ok=True)
    solved = endgames.make(512)
    learner = learn.Learner(model.SIZES[args.size], "cuda:0")
    best = copy.deepcopy(learner.network)
    first = learn.evaluator(copy.deepcopy(best))
    model.save(args.out / "kept_000.npz", best.arrays())
    log = (args.out / "log.jsonl").open("a")
    kept, rows, began = 0, 0, time.time()
    generation = 0
    while time.time() - began < 60 * args.minutes:
        if not alone(args.gpu):
            print(f"GPU {args.gpu} has another process: stopped")
            break
        generation += 1
        start = time.time()
        now = learn.evaluator(best)
        turns = play.selfplay(
            now, args.games, args.simulations, generation, args.threads
        )
        played = time.time()
        learner.add(*turns, args.window)
        rows += len(turns[2])
        left = 1 - (played - began) / (60 * args.minutes)
        learner.adam.param_groups[0]["lr"] = 1e-3 * max(0.05, min(1.0, 2 * left))
        policy, value = learner.train(args.steps)
        trained = time.time()
        new = learn.evaluator(learner.network)
        score, score_first, *score_alpha_beta = play.match(
            [new, now, first],
            [(0, 1), (0, 2), *((0, -depth) for depth in DEPTHS)],
            MATCH,
            args.simulations,
            args.threads,
            seed=generation,
        )
        good, sign = play.endgames(new, *solved, args.simulations, args.threads)
        row = {
            "generation": generation,
            "minutes": (time.time() - began) / 60,
            "positions": rows,
            "policy_loss": policy,
            "value_loss": value,
            "score_before": score,
            "kept": score >= CLEAR,
            "score_first": score_first,
            "score_alpha_beta": score_alpha_beta,
            "endgame_moves": good,
            "endgame_signs": sign,
            "seconds": [played - start, trained - played, time.time() - trained],
        }
        if score >= CLEAR:
            kept += 1
            best = copy.deepcopy(learner.network)
            model.save(args.out / f"kept_{kept:03d}.npz", best.arrays())
        print(json.dumps(row), file=log, flush=True)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
