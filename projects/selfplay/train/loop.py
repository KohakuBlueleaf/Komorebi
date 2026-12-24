"""The loop with the card: it plays a generation's games, a GPU learns from them, the
new weights go to the card. `python projects/selfplay/train/loop.py OUT NET.npz`; the
same command again goes on after the last network in OUT."""

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.net import model
from projects.selfplay.train import learn, native
from projects.selfplay.train.run import alone

PROGRAM = Path(__file__).resolve().parents[1] / "othello.py"


def played(path):
    """A file of othello.py --out: its rows for learn.py, sums, seconds and start."""
    with np.load(path) as z:
        seconds = {name: float(z[name]) for name in ("open", "play", "read", "runs")}
        results, records, started = z["results"], z["records"], float(z["started"])
    plies, answers, discs, noted, cut = results.astype(np.int32).T
    rows = native.read_games(records, noted, discs, plies.sum())
    sums = {
        "games": len(results),
        "positions": int(plies.sum()),
        "questions": int(answers.sum()),
        "cut": int(cut.sum()),
    }
    return rows, sums, seconds, started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("network", type=Path, help="the one it begins with (large)")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--games", type=int, default=19968, help="a generation")
    parser.add_argument("--steps", type=int, default=2000, help="a generation")
    parser.add_argument("--window", type=int, default=20, help="generations kept")
    parser.add_argument("--rate", type=float, default=2e-4, help="falls to a tenth")
    parser.add_argument(
        "--card", default=sys.executable, help="the command that is Python with a card"
    )
    args = parser.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # nvidia-smi's numbers
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    args.out.mkdir(parents=True, exist_ok=True)
    learner = learn.Learner(model.SIZES["large"], "cuda:0", args.rate)
    network, last = args.network, len(list(args.out.glob("network_*.npz")))
    for generation in range(max(1, last - args.window + 1), last + 1):
        learner.add(*played(args.out / f"games_{generation:03d}.npz")[0], args.window)
        network = args.out / f"network_{last:03d}.npz"
    learner.network.load_state_dict(learn.load(network, "cuda:0").state_dict())
    log = (args.out / "log.jsonl").open("a")
    for generation in range(last + 1, args.generations + 1):
        began = time.time()
        games = args.out / f"games_{generation:03d}.npz"
        command = [*shlex.split(args.card), str(PROGRAM), network]
        command += ["--games", str(args.games), "--out", games]
        subprocess.run([*command, "--seed", str(2**20 * generation)], check=True)
        back = time.time()
        rows, sums, seconds, started = played(games)
        learner.add(*rows, args.window)
        replayed = time.time()
        if not alone(args.gpu):
            print(f"GPU {args.gpu} has another process: stopped")
            break
        left = 1 - (generation - 1) / args.generations
        learner.adam.param_groups[0]["lr"] = args.rate * max(0.1, left)
        policy, value = learner.train(args.steps)
        trained = time.time()
        network = args.out / f"network_{generation:03d}.npz"
        model.save(network, learner.network.arrays())
        seconds |= {
            "wait": started - began,
            "close": back - started - sum(seconds.values()),
            "replay": replayed - back,
            "train": trained - replayed,
            "save": time.time() - trained,
            "all": time.time() - began,
        }
        row = {
            "generation": generation,
            **sums,
            "policy_loss": policy,
            "value_loss": value,
            "seconds": seconds,
        }
        for to in (log, sys.stdout):
            print(json.dumps(row), file=to, flush=True)


if __name__ == "__main__":
    main()
