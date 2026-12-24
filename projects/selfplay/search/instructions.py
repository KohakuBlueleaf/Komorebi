"""Counts what the search executes on the card's CPU: the game of stand_in.hpp built by
the card's compiler (TT_METAL_HOME), run by rv32.cpp; its record must be the host's.
`python projects/selfplay/search/instructions.py [simulations ...]`"""

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.train import native

HERE = Path(__file__).resolve().parent
FLAGS = "-mcpu=tt-bh -std=c++17 -O3 -ffreestanding -nostdlib"
PLACES = "-Wl,--section-start=.first=0,-Ttext=0x100,-N,--no-warn-rwx-segments"
PARTS = ("select", "expand", "one_legal_moves", "advance")


def count(simulations):
    """The counted game: sums, a part's four counters in a list (instructions, loads and
    stores of L1, divisions), and `exact`, its record against the host's."""
    tools = Path(os.environ["TT_METAL_HOME"]) / "runtime/sfpi/compiler/bin"
    build = HERE.parent / "build"
    build.mkdir(exist_ok=True)
    rv32, linked, image = (build / name for name in ("rv32", "game.elf", "game.bin"))
    cxx = os.environ.get("CXX", "g++")
    subprocess.run(
        [cxx, "-std=c++20", "-O2", HERE / "rv32.cpp", "-o", rv32], check=True
    )
    card = [
        tools / "riscv-tt-elf-g++",
        *FLAGS.split(),
        PLACES,
        f"-DSIMULATIONS={simulations}",
    ]
    subprocess.run([*card, HERE / "instructions.cpp", "-o", linked], check=True)
    objcopy = tools / "riscv-tt-elf-objcopy"
    subprocess.run([objcopy, "-O", "binary", linked, image], check=True)
    done = subprocess.run([rv32, image], stdout=subprocess.PIPE, text=True, check=True)
    sums = {}
    for line in done.stdout.splitlines():
        name, value = line.split()
        sums.setdefault(name, []).append(int(value))
    record = native.stand_in_games(1, simulations)[0, :4].tolist()
    exact = sums.pop("record") == record
    return {"exact": exact, **{k: v if k in PARTS else v[0] for k, v in sums.items()}}


if __name__ == "__main__":
    for simulations in map(int, sys.argv[1:] or ["128"]):
        got = count(simulations)
        each = {k: [round(n / got["simulations"], 1) for n in got[k]] for k in PARTS}
        print(json.dumps({"root_visits": simulations, "a_simulation": each, **got}))
