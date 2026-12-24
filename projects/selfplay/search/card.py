"""The search on the card's own CPUs: every core plays one game with the stand-in
network of stand_in.hpp, its tree in L1; the records are compared with the host's.
Off the card: `kmr prebuild --cards 0 projects/selfplay/search/card.py`."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from projects.selfplay.train import native

RECORD_WORDS = 128  # stand_in.hpp's
TREE_WORDS = 16384  # tree.hpp's Tree, 64 KiB


class OneGame(km.Program):
    """A game a core, played by the pack CPU alone."""

    tree: km.L1[km.u32, 1, TREE_WORDS] = km.own(push=None, raw=True)

    @km.handler
    def play(self, records: km.Tensor, seed: int, simulations: int):
        game = seed + 2 * self.rank
        out = km.Stream(records.pages(self.rank, 1), write=True)
        km.cxx(
            """
            #include "../../stand_in.hpp"
            if (out != 0) {
                othello::play_stand_in(
                    *reinterpret_cast<othello::Tree*>(
                        get_local_cb_interface(tree).fifo_wr_ptr << 4
                    ),
                    game,
                    simulations,
                    reinterpret_cast<uint32_t*>(out)
                );
            }
            """,
            takes=[self.tree, out, game, simulations],
            on="pack",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    with km.Session() as session:
        cores = session.grid[0] * session.grid[1]
        records = session.empty((cores, RECORD_WORDS), "uint32")
        run = session.load(OneGame(records=records))
        words = (records, args.seed, args.simulations)
        event = run.wait(run.submit(OneGame.play, (0, cores), args=words), timeout=60.0)
        (got,) = session.read(records)
        got = np.asarray(got).view(np.uint32).reshape(cores, RECORD_WORDS)
    expected = np.stack(
        [native.stand_in(args.seed + 2 * i, args.simulations) for i in range(cores)]
    )
    row = {
        "cores": cores,
        "microseconds": event.microseconds,
        "simulations": int(expected[:, 1].sum()),
        "exact": bool((got == expected).all()),
    }
    print(json.dumps(row))


if __name__ == "__main__":
    main()
