"""A page to play Othello against the card: every core searches the position, and the
page shows what each found. python projects/selfplay/web/server.py [--host-only]"""

import argparse
import contextlib
import json
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

import komorebi as km

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from projects.selfplay.net import model  # noqa: E402
from projects.selfplay.othello import Othello  # noqa: E402
from projects.selfplay.train import native, play  # noqa: E402

ONE = 1 << 14  # a value of 1 in the search's fixed point
PASS = 64
MOST_SIMULATIONS = 128  # what a tree of othello.py has room for


def squares(halves):
    """The squares of a board's two halves."""
    return [s for s in range(64) if int(halves[s // 32]) >> (s % 32) & 1]


def replay(moves):
    """The game after `moves`: its position, and what the page draws of it."""
    position, turn, passed = native.START[0], 0, False
    for move in moves:
        if move not in squares(native.legal_moves(position[None])[0]):
            raise ValueError(f"move {move!r} is not legal after {len(moves)} moves")
        position, turn, passed = native.play(position, move), 1 - turn, False
        if not native.legal_moves(position[None]).any():
            position, turn, passed = native.play(position, PASS), 1 - turn, True
    legal = squares(native.legal_moves(position[None])[0])
    sides = [squares(position[:2]), squares(position[2:])]
    black, white = sides if turn == 0 else sides[::-1]
    return position, {
        "black": black,
        "white": white,
        "turn": ("black", "white")[turn],
        "legal": legal,
        "passed": passed and bool(legal),
        "over": not legal,
    }


def summed(moves, visits, cores):
    """What each of `cores` cores prefers: tree i is core i % cores's, and has `visits`
    of its move."""
    votes = np.zeros((cores, 64), np.int64)
    np.add.at(votes, (np.arange(len(moves)) % cores, moves), visits)
    return votes.argmax(1)


class Card:
    """Every core's trees, by othello.py's thread `think`; one session, kept open."""

    def __init__(self, session, each):
        self.name = "the card"
        self.note = "Its cores answer with a stand-in, not a trained network."
        self.thread, self.grid = Othello.think, session.grid
        ranks = session.ranks - 2
        self.trees = ranks * each
        self.program = Othello(session, ranks=ranks, frames=each, GAMES=self.trees)

    def think(self, position, simulations, seed):
        program, ranks = self.program, self.program.ranks
        program.votes.write(np.zeros(64, np.uint32))
        words = [int(word) for word in position]
        event = program.run(self.thread, self.trees, *words, simulations, seed)
        moves, visits, seen, outlook = program.thoughts.read().astype(np.int64).T
        prefer = summed(moves, visits, ranks)
        done = np.bincount(np.arange(self.trees) % ranks, seen).astype(int)
        cores = [
            {"move": int(m), "simulations": int(n), "busy": float(b)}
            for m, n, b in zip(prefer, done, program.busy, strict=True)
        ]
        value = (outlook - 2 * ONE).mean() / ONE
        return program.votes.read(), value, cores, event.microseconds / 1e6


class Host:
    """The same trees by the C++ search on this machine's cores."""

    def __init__(self, network, trees):
        self.name, self.grid, self.trees = "this computer", None, trees
        self.note = "Its search uses a stand-in, not a trained network."
        self.evaluate = play.stand_in
        if network:
            self.evaluate = model.evaluator(model.load(network))
            self.note = f"Its search uses the network {Path(network).name}."

    def think(self, position, simulations, seed):
        began = time.perf_counter()
        turns, _ = play.play(
            [self.evaluate],
            np.repeat(position[None], self.trees, 0),
            np.zeros((self.trees, 2)),
            simulations,
            seed=seed,
            noise=True,
            most_plies=1,
        )
        spent = time.perf_counter() - began
        value = turns["value"].mean() / ONE
        return turns["visits"].sum(0, np.int64), value, [], spent


class Page(BaseHTTPRequestHandler):
    """GET /: the page. POST /state, /think: {"moves": [...]}, and "simulations"."""

    engine = None

    def do_GET(self):
        if self.path != "/":
            self.answer(404, "text/plain", b"not here")
            return
        self.answer(200, "text/html; charset=utf-8", (HERE / "page.html").read_bytes())

    def do_POST(self):
        try:
            asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            position, state = replay(asked["moves"])
            if self.path == "/think":
                state = self.thought(position, state, asked)
            else:
                engine = self.engine
                state |= {"engine": engine.name, "note": engine.note}
                state |= {"trees": engine.trees, "grid": engine.grid}
        except (KeyError, TypeError, ValueError) as error:
            self.answer(400, "text/plain", str(error).encode())
            return
        self.answer(200, "application/json", json.dumps(state).encode())

    def thought(self, position, state, asked):
        simulations = int(asked["simulations"])
        if state["over"] or not 2 <= simulations <= MOST_SIMULATIONS:
            raise ValueError(f"2 to {MOST_SIMULATIONS} simulations, of a game not over")
        seed = 1 + 2 * self.engine.trees * len(asked["moves"])
        visits, value, cores, spent = self.engine.think(position, simulations, seed)
        return {
            "move": int(np.argmax(visits)),
            "visits": [int(n) for n in visits],
            "value": float(value),
            "cores": cores,
            "seconds": spent,
            "position": state,
        }

    def answer(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="the address it listens on")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host-only", action="store_true", help="play without a card")
    parser.add_argument("--network", help="--host-only: a saved network (.npz)")
    parser.add_argument("--each", type=int, default=8, help="trees a core")
    args = parser.parse_args()
    if args.host_only:
        Page.engine, session = Host(args.network, 64), contextlib.nullcontext()
    else:
        session = km.Session()
    with session:
        if not args.host_only:
            Page.engine = Card(session, args.each)
        Page.engine.think(native.START[0], 2, 1)  # loaded before the first visitor
        server = HTTPServer((args.host, args.port), Page)
        print(
            f"http://{args.host}:{args.port}/ plays by {Page.engine.name}", flush=True
        )
        for each in (signal.SIGINT, signal.SIGTERM):  # either ends it, the card closed
            signal.signal(each, signal.default_int_handler)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__ == "__main__":
    main()
