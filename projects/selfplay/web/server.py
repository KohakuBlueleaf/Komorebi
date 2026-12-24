"""A page to play Othello against the card: every core searches the position, and the
page shows what each found. python projects/selfplay/web/server.py NETWORK.npz"""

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

from projects.selfplay import othello  # noqa: E402
from projects.selfplay.net import model  # noqa: E402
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


class Card:
    """Every searching core's trees, by othello.py's `think`; one session, kept open."""

    name = "the card"

    def __init__(self, session, network):
        self.grid = session.grid
        self.program = othello.make(session, network)
        self.searching, self.trees = self.program.searching, self.program.trees

    def think(self, position, simulations, seed):
        same = np.repeat(position[None], self.trees, 0)
        event, found = othello.think(self.program, same, simulations, seed)
        moves, visits, seen, outlook = found.T
        core = np.arange(self.trees) % self.searching
        votes = np.zeros((self.searching, 64), np.int64)
        np.add.at(votes, (core, moves), visits)
        done = np.bincount(core, seen).astype(int)
        cores = [{"busy": float(busy)} for busy in self.program.busy]
        for each, move, simulated in zip(cores, votes.argmax(1), done, strict=False):
            each |= {"move": int(move), "simulations": int(simulated)}
        return {
            "visits": self.program.votes.read(),
            "value": (outlook - 2 * ONE).mean() / ONE,
            "cores": cores,
            "together": float(self.program.batch),
            "seconds": event.microseconds / 1e6,
        }


class Host:
    """The same trees by the C++ search on this machine's cores."""

    name, grid, trees = "this computer", None, 64

    def __init__(self, network):
        self.evaluate = model.evaluator(model.load(network))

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
        return {
            "visits": turns["visits"].sum(0, np.int64),
            "value": turns["value"].mean() / ONE,
            "cores": [],
            "seconds": time.perf_counter() - began,
        }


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
                state |= {"engine": engine.name, "trees": engine.trees}
                state["grid"] = engine.grid
        except (KeyError, TypeError, ValueError) as error:
            self.answer(400, "text/plain", str(error).encode())
            return
        self.answer(200, "application/json", json.dumps(state).encode())

    def thought(self, position, state, asked):
        simulations = int(asked["simulations"])
        if state["over"] or not 2 <= simulations <= MOST_SIMULATIONS:
            raise ValueError(f"2 to {MOST_SIMULATIONS} simulations, of a game not over")
        seed = 1 + 2 * self.engine.trees * len(asked["moves"])
        found = self.engine.think(position, simulations, seed)
        visits = [int(n) for n in found["visits"]]
        return found | {
            "move": int(np.argmax(visits)),
            "visits": visits,
            "value": float(found["value"]),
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
    parser.add_argument("network", help="a network of train/run.py --size large")
    parser.add_argument("--host", default="127.0.0.1", help="the address it listens on")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host-only", action="store_true", help="play without a card")
    args = parser.parse_args()
    if args.host_only:
        Page.engine, session = Host(args.network), contextlib.nullcontext()
    else:
        session = km.Session()
    with session:
        if not args.host_only:
            Page.engine = Card(session, args.network)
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
