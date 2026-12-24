"""games.cpp for Python: built by the host's C++ compiler on its first use, called with
ctypes. A position is four uint32: the player to move's two halves, the other's two."""

import ctypes
import functools
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ENDED = 255
START = np.array([[0x10000000, 0x00000008, 0x08000000, 0x00000010]], np.uint32)
FLAGS = ["-std=c++17", "-O3", "-fopenmp", "-shared", "-fPIC"]


@functools.cache
def library():
    """The shared library, compiled again when a source is newer than it."""
    out = PROJECT / "build" / "games.so"
    sources = [HERE / "games.cpp", *PROJECT.glob("*/*.hpp")]
    if not out.exists() or out.stat().st_mtime < max(
        s.stat().st_mtime for s in sources
    ):
        compiler = os.environ.get("CXX") or shutil.which("g++")
        if compiler is None:
            raise RuntimeError("no C++ compiler: put g++ on PATH or name one in CXX")
        out.parent.mkdir(exist_ok=True)
        part = out.with_suffix(f".{os.getpid()}")
        subprocess.run([compiler, *FLAGS, "-o", part, sources[0]], check=True)
        part.rename(out)
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")  # a shared host: no spinning
    lib = ctypes.CDLL(str(out))
    lib.games_make.restype = ctypes.c_void_p
    lib.perft.restype = ctypes.c_uint64
    return lib


def _at(array):
    return None if array is None else array.ctypes.data_as(ctypes.c_void_p)


class Games:
    """Games from `positions` (n, 4); players (n, 2): the first and the second to move,
    each a network's number (0, 1) or -d, alpha-beta of depth d."""

    def __init__(
        self,
        positions,
        players,
        simulations,
        seed=1,
        sample_plies=0,
        most_plies=64,
        noise=False,
    ):
        self.n = len(positions)
        positions = np.ascontiguousarray(positions, np.uint32)
        players = np.ascontiguousarray(players, np.int32)
        self.handle = ctypes.c_void_p(
            library().games_make(
                self.n,
                _at(positions),
                _at(players),
                simulations,
                sample_plies,
                most_plies,
                int(noise),
                seed,
            )
        )

    def run(self, first, asked, boards, answers, threads):
        """Games first, first + 1, ... take `answers` (values, logits as bfloat16 bits;
        None: the first call) and play on; `asked` and `boards` get their questions."""
        values, logits = answers or (None, None)
        library().games_run(
            self.handle,
            first,
            len(asked),
            threads,
            _at(asked),
            _at(boards),
            _at(values),
            _at(logits),
        )

    def take(self):
        """The played games: {turn arrays and `game`, each turn's game}, and each game's
        discs, the first player's less the second's. The games are freed."""
        n = library().games_turns(self.handle)
        turns = {
            "game": np.empty(n, np.int32),
            "position": np.empty((n, 4), np.uint32),
            "visits": np.empty((n, 64), np.uint16),
            "value": np.empty(n, np.int16),
            "move": np.empty(n, np.uint8),
            "side": np.empty(n, np.uint8),
        }
        discs = np.empty(self.n, np.int32)
        library().games_take(self.handle, *map(_at, turns.values()), _at(discs))
        library().games_free(self.handle)
        self.handle = None
        return turns, discs


def read_games(records, lengths, discs, turns):
    """othello.py's records (n, words) of whole games with `turns` turns in all, as
    learn.py takes them: positions, visits, results. Refuses one that is no game."""
    records = np.ascontiguousarray(records, np.uint32)
    positions = np.empty((turns, 4), np.uint32)
    visits = np.empty((turns, 64), np.uint16)
    results = np.empty(turns, np.int8)
    found = library().games_read(
        len(records),
        4 * records.shape[1],
        _at(records),
        _at(np.ascontiguousarray(lengths, np.int32)),
        _at(np.ascontiguousarray(discs, np.int32)),
        _at(positions),
        _at(visits),
        _at(results),
    )
    if found != turns:
        raise ValueError(f"game {-1 - found}'s record is not a whole game")
    return positions, visits, results


def random_positions(n, plies, seed):
    """n positions `plies` random moves after the start, each with a legal move."""
    out = np.empty((n, 4), np.uint32)
    library().random_positions(n, plies, seed, _at(out))
    return out


def perft(position, depth):
    """Leaves at `depth` (a pass is a ply), and games that ended before it."""
    ended = ctypes.c_uint64(0)
    position = np.ascontiguousarray(position, np.uint32)
    return library().perft(_at(position), depth, ctypes.byref(ended)), ended.value


def legal_moves(positions):
    """The legal moves' two halves of each position, (n, 2)."""
    positions = np.ascontiguousarray(positions, np.uint32)
    out = np.empty((len(positions), 2), np.uint32)
    library().board_moves(len(positions), _at(positions), _at(out))
    return out


def play(position, move):
    """The position after `move` (64: a pass)."""
    out = np.empty(4, np.uint32)
    position = np.ascontiguousarray(position, np.uint32)
    library().board_play(_at(position), int(move), _at(out))
    return out


def symmetry(board, which):
    """One board (two halves) under symmetry `which` of 8."""
    out = np.empty(2, np.uint32)
    library().board_symmetry(
        _at(np.ascontiguousarray(board, np.uint32)), which, _at(out)
    )
    return out


def solve(positions, exact=True, threads=8):
    """Each position's discs with best play, and each move's (n, 64; 127: not legal);
    exact=False: their signs alone, much faster."""
    positions = np.ascontiguousarray(positions, np.uint32)
    best = np.empty(len(positions), np.int8)
    moves = np.empty((len(positions), 64), np.int8)
    library().solve_all(
        len(positions), threads, int(exact), _at(positions), _at(best), _at(moves)
    )
    return best, moves


def uniform_search(position, simulations):
    """The move the search takes with a network that knows nothing, and its visits."""
    visits = ctypes.c_int32(0)
    position = np.ascontiguousarray(position, np.uint32)
    move = library().uniform_search(_at(position), simulations, ctypes.byref(visits))
    return move, visits.value


def stand_in_games(games, simulations, threads=16):
    """The records of search/stand_in.hpp's games from seeds 1, 3, ..., (games, 128)."""
    out = np.empty((games, 128), np.uint32)
    library().stand_in_games(games, threads, simulations, _at(out))
    return out
