"""Playing many games at once with networks that answer in batches, and the three
measures of strength: against a network, against alpha-beta, on solved endgames."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from projects.selfplay.train import native

THREADS = min(24, os.cpu_count())


def answers(evaluators, asked, boards):
    """Each question's value and logits (bfloat16 bits) from the network it names."""
    values = np.zeros(len(asked), np.uint16)
    logits = np.zeros((len(asked), 64), np.uint16)
    for i, evaluate in enumerate(evaluators):
        rows = np.flatnonzero(asked == i)
        if len(rows):
            values[rows], logits[rows] = evaluate(boards[rows])
    return values, logits


def stand_in(positions):
    """search/stand_in.hpp's answers, as an evaluator gives them."""
    a, b, c, d = np.ascontiguousarray(positions, np.uint32).T
    state = a ^ b * np.uint32(3) ^ c * np.uint32(5) ^ d * np.uint32(7) | np.uint32(1)
    drawn = np.empty((len(positions), 33), np.uint32)
    for i in range(33):
        for shift in (13, -17, 5):
            state = state ^ (state << shift if shift > 0 else state >> -shift)
        drawn[:, i] = state
    halves = drawn[:, 1:, None] >> np.array([0, 16], np.uint32) & np.uint32(0x807F)
    values = (0x3E00 | drawn[:, 0] & 0x807F).astype(np.uint16)
    return values, (0x3F80 | halves).astype(np.uint16).reshape(-1, 64)


def play(evaluators, positions, players, simulations, threads=THREADS, **options):
    """Plays games to their ends (native.Games' options) and returns their turns and
    discs. Half the games search while the other half's questions are answered."""
    games = native.Games(positions, players, simulations, **options)
    middle = (games.n + 1) // 2
    halves = []
    for first, end in ((0, middle), (middle, games.n)):
        asked = np.empty(end - first, np.uint8)
        boards = np.zeros((end - first, 4), np.uint32)
        halves.append([first, asked, boards, None])
    with ThreadPoolExecutor(1) as network:
        for half in halves:
            games.run(*half, threads)
        while any((half[1] != native.ENDED).any() for half in halves):
            for half in halves:
                half[3] = network.submit(answers, evaluators, half[1], half[2])
                other = halves[1] if half is halves[0] else halves[0]
                if other[3] is not None:
                    other[3] = other[3].result()
                    games.run(*other, threads)
    return games.take()


def selfplay(evaluate, games, simulations, seed, threads=THREADS, sample_plies=16):
    """THE SELF-PLAY WORKER: `games` games of a network against itself, noise at the
    root, the first plies drawn in proportion to visits. Returns a row a turn: position
    (4 words), visits (64) and result (1, 0, -1 for the player to move)."""
    turns, discs = play(
        [evaluate],
        np.repeat(native.START, games, 0),
        np.zeros((games, 2)),
        simulations,
        threads,
        seed=seed,
        sample_plies=sample_plies,
        noise=True,
    )
    result = np.sign(discs)[turns["game"]] * (1 - 2 * turns["side"].astype(np.int64))
    return turns["position"], turns["visits"], result.astype(np.int8)


def match(evaluators, pairs, games, simulations, threads=THREADS, seed=1, plies=8):
    """For each pair (a, b) of players (native.Games) a's score, 0 to 1, over `games`
    games: two from each opening of `plies` random moves, each player first once."""
    openings = np.repeat(native.random_positions(games // 2, plies, seed), 2, 0)
    order = [side for a, b in pairs for side in [(a, b), (b, a)] * (games // 2)]
    openings = np.tile(openings, (len(pairs), 1))
    _, discs = play(evaluators, openings, order, simulations, threads, seed=seed)
    won = np.sign(discs).reshape(len(pairs), -1, 2) * [1, -1]
    return ((won.mean((1, 2)) + 1) / 2).tolist()


def endgames(evaluate, positions, best, moves, simulations, threads=THREADS):
    """On solved positions: how often the search's move keeps the result of best play,
    where another move does not; how often the network's value has its sign; and how
    often it puts a won position above a lost one (AUC)."""
    players = np.zeros((len(positions), 2))
    turns, _ = play([evaluate], positions, players, simulations, threads, most_plies=1)
    legal = moves != 127
    can_lose = (legal & (np.sign(moves) < np.sign(best)[:, None])).any(1)
    chosen = np.sign(moves[np.arange(len(positions)), turns["move"]]) == np.sign(best)
    value = (evaluate(positions)[0].astype(np.uint32) << 16).view(np.float32)
    decided = best != 0
    above = value[best > 0][:, None] - value[best < 0]
    return {
        "moves": float(chosen[can_lose].mean()),
        "signs": float((np.sign(value) == np.sign(best))[decided].mean()),
        "auc": float((np.sign(above) + 1).mean() / 2),
    }
