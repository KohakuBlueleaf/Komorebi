"""The self-play project on the host: the rules against published counts and a plain
implementation, the search on solved endgames, the network's layout and rounding."""

import numpy as np
import pytest

from projects.selfplay import othello
from projects.selfplay.net import model
from projects.selfplay.reference import plain
from projects.selfplay.train import native, play

# Leaves by depth from the start, a pass a ply: OEIS A124004. Aart Bik's counts ("Perft
# for Reversi", 2009) also hold the games that ended before the depth.
PUBLISHED = [4, 12, 56, 244, 1396, 8200, 55092, 390216, 3005288, 24571056]
BIK_10 = 24571284


def board_set(halves):
    return [s for s in range(64) if int(halves[s // 32]) >> (s % 32) & 1]


def flat(positions):
    """A network that knows nothing."""
    n = len(positions)
    return np.zeros(n, np.uint16), np.zeros((n, 64), np.uint16)


def test_perft_is_the_published_one():
    counts = [native.perft(native.START[0], d) for d in range(1, 11)]
    assert [leaves for leaves, _ in counts] == PUBLISHED
    assert sum(counts[9]) == BIK_10


def test_random_games_as_the_plain_rules_play_them():
    rng = np.random.default_rng(3)
    passes = 0
    for _ in range(12):
        position, ended = native.START[0], False
        while not ended:
            board = plain.squares(position)
            moves = plain.legal_moves(board)
            assert board_set(native.legal_moves(position[None])[0]) == moves
            move = int(rng.choice(moves)) if moves else 64
            position = native.play(position, move)
            after = plain.play(board, move) if moves else -board
            assert (plain.squares(position) == after).all()
            passes += not moves
            ended = not moves and not plain.legal_moves(after)
    assert passes > 12  # each game's end is one: some passes came before it


def test_symmetries_are_the_boards_eight_and_keep_the_rules():
    position = native.random_positions(1, 20, 5)[0]
    seen = set()
    for which in range(8):
        turned = [native.symmetry(half, which) for half in position.reshape(2, 2)]
        seen.add(np.concatenate(turned).tobytes())
        square = np.array(plain.squares(np.concatenate(turned))).reshape(8, 8)
        same = np.array(plain.squares(position)).reshape(8, 8)
        same = same[:, ::-1] if which & 1 else same
        same = same[::-1] if which & 2 else same
        assert (square == (same.T if which & 4 else same)).all()
        moves = native.symmetry(native.legal_moves(position[None])[0], which)
        assert (native.legal_moves(np.stack([np.concatenate(turned)])) == moves).all()
    assert len(seen) == 8


def plain_result(board):
    """The sign of best play's result, by the plain rules and no pruning."""
    moves = plain.legal_moves(board)
    if moves:
        return max(-plain_result(plain.play(board, m)) for m in moves)
    return -plain_result(-board) if plain.legal_moves(-board) else np.sign(board.sum())


def test_solver_is_minimax():
    for position in native.random_positions(6, 56, 2):
        best, moves = native.solve(position[None])
        board = plain.squares(position)
        assert np.sign(best[0]) == plain_result(board)
        for move in plain.legal_moves(board):
            assert np.sign(moves[0, move]) == -plain_result(plain.play(board, move))


@pytest.mark.parametrize("empties, simulations", [(5, 2000), (7, 20000)])
def test_search_finds_the_best_result_of_solved_endgames(empties, simulations):
    positions = native.random_positions(40, 60 - empties, empties)
    best, moves = native.solve(positions)
    for position, value, row in zip(positions, best, moves):
        move, _ = native.uniform_search(position, simulations)
        assert np.sign(row[move]) == np.sign(value)


def test_games_end_with_the_discs_their_moves_give():
    turns, discs = play.play(
        [flat],
        np.repeat(native.START, 6, 0),
        np.array([[0, 0]] * 4 + [[0, -1], [-1, 0]]),
        24,
        noise=True,
        sample_plies=60,
    )
    for game in range(6):
        rows = np.flatnonzero(turns["game"] == game)
        position, side = native.START[0], 0
        for at in rows:
            assert (turns["position"][at] == position).all()
            assert turns["side"][at] == side
            if game < 4:  # the root's own visit is no edge's
                assert turns["visits"][at].sum() == 23
            position, side = native.play(position, turns["move"][at]), 1 - side
            if not native.legal_moves(position[None]).any():
                position, side = native.play(position, 64), 1 - side
        assert not native.legal_moves(position[None]).any()
        assert discs[game] == plain.squares(position).sum() * (1 - 2 * side)


def test_the_emulation_reads_the_weights_from_their_tiles():
    rng = np.random.default_rng(0)
    widths = [model.INPUTS, 64, 96, model.OUTPUTS]
    layers = [
        (rng.integers(-1, 2, (a, b)) / 64, rng.integers(-8, 9, b) / 64)
        for a, b in zip(widths, widths[1:])
    ]
    positions = native.random_positions(32, 20, 1)
    value, logits = model.forward(positions, layers)
    products, tiles = model.cost(widths[1:3])
    assert products == 4 * 2 + 2 * 3 + 3 * 3
    for dtype in model.TILE_BYTES:
        held = model.weight_tiles(layers, dtype)
        assert held.shape == (tiles, 32, 32)
        got_value, got_logits = model.emulate(positions, held, widths[1:3], "HiFi4")
        assert np.abs(got_logits - logits).max() <= 2**-7 * np.abs(logits).max()
        assert np.abs(got_value - value).max() <= 2**-6


def test_rounding_to_the_cards_formats():
    x = np.array([1 + 2**-8, 1 + 3 * 2**-8, -0.3, 0, 1e-3], np.float32)
    assert model.to_bfloat16(x)[:2].tolist() == [1, 1 + 2**-6]
    assert model.cut(x, 7)[:2].tolist() == [1, 1]
    assert model.bits(np.float32([1, -2])).tolist() == [0x3F80, 0xC000]
    row = np.float32([1.0, 1 / 64, 1 / 128, 0] + [0.5] * 12)
    assert model.to_bfp8_b(row)[:4].tolist() == [1, 1 / 64, 0, 0]


def test_the_thread_program_plays_the_hosts_games():
    wanted = othello.expected(2, 16)
    with np.errstate(over="ignore"):  # words wrap at 2^32
        assert [othello.played(np.uint32(g), 16) for g in range(2)] == wanted.tolist()
