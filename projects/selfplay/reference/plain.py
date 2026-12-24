"""Othello as its rules read, on a list of 64 squares: slow, and independent of
game/othello.hpp, which the tests compare with it."""

import numpy as np

WAYS = [(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if (r, c) != (0, 0)]


def squares(position):
    """A position's four words as 64 values: 1 the player to move's, -1 the other's."""
    bits = np.unpackbits(np.asarray(position, "<u4").view(np.uint8), bitorder="little")
    return bits[:64].astype(int) - bits[64:].astype(int)


def flips(board, square):
    """The discs that a disc of player 1 on `square` turns."""
    turned = []
    for down, right in WAYS:
        row, column, line = square // 8 + down, square % 8 + right, []
        while 0 <= row < 8 and 0 <= column < 8 and board[8 * row + column] == -1:
            line.append(8 * row + column)
            row, column = row + down, column + right
        if line and 0 <= row < 8 and 0 <= column < 8 and board[8 * row + column] == 1:
            turned += line
    return turned


def legal_moves(board):
    return [s for s in range(64) if board[s] == 0 and flips(board, s)]


def play(board, square):
    """The board after player 1's move, seen by the other player."""
    after = np.array(board)
    after[[square, *flips(board, square)]] = 1
    return -after
