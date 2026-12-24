"""Connect four on 5 columns of 5: the board in two words, a search tree of one game,
and random playouts in the place of a network. The lines run on a core and in Python."""

import komorebi as km

COLUMNS, ROWS, STRIDE = 5, 5, 6  # a column's bits: its rows and an empty one above
CELLS = COLUMNS * ROWS
TOP = 1 << (ROWS - 1)
WORD = 0xFFFFFFFF
NODES = 256  # a tree's most: 1 + COLUMNS a simulation
WIN = 1  # a node's end: the player who moved into it won
DRAW = 2
PLAYOUTS = 4
PLANES = 64  # a network's inputs: a board's bits
CURIOSITY = 1.5
OPENING = 4  # moves drawn at random, so that no two games are the same


def step(random: km.u32) -> km.u32:
    """The next of a sequence of 32-bit words (xorshift)."""
    random ^= random << 13 & WORD
    random ^= random >> 17
    random ^= random << 5 & WORD
    return random


def free(taken: km.u32, column: km.u32) -> km.u32:
    """Whether the column has room."""
    return (taken >> (column * STRIDE) & TOP) == 0


def drop(taken: km.u32, column: km.u32) -> km.u32:
    """The cells taken after a stone falls into the column."""
    return taken | (taken + (1 << (column * STRIDE)))


def four(stones: km.u32) -> km.u32:
    """Whether the stones hold four in a row: up, across or along a diagonal."""
    up = stones & stones >> 1
    across = stones & stones >> STRIDE
    rising = stones & stones >> (STRIDE + 1)
    falling = stones & stones >> (STRIDE - 1)
    found = up & up >> 2 | across & across >> (2 * STRIDE)
    found |= rising & rising >> (2 * STRIDE + 2)
    found |= falling & falling >> (2 * STRIDE - 2)
    return found != 0


def full(taken: km.u32) -> km.u32:
    """Whether no column has room."""
    for column in range(COLUMNS):
        if free(taken, column):
            return 0
    return 1


def playout(mine: km.u32, taken: km.u32, random: km.u32) -> km.fp32:
    """A game played on at random: 1 when the player to move wins, -1 when the other
    does, 0 for a draw."""
    sign = 1.0
    while not full(taken):
        random = step(random)
        column = random % COLUMNS
        while not free(taken, column):
            column = (column + 1) % COLUMNS
        after = drop(taken, column)
        mine |= after ^ taken
        if four(mine):
            return sign
        taken = after
        mine ^= taken  # the other player's stones
        sign = -sign
    return 0.0


def evaluate(board: km.Words[2]) -> km.fp32:
    """The board's worth for the player to move, -1 to 1."""
    total = 0.0
    random = board[0] * 0x9E3779B1 + board[1] * 5 + 1 & WORD | 1
    for _ in range(PLAYOUTS):
        random = step(random)
        total += playout(board[0], board[1], random)
    return total / PLAYOUTS


def planes(board: km.Words[2]) -> km.Floats[PLANES]:
    """A network's view of a board: the player's stones, then the other's."""
    values = km.Floats[PLANES]()
    theirs = board[0] ^ board[1]
    for bit in range(PLANES // 2):
        values[bit] = board[0] >> bit & 1
        values[PLANES // 2 + bit] = theirs >> bit & 1
    return values


class Tree:
    """One game and the search of its next move. A node: its player's stones, the cells
    taken, its first child (0: none yet), how many, its parent, visits, worth, end."""

    mine: km.Words[NODES]
    taken: km.Words[NODES]
    child: km.Words[NODES]
    children: km.Words[NODES]
    parent: km.Words[NODES]
    visits: km.Words[NODES]
    ended: km.Words[NODES]
    worth: km.Floats[NODES]
    used: km.u32
    random: km.u32
    over: km.u32
    winner: km.u32  # 0: a draw; 1: the first player; 2: the second
    moves: km.u32

    def __init__(self, seed: km.u32):
        self.random = seed * 2 + 1
        self.root(0, 0)

    def root(self, mine: km.u32, taken: km.u32):
        """The tree of a position with nothing searched yet."""
        self.used = 0
        self.node(mine, taken, 0, 0)

    def node(self, mine: km.u32, taken: km.u32, parent: km.u32, ended: km.u32):
        at = self.used
        self.mine[at] = mine
        self.taken[at] = taken
        self.child[at] = 0
        self.children[at] = 0
        self.parent[at] = parent
        self.visits[at] = 0
        self.ended[at] = ended
        self.worth[at] = 0.0
        self.used = at + 1

    def grow(self, at: km.u32):
        """The positions one move after `at`."""
        self.child[at] = self.used
        taken = self.taken[at]
        for column in range(COLUMNS):
            if free(taken, column):
                after = drop(taken, column)
                mine = self.mine[at] | after ^ taken
                ended = 0
                if four(mine):
                    ended = WIN
                elif full(after):
                    ended = DRAW
                self.node(mine ^ after, after, at, ended)
        self.children[at] = self.used - self.child[at]

    def best(self, at: km.u32) -> km.u32:
        """The child to look at next: its worth so far, and more for one seen less."""
        root = 1
        while root * root < self.visits[at]:
            root += 1
        first = self.child[at]
        found = first
        most = -1000.0
        for child in range(first, first + self.children[at]):
            seen = self.visits[child]
            score = CURIOSITY * root / (1 + seen)
            if seen != 0:
                score -= self.worth[child] / seen
            if score > most:
                most = score
                found = child
        return found

    def select(self) -> km.u32:
        """A position to evaluate, down the tree by `best`."""
        at = 0
        while self.ended[at] == 0 and self.visits[at] != 0:
            if self.child[at] == 0:
                self.grow(at)
            at = self.best(at)
        return at

    def board(self, at: km.u32) -> km.Words[2]:
        return km.Words[2](self.mine[at], self.taken[at])

    def backup(self, at: km.u32, value: km.fp32):
        """The leaf's worth (of an end: the end's) to it and every node above it."""
        if self.ended[at] == WIN:
            value = -1.0
        elif self.ended[at] == DRAW:
            value = 0.0
        while True:
            self.visits[at] += 1
            self.worth[at] += value
            if at == 0:
                break
            at = self.parent[at]
            value = -value

    def play(self):
        """The move looked at most (one of the first few: any), and the tree of what
        follows it."""
        first = self.child[0]
        found = first
        if self.moves < OPENING:
            self.random = step(self.random)
            found = first + self.random % self.children[0]
        else:
            for child in range(first, first + self.children[0]):
                if self.visits[child] > self.visits[found]:
                    found = child
        self.moves += 1
        if self.ended[found] != 0:
            self.over = 1
            self.winner = (self.moves + 1) % 2 + 1 if self.ended[found] == WIN else 0
        self.root(self.mine[found], self.taken[found])
