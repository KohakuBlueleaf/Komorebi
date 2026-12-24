"""Othello by self-play as threads: a game keeps its search tree (search/tree.hpp's) and
asks the cores that hold the network what a position is worth. Whole games of self-play:
python projects/selfplay/othello.py NETWORK.npz"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

import komorebi as km

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from projects.selfplay.net import model

WORD = 0xFFFFFFFF
HIGH = 0xFFFF0000  # a word's upper half
LOW = 0xFFFF
INNER = 0x7E7E7E7E  # columns 1 to 6 of four rows
PASS = 64  # the move of a player with none
NODES = 160  # a tree's most: 128 visits a root need no more
EDGES = 1760
ROOM = 34  # edges one simulation may add
NONE = 0xFFFF  # no child yet
KEPT = 0x8000  # in Tree.edges while a subtree moves
ONE = 1 << 14  # a value of 1
ZERO = 1 << 15  # a signed number x is kept as ZERO + x, a word
UNVISITED = ONE // 5
EXPLORE = 589824  # (1.5 * 2^9)^2: PUCT's constant is 1.5
MOST_EXPLORED = 7281  # visits whose product with it is a word
PAGES = 16  # of 64 bytes, a game's record at most
SAMPLED = 16  # plies drawn in proportion to visits


# the board: rows 0 to 3 in one word, 4 to 7 in another; a position is the player to
# move's two, then the other's


def run_up(
    low: km.u32, high: km.u32, in_low: km.u32, in_high: km.u32, step: km.u32
) -> km.Words[2]:
    """The runs of `in` that start next to a square, `step` squares on each time."""
    a = low << step & in_low
    b = (high << step | low >> 32 - step) & in_high
    if a | b == 0:
        return km.Words[2](0, 0)
    a, b = a | a << step & in_low, b | (b << step | a >> 32 - step) & in_high
    pair_low = in_low << step & in_low
    pair_high = (in_high << step | in_low >> 32 - step) & in_high
    two = 2 * step
    for _ in range(2):
        a, b = a | a << two & pair_low, b | (b << two | a >> 32 - two) & pair_high
    return km.Words[2](a, b)


def run_down(
    low: km.u32, high: km.u32, in_low: km.u32, in_high: km.u32, step: km.u32
) -> km.Words[2]:
    """The same, `step` squares back each time."""
    a = (low >> step | high << 32 - step) & in_low
    b = high >> step & in_high
    if a | b == 0:
        return km.Words[2](0, 0)
    a, b = a | (a >> step | b << 32 - step) & in_low, b | b >> step & in_high
    pair_low = (in_low >> step | in_high << 32 - step) & in_low
    pair_high = in_high >> step & in_high
    two = 2 * step
    for _ in range(2):
        a, b = a | (a >> two | b << 32 - two) & pair_low, b | b >> two & pair_high
    return km.Words[2](a, b)


def ends(
    low: km.u32, high: km.u32, in_low: km.u32, in_high: km.u32, step: km.u32
) -> km.Words[2]:
    """The squares behind the runs, both ways."""
    up = run_up(low, high, in_low, in_high, step)
    down = run_down(low, high, in_low, in_high, step)
    return km.Words[2](
        up[0] << step & WORD | down[0] >> step | down[1] << 32 - step & WORD,
        up[1] << step & WORD | up[0] >> 32 - step | down[1] >> step,
    )


def legal_moves(at: km.Words[4]) -> km.Words[2]:
    low = at[2] & INNER
    high = at[3] & INNER
    row = ends(at[0], at[1], low, high, 1)
    rising = ends(at[0], at[1], low, high, 7)
    column = ends(at[0], at[1], at[2], at[3], 8)
    falling = ends(at[0], at[1], low, high, 9)
    return km.Words[2](
        (row[0] | rising[0] | column[0] | falling[0]) & ~(at[0] | at[2]),
        (row[1] | rising[1] | column[1] | falling[1]) & ~(at[1] | at[3]),
    )


def turned(
    at: km.Words[4], low: km.u32, high: km.u32, in_low: km.u32, in_high: km.u32,
    step: km.u32,
) -> km.Words[2]:  # fmt: skip
    """The other player's discs that a disc on (low, high) turns, both ways."""
    found_low = 0
    found_high = 0
    up = run_up(low, high, in_low, in_high, step)
    if up[0] << step & at[0] | (up[1] << step | up[0] >> 32 - step) & at[1]:
        found_low = up[0]
        found_high = up[1]
    down = run_down(low, high, in_low, in_high, step)
    if (down[0] >> step | down[1] << 32 - step) & at[0] | down[1] >> step & at[1]:
        found_low |= down[0]
        found_high |= down[1]
    return km.Words[2](found_low, found_high)


def play(at: km.Words[4], move: km.u32) -> km.Words[4]:
    """The position after a legal move, the other player to move."""
    if move == PASS:
        return km.Words[4](at[2], at[3], at[0], at[1])
    low = 1 << move if move < 32 else 0
    high = 0 if move < 32 else 1 << move - 32
    in_low = at[2] & INNER
    in_high = at[3] & INNER
    row = turned(at, low, high, in_low, in_high, 1)
    rising = turned(at, low, high, in_low, in_high, 7)
    column = turned(at, low, high, at[2], at[3], 8)
    falling = turned(at, low, high, in_low, in_high, 9)
    flips_low = row[0] | rising[0] | column[0] | falling[0]
    flips_high = row[1] | rising[1] | column[1] | falling[1]
    return km.Words[4](
        at[2] ^ flips_low, at[3] ^ flips_high,
        at[0] | low | flips_low, at[1] | high | flips_high,
    )  # fmt: skip


def count(bits: km.u32) -> km.u32:
    """The bits set in a word."""
    bits -= bits >> 1 & 0x55555555
    bits = (bits & 0x33333333) + (bits >> 2 & 0x33333333)
    return ((bits + (bits >> 4) & 0x0F0F0F0F) * 0x01010101 & WORD) >> 24


def first_bit(bits: km.u32) -> km.u32:
    """The place of the lowest bit set; 32 when there is none."""
    return count((bits & 0 - bits) - 1 & WORD)


# fixed point, as search/tree.hpp


def step(random: km.u32) -> km.u32:
    """The next of a sequence of 32-bit words (xorshift)."""
    random ^= random << 13 & WORD
    random ^= random >> 17
    random ^= random << 5 & WORD
    return random


def exponential(x: km.u32) -> km.u32:
    """2^15 e^(-x / 256)."""
    halvings = x * 1477 >> 10
    f = halvings & 0xFF
    return 32768 - f * 86 + (f * f * 11 >> 7) >> min(halvings >> 8, 16)


def negative_log2(bits: km.u32) -> km.u32:
    """-log2 of a uniform number in (0, 1], 10 bits after the point."""
    bits |= 1
    zeros = 0
    while bits >> 31 == 0:
        bits = bits << 1 & WORD
        zeros += 1
    f = (bits << 1 & WORD) >> 22
    return (zeros + 1) * 1024 - f - (f * (1024 - f) * 11 >> 15)


def square_root(x: km.u32) -> km.u32:
    root = 0
    bit = 1 << 30
    for _ in range(16):
        if x >= root + bit:
            x -= root + bit
            root = (root >> 1) + bit
        else:
            root >>= 1
        bit >>= 2
    return root


class Tree:
    """One game and the search of its next move, search/tree.hpp's in words. Node 0 is
    the root; a node's edges are neighbours, a child's index above its parent's."""

    own_low: km.Words[NODES]
    own_high: km.Words[NODES]
    other_low: km.Words[NODES]
    other_high: km.Words[NODES]
    seen: km.Words[NODES]  # parent, visits: 16 bits each
    edges: km.Words[NODES]  # first edge 16, edges 8, which edge of its parent 8
    sums: km.Words[EDGES]  # of the values its visits brought, wrapped below 0
    tried: km.Words[EDGES]  # child, visits
    chance: km.Words[EDGES]  # prior, prior / (1 + visits)
    worth: km.Words[EDGES]  # move, ZERO + mean value
    nodes: km.u32
    used: km.u32  # edges
    leaf: km.u32  # the node that waits for its worth, and its legal moves
    leaf_low: km.u32
    leaf_high: km.u32
    random: km.u32
    over: km.u32
    plies: km.u32
    answers: km.u32
    noise: km.u32  # whether the root's priors get some
    page: km.Words[16]  # the record's last 64 bytes
    noted: km.u32  # its bytes so far
    cut: km.u32  # moves whose search stopped for want of room
    chosen: km.u32  # the root's edge to play

    def __init__(self, game: km.u32):
        self.random = 2 * game + 1
        self.begin(km.Words[4](0x10000000, 0x00000008, 0x08000000, 0x00000010))

    def begin(self, position: km.Words[4]):
        self.nodes = 0
        self.used = 0
        self.add_node(position, 0, 0)

    def position(self, at: km.u32) -> km.Words[4]:
        return km.Words[4](
            self.own_low[at], self.own_high[at],
            self.other_low[at], self.other_high[at],
        )  # fmt: skip

    def add_node(self, position: km.Words[4], parent: km.u32, slot: km.u32):
        at = self.nodes
        self.own_low[at] = position[0]
        self.own_high[at] = position[1]
        self.other_low[at] = position[2]
        self.other_high[at] = position[3]
        self.seen[at] = parent << 16
        self.edges[at] = slot
        self.nodes = at + 1

    def add_edge(self, at: km.u32, move: km.u32, prior: km.u32, mean: km.u32):
        edge = self.used
        if self.edges[at] >> 8 == 0:
            self.edges[at] |= edge << 16
        self.edges[at] += 1 << 8
        self.sums[edge] = 0
        self.tried[edge] = NONE << 16
        self.chance[edge] = prior << 16 | prior
        self.worth[edge] = move << 16 | mean
        self.used = edge + 1

    def searching(self, simulations: km.u32) -> km.u32:
        """Whether the root lacks visits, and there is room for one more leaf."""
        return (
            self.seen[0] & LOW < simulations
            and self.nodes + 2 <= NODES
            and self.used + ROOM <= EDGES
        )

    def backup(self, at: km.u32, value: km.u32):
        """The value (wrapped below 0) of `at`'s player to move, to every edge above."""
        self.seen[at] += 1
        while at != 0:
            slot = self.edges[at] & 0xFF
            at = self.seen[at] >> 16
            self.seen[at] += 1
            value = 0 - value & WORD
            edge = (self.edges[at] >> 16) + slot
            total = self.sums[edge] + value & WORD
            self.sums[edge] = total
            self.tried[edge] += 1
            visits = self.tried[edge] & LOW
            if total >> 31:
                mean = ZERO - (0 - total & WORD) // visits
            else:
                mean = ZERO + total // visits
            self.worth[edge] = self.worth[edge] & HIGH | mean
            chance = self.chance[edge]
            self.chance[edge] = chance & HIGH | (chance >> 16) // (visits + 1)

    def best(self, at: km.u32) -> km.u32:
        """The edge with the most mean + 1.5 prior sqrt(visits) / (1 + its visits)."""
        scale = square_root(min(self.seen[at] & LOW, MOST_EXPLORED) * EXPLORE)
        first = self.edges[at] >> 16
        found = first
        most = 0
        for edge in range(first, first + (self.edges[at] >> 8 & 0xFF)):
            score = self.worth[edge] & LOW
            score += (self.chance[edge] & LOW) * scale >> 11
            if score > most:
                most = score
                found = edge
        return found

    def select(self) -> km.u32:
        """Down to a new leaf: 1 when it waits for its worth, 0 when the game ended
        there and its result is in the tree."""
        at = 0
        while True:
            position = self.position(at)
            if self.edges[at] >> 8 == 0:
                moves = legal_moves(position)
                if moves[0] | moves[1]:
                    self.leaf = at
                    self.leaf_low = moves[0]
                    self.leaf_high = moves[1]
                    return 1
                moves = legal_moves(play(position, PASS))
                if moves[0] | moves[1] == 0:
                    self.backup(at, result(position))
                    return 0
                self.add_edge(at, PASS, LOW, ZERO)
            edge = self.best(at)
            child = self.tried[edge] >> 16
            if child == NONE:
                child = self.nodes
                self.tried[edge] = child << 16 | self.tried[edge] & LOW
                after = play(position, self.worth[edge] >> 16)
                self.add_node(after, at, edge - (self.edges[at] >> 16))
            at = child

    def expand(self, answer: km.Floats[61]):
        """The leaf's worth, as the network gives it."""
        value = tanh(answer[60])
        most = 0
        for half in range(2):
            moves = self.leaf_high if half else self.leaf_low
            while moves != 0:
                square = 32 * half + first_bit(moves)
                moves &= moves - 1
                most = max(most, logit(answer, square))
        total = 0
        first = self.used
        for half in range(2):
            moves = self.leaf_high if half else self.leaf_low
            while moves != 0:
                square = 32 * half + first_bit(moves)
                moves &= moves - 1
                weight = exponential(most - logit(answer, square))
                self.add_edge(self.leaf, square, weight, value - UNVISITED)
                total += weight
        scale = 0x7FFFFFFF // total
        for edge in range(first, self.used):
            prior = (self.chance[edge] >> 16) * scale >> 15
            self.chance[edge] = prior << 16 | prior
        if self.leaf == 0 and self.noise:
            self.add_noise()
        self.answers += 1
        self.backup(self.leaf, value - ZERO & WORD)

    def add_noise(self):
        """A quarter of the root's priors becomes exponential draws over their sum."""
        first = self.edges[0] >> 16
        last = first + (self.edges[0] >> 8 & 0xFF)
        random = self.random
        total = 1
        for _ in range(first, last):
            random = step(random)
            total += negative_log2(random)
        for edge in range(first, last):
            self.random = step(self.random)
            draw = negative_log2(self.random) * LOW // total
            prior = (self.chance[edge] >> 16) * 3 + draw >> 2
            visits = self.tried[edge] & LOW
            self.chance[edge] = prior << 16 | prior // (visits + 1)

    def choose(self) -> km.u32:
        """The root's edge with the most visits; early on one drawn by its visits."""
        first = self.edges[0] >> 16
        found = first
        total = 0
        for edge in range(first, first + (self.edges[0] >> 8 & 0xFF)):
            visits = self.tried[edge] & LOW
            total += visits
            if visits > self.tried[found] & LOW:
                found = edge
        if self.plies < SAMPLED and total != 0:
            self.random = step(self.random)
            left = self.random % total
            found = first
            while left >= self.tried[found] & LOW:
                left -= self.tried[found] & LOW
                found += 1
        return found

    def keep(self, top: km.u32):
        """Moves node `top`'s subtree to the front, in place."""
        last = self.nodes
        self.edges[top] |= KEPT
        self.nodes = 0
        self.used = 0
        for at in range(top, last):
            links = self.edges[at]
            if links & KEPT:
                to = self.nodes
                parent = self.seen[at] >> 16 if to else 0
                slot = links & 0xFF if to else 0
                self.add_node(self.position(at), parent, slot)
                self.seen[to] |= self.seen[at] & LOW if to != at else 0
                if to:
                    edge = (self.edges[parent] >> 16) + slot
                    self.tried[edge] = to << 16 | self.tried[edge] & LOW
                self.keep_edges(to, links >> 16, links >> 8 & 0x7F)

    def keep_edges(self, to: km.u32, first: km.u32, edges: km.u32):
        """A kept node's edges to the front, and its children marked as kept."""
        if edges:
            self.edges[to] |= self.used << 16 | edges << 8
        for edge in range(first, first + edges):
            child = self.tried[edge] >> 16
            if child != NONE:
                self.edges[child] |= KEPT
                self.seen[child] = to << 16 | self.seen[child] & LOW
            self.sums[self.used] = self.sums[edge]
            self.tried[self.used] = self.tried[edge]
            self.chance[self.used] = self.chance[edge]
            self.worth[self.used] = self.worth[edge]
            self.used += 1

    def go_on(self, edge: km.u32, move: km.u32):
        """The root becomes the position after `move`, the one of `edge` if it has
        one, with what the tree knows of it."""
        child = NONE
        if self.edges[0] >> 8:
            child = self.tried[edge] >> 16
        if child != NONE:
            self.keep(child)
        else:
            self.begin(play(self.position(0), move))

    def decide(self, simulations: km.u32) -> km.u32:
        """Chooses the root's edge to play; returns the bytes of the turn's record."""
        self.cut += self.seen[0] & LOW < simulations
        self.chosen = self.choose()
        return 1 + (self.edges[0] >> 8 & 0xFF)

    def note(self, at: km.u32) -> km.u32:
        """Adds the turn's byte `at` to the record; returns the page this fills, or
        PAGES."""
        first = self.edges[0] >> 16
        byte = self.tried[first + at - 1] & LOW if at else self.chosen - first
        word = self.noted // 4 % 16
        shift = self.noted % 4 * 8
        self.page[word] = byte << shift | (self.page[word] if shift else 0)
        self.noted += 1
        return PAGES if self.noted % 64 else min(self.noted // 64 - 1, PAGES)

    def play(self):
        """Plays the chosen edge's move, and the other player's pass when it must."""
        edge = self.chosen
        move = self.worth[edge] >> 16
        self.plies += 1
        self.go_on(edge, move)
        moves = legal_moves(self.position(0))
        if moves[0] | moves[1] == 0:
            moves = legal_moves(play(self.position(0), PASS))
            if moves[0] | moves[1]:
                self.go_on(self.edges[0] >> 16, PASS)
            else:
                self.over = 1
        if self.noise and self.edges[0] >> 8 & 0xFF:
            self.add_noise()

    def outlook(self) -> km.u32:
        """ZERO + the mean value of the root's simulations for its player to move."""
        first = self.edges[0] >> 16
        total = 0
        for edge in range(first, first + (self.edges[0] >> 8 & 0xFF)):
            total = total + self.sums[edge] & WORD
        visits = max(1, (self.seen[0] & LOW) - 1)
        if total >> 31:
            return ZERO - (0 - total & WORD) // visits
        return ZERO + total // visits

    def discs(self) -> km.u32:
        """The discs of the player to move less the other's, wrapped below 0."""
        own = count(self.own_low[0]) + count(self.own_high[0])
        return own - count(self.other_low[0]) - count(self.other_high[0]) & WORD


def result(at: km.Words[4]) -> km.u32:
    """An ended game's value for the player to move, wrapped below 0."""
    own = count(at[0]) + count(at[1])
    other = count(at[2]) + count(at[3])
    if own == other:
        return 0
    return ONE if own > other else 0 - ONE & WORD


def logit(answer: km.Floats[61], square: km.u32) -> km.u32:
    """ZERO + a square's logit, 8 bits after the point. The centre has none."""
    x = answer[square - (2 if square > 28 else 0) - (2 if square > 36 else 0)]
    size = min(int(abs(x)), 32767)
    return ZERO - size if x < 0.0 else ZERO + size


def tanh(x: km.fp32) -> km.u32:
    """ZERO + tanh(x / 512), 14 bits after the point."""
    small = exponential(min(int(abs(x)), 2600))
    size = ONE * (32768 - small) // (32768 + small)
    return ZERO - size if x < 0.0 else ZERO + size


def planes(position: km.Words[4]) -> km.Floats[128]:
    """The network's inputs: a 1 a disc, the player to move's, then the other's."""
    x = km.Floats[128]()
    for word in range(4):
        bits = position[word]
        for bit in range(32):
            if bits >> bit & 1:
                x[32 * word + bit] = 1.0
    return x


@km.tile_function(fidelity="HiFi2")
def layer(x, weights, biases):
    return x @ weights + biases


@km.tile_function
def relu(x):
    return km.relu(x)


class Othello(km.Program):
    SIMULATIONS = km.constant(128)  # visits a root gets before its move
    TREES = km.constant(64)  # threads of a run at most
    RECORDS = km.constant(1024)  # PAGES of each
    # a game's plies, questions, discs, bytes of its record, searches cut short
    results: km.Home[km.Words[5], TREES]
    # a turn's bytes: which legal move was played, then the visits of each
    record: km.Home[km.Words[16], RECORDS]

    positions: km.Home[km.Words[4], TREES]  # what each tree of `think` searches
    votes: km.Home[km.u32, 64] = km.home(merge=km.add)  # a move's visits, every tree's
    thoughts: km.Home[km.Words[4], TREES]  # a tree's move, its visits, all, outlook

    # the network, model.for_card()'s
    w1: km.Copies[km.bfp8_b, 128, 512]
    b1: km.Copies[km.bf16, 512]
    w2: km.Copies[km.bfp8_b, 512, 512]
    b2: km.Copies[km.bf16, 512]
    w3: km.Copies[km.bfp8_b, 512, 512]
    b3: km.Copies[km.bf16, 512]
    w4: km.Copies[km.bfp8_b, 512, 61]
    b4: km.Copies[km.bf16, 61]

    @km.batch(32)
    def evaluate(self, asked: km.Words[4]) -> km.Floats[61]:
        """A position's 60 logits, a square but the centre's each, times 256, and its
        value before tanh times 512."""
        x = km.rows(planes(position) for position in asked)
        first = relu(layer(x, self.w1, self.b1))
        second = relu(layer(first, self.w2, self.b2))
        third = relu(layer(second, self.w3, self.b3))
        return layer(third, self.w4, self.b4)

    @km.thread
    def game(self, number: km.u32, seed: km.u32):
        """A whole game against itself, and its record."""
        tree: km.Held[Tree] = Tree(number)
        tree.noise = 1
        tree.random = step((seed + 2 * number) * 2654435769 & WORD | 1)
        while not tree.over:
            while tree.searching(self.SIMULATIONS):
                if tree.select():
                    position = tree.position(tree.leaf)
                    where = number + tree.answers
                    answer: km.Floats[61] = km.ask(self.evaluate[where], position)
                    tree.expand(answer)
            for at in range(tree.decide(self.SIMULATIONS)):
                page = tree.note(at)
                if page < PAGES:
                    km.emit(self.record[PAGES * number + page], tree.page)
            tree.play()
        if tree.noted < 64 * PAGES:
            km.emit(self.record[PAGES * number + tree.noted // 64], tree.page)
        km.emit(
            self.results[number],
            km.Words[5](tree.plies, tree.answers, tree.discs(), tree.noted, tree.cut),
        )

    @km.thread
    def think(self, number: km.u32, simulations: km.u32, seed: km.u32):
        """The search of one position; seed 0: without noise. Its visits go to the
        votes, which are of use when every tree has the same position."""
        km.go(self.positions[number])
        start: km.Words[4] = self.positions[number]
        tree: km.Held[Tree] = Tree(number)
        tree.noise = seed != 0
        tree.random = step((seed + 2 * number) * 2654435769 & WORD | 1)
        tree.begin(start)
        while tree.searching(simulations):
            if tree.select():
                position = tree.position(tree.leaf)
                where = number + tree.answers
                answer: km.Floats[61] = km.ask(self.evaluate[where], position)
                tree.expand(answer)
        first = tree.edges[0] >> 16
        found = first
        for edge in range(first, first + (tree.edges[0] >> 8 & 0xFF)):
            visits = tree.tried[edge] & LOW
            if visits > tree.tried[found] & LOW:
                found = edge
            km.emit(self.votes[tree.worth[edge] >> 16], visits)
        km.emit(
            self.thoughts[number],
            km.Words[4](
                tree.worth[found] >> 16, tree.tried[found] & LOW,
                tree.seen[0] & LOW, tree.outlook(),
            ),
        )  # fmt: skip


def weights(network):
    """A saved network as the class's states."""
    layers = model.for_card(model.load(network))
    return {
        f"{kind}{i}": a for i, at in enumerate(layers, 1) for kind, a in zip("wb", at)
    }


def make(session, network, servers=40, frames=8, **constants):
    """The program with a saved network on `servers` cores; every other one but the two
    that count messages keeps `frames` trees. Its `searching` is how many
    those are, its `trees` how many they keep."""
    ranks = session.ranks - 2
    searching = ranks - servers
    trees = searching * frames
    program = Othello(
        session,
        ranks=ranks,
        frames=frames,
        place={
            "evaluate": range(searching, ranks),
            "positions": [number % searching for number in range(trees)],
        },
        TREES=trees,
        RECORDS=PAGES * trees,
        **weights(network),
        **constants,
    )
    program.searching, program.trees = searching, trees
    return program


def put(program, network):
    """Gives a made program other weights."""
    for name, values in weights(network).items():
        getattr(program, name).write(values)


def play_games(program, games, seed):
    """Whole games of self-play, a run for every `program.trees`: the runs' events, each
    game's results and record (Othello.results, .record), and the seconds of reading."""
    events, results, records, reading = [], [], [], 0
    for first in range(0, games, program.trees):
        event = program.run(Othello.game, program.trees, 1 + seed + 2 * first)
        events.append(event)
        began = time.perf_counter()
        results.append(program.results.read())
        records.append(program.record.read().reshape(program.trees, -1))
        reading += time.perf_counter() - began
    results, records = np.concatenate(results), np.concatenate(records)
    return events, results[:games], records[:games], reading


def think(program, positions, simulations, seed=0):
    """Searches each position by a tree of its own: the run's event, and what each tree
    found, (n, 4) as Othello.thoughts has it."""
    program.votes.write(np.zeros(64, np.uint32))
    padded = np.zeros((program.trees, 4), np.uint32)
    padded[: len(positions)] = positions
    program.positions.write(padded)
    event = program.run(Othello.think, len(positions), simulations, seed)
    return event, program.thoughts.read()[: len(positions)].astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("network", help="a network of train/run.py --size large")
    parser.add_argument("--servers", type=int, default=40, help="cores with a network")
    parser.add_argument("--games", type=int, help="in all (default: one run of them)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="a file for the games, as train/loop.py reads it")
    args = parser.parse_args()
    started, began = time.time(), time.perf_counter()
    with km.Session() as session:
        program = make(session, args.network, args.servers)
        made = time.perf_counter()
        games = args.games or program.trees
        events, results, records, reading = play_games(program, games, args.seed)
        ended = time.perf_counter()
        busy, together = program.busy, program.batch
    seconds = {
        "open": made - began,
        "play": sum(event.microseconds for event in events) / 1e6,
        "read": reading,
    }
    seconds["runs"] = ended - made - seconds["play"] - reading
    if args.out:
        np.savez(args.out, results=results, records=records, started=started, **seconds)
    plies, answers, _, noted, cut = results.astype(np.int64).T
    searching = program.searching
    print(
        f"{games:,} games of {plies.mean():.1f} moves in {len(events)} runs by "
        f"{searching} cores and {args.servers} with the network: "
        f"{answers.sum() / seconds['play'] / 1e6:.2f} M questions a second, "
        f"{together:.1f} of 32 together; busy {100 * busy[:searching].mean():.0f} % "
        f"and {100 * busy[searching:].mean():.0f} %; {cut.sum()} searches cut short; "
        f"records of {noted.mean():.0f} bytes, {noted.max()} at most; seconds: "
        + ", ".join(f"{name} {spent:.2f}" for name, spent in seconds.items())
    )


if __name__ == "__main__":
    main()
