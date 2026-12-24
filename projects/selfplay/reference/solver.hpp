// Alpha-beta on the host: the exact end of a game, and an opponent of a stated depth.
// Scores are discs of the player to move less the other's.
#pragma once

#include <algorithm>

#include "../game/othello.hpp"

namespace othello {

    struct Child {
        Position position;
        uint32_t move, replies;
    };

    // The positions after each legal move, those that leave the fewest replies first.
    inline uint32_t children(const Position& p, Child* out, bool order) {
        uint32_t n = 0;
        for (Board moves = legal_moves(p); any(moves);) {
            Child& child = out[n++];
            child.move = take_square(moves);
            child.position = play(p, child.move);
            child.replies = order ? count(legal_moves(child.position)) : 0;
        }
        if (order) {
            std::stable_sort(out, out + n, [](const Child& a, const Child& b) {
                return a.replies < b.replies;
            });
        }
        return n;
    }

    // The result with best play, exact inside (alpha, beta), a bound outside it.
    inline int solve(const Position& p, int alpha, int beta) {
        Child next[kSquares];
        const uint32_t empties = kSquares - count(p.own | p.other);
        const uint32_t n = children(p, next, empties > 5);
        if (n == 0) {
            return (
                any(legal_moves(pass(p)))
                    ? -solve(pass(p), -beta, -alpha)
                    : disc_difference(p)
            );
        }
        int best = -65;
        for (uint32_t i = 0; i < n && best < beta; ++i) {
            const int score = -solve(next[i].position, -beta, -std::max(alpha, best));
            best = std::max(best, score);
        }
        return best;
    }

    // ---- the opponent
    // -----------------------------------------------------------------

    // A plain evaluation: the usual worth of the squares, and 10 a legal move.
    inline int evaluate(const Position& p) {
        static const int8_t kWorth[4][4] = {
            {120, -20, 20, 5},
            {-20, -40, -5, -5},
            {20, -5, 15, 3},
            {5, -5, 3, 3},
        };
        const auto worth = [](Board discs) {
            int sum = 0;
            while (any(discs)) {
                const uint32_t s = take_square(discs);
                const uint32_t row = s / 8, column = s % 8;
                sum += kWorth[std::min(row, 7 - row)][std::min(column, 7 - column)];
            }
            return sum;
        };
        const int moves = (
            static_cast<int>(count(legal_moves(p))) -
            static_cast<int>(count(legal_moves(pass(p))))
        );
        return worth(p.own) - worth(p.other) + 10 * moves;
    }

    inline int alpha_beta(const Position& p, int depth, int alpha, int beta) {
        Child next[kSquares];
        const uint32_t n = children(p, next, depth > 1);
        if (n == 0) {
            return (
                any(legal_moves(pass(p)))
                    ? -alpha_beta(pass(p), depth, -beta, -alpha)
                    : 10000 * disc_difference(p)
            );
        }
        if (depth == 0) {
            return evaluate(p);
        }
        for (uint32_t i = 0; i < n && alpha < beta; ++i) {
            alpha = (
                std::max(alpha, -alpha_beta(next[i].position, depth - 1, -beta, -alpha))
            );
        }
        return alpha;
    }

    // The opponent's move: `depth` plies searched, the first of the best ones.
    inline uint32_t alpha_beta_move(const Position& p, int depth) {
        Child next[kSquares];
        const uint32_t n = children(p, next, true);
        int most = -1000000;
        uint32_t best = kPass;
        for (uint32_t i = 0; i < n; ++i) {
            const int score = -alpha_beta(next[i].position, depth - 1, -1000000, -most);
            if (score > most) {
                most = score;
                best = next[i].move;
            }
        }
        return best;
    }

}  // namespace othello
