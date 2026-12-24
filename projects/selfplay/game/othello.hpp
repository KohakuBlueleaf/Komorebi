// Othello on 8 x 8: a board is two 32-bit halves, so the card's 32-bit CPUs do no
// 64-bit shift. Square s is bit s: row s / 8 (row 0 first), column s % 8.
#pragma once

#include <stdint.h>

namespace othello {

    constexpr uint32_t kSquares = 64;
    constexpr uint32_t kPass = 64;           // the move of a player with no legal move
    constexpr uint32_t kInner = 0x7e7e7e7e;  // columns 1 to 6 of four rows

    struct Board {
        uint32_t low, high;  // rows 0 to 3, rows 4 to 7
    };

    // The player to move owns `own`.
    struct Position {
        Board own, other;
    };

    inline Board operator&(Board a, Board b) {
        return {a.low & b.low, a.high & b.high};
    }

    inline Board operator|(Board a, Board b) {
        return {a.low | b.low, a.high | b.high};
    }

    inline Board operator^(Board a, Board b) {
        return {a.low ^ b.low, a.high ^ b.high};
    }

    inline Board operator~(Board a) {
        return {~a.low, ~a.high};
    }

    inline bool any(Board a) {
        return (a.low | a.high) != 0;
    }

    inline uint32_t count(uint32_t bits) {
        bits -= bits >> 1 & 0x55555555;
        bits = (bits & 0x33333333) + (bits >> 2 & 0x33333333);
        return ((bits + (bits >> 4)) & 0x0f0f0f0f) * 0x01010101 >> 24;
    }

    inline uint32_t count(Board a) {
        return count(a.low) + count(a.high);
    }

    inline Board square_bit(uint32_t square) {
        const uint32_t bit = 1u << (square & 31);
        return square < 32 ? Board{bit, 0} : Board{0, bit};
    }

    // The first square of a board that is not empty; `a` loses it.
    inline uint32_t take_square(Board& a) {
        if (a.low != 0) {
            const uint32_t square = __builtin_ctz(a.low);
            a.low &= a.low - 1;
            return square;
        }
        const uint32_t square = __builtin_ctz(a.high);
        a.high &= a.high - 1;
        return square + 32;
    }

    // Every square moved by Step squares. Along a row (1, 2) nothing crosses the
    // halves: `through` in flood() holds no edge column there.
    template <int Step>
    inline Board shift(Board a) {
        if constexpr (Step == 1 || Step == 2) {
            return {a.low << Step, a.high << Step};
        } else if constexpr (Step == -1 || Step == -2) {
            return {a.low >> -Step, a.high >> -Step};
        } else if constexpr (Step > 0) {
            return {a.low << Step, a.high << Step | a.low >> (32 - Step)};
        } else {
            return {a.low >> -Step | a.high << (32 + Step), a.high >> -Step};
        }
    }

    // The run of `through` that starts next to each square of `from`, in one direction:
    // six squares at most, taken 1, 2, 4, 6 at a time.
    template <int Step>
    inline Board flood(Board from, Board through) {
        Board run = through & shift<Step>(from);
        if (!any(run)) {
            return run;
        }
        run = run | (through & shift<Step>(run));
        const Board pairs = through & shift<Step>(through);
        run = run | (pairs & shift<2 * Step>(run));
        return run | (pairs & shift<2 * Step>(run));
    }

    // f.line<step>(through) for the eight directions; a run never crosses the sides.
    template <class F>
    inline void directions(Board other, F f) {
        const Board inner = {other.low & kInner, other.high & kInner};
        f.template line<1>(inner);
        f.template line<-1>(inner);
        f.template line<7>(inner);
        f.template line<-7>(inner);
        f.template line<8>(other);
        f.template line<-8>(other);
        f.template line<9>(inner);
        f.template line<-9>(inner);
    }

    struct FindMoves {
        Board own;
        Board& ends;

        template <int Step>
        void line(Board through) {
            ends = ends | shift<Step>(flood<Step>(own, through));
        }
    };

    struct FindFlips {
        Board move, own;
        Board& flips;

        template <int Step>
        void line(Board through) {
            const Board run = flood<Step>(move, through);
            if (any(shift<Step>(run) & own)) {
                flips = flips | run;
            }
        }
    };

    inline Board legal_moves(const Position& p) {
        Board ends = {0, 0};
        directions(p.other, FindMoves{p.own, ends});
        return ends & ~(p.own | p.other);
    }

    inline Position pass(const Position& p) {
        return {p.other, p.own};
    }

    // The position after a legal move (a square or kPass), the other player to move.
    inline Position play(const Position& p, uint32_t move) {
        if (move == kPass) {
            return pass(p);
        }
        const Board placed = square_bit(move);
        Board flips = {0, 0};
        directions(p.other, FindFlips{placed, p.own, flips});
        return {p.other ^ flips, p.own | placed | flips};
    }

    inline bool must_pass(const Position& p) {
        return !any(legal_moves(p)) && any(legal_moves(pass(p)));
    }

    inline bool over(const Position& p) {
        return !any(legal_moves(p)) && !any(legal_moves(pass(p)));
    }

    // Discs of the player to move less the other's.
    inline int32_t disc_difference(const Position& p) {
        return (
            static_cast<int32_t>(count(p.own)) - static_cast<int32_t>(count(p.other))
        );
    }

    inline Position start() {
        return {{0x10000000, 0x00000008}, {0x08000000, 0x00000010}};
    }

    // ---- the eight symmetries: bit 0 mirrors the columns, 1 the rows, 2 transposes
    // ----

    inline uint32_t mirror_columns(uint32_t a) {
        a = (a >> 1 & 0x55555555) | (a & 0x55555555) << 1;
        a = (a >> 2 & 0x33333333) | (a & 0x33333333) << 2;
        return (a >> 4 & 0x0f0f0f0f) | (a & 0x0f0f0f0f) << 4;
    }

    // Transposes the two 4 x 4 corners of a half on themselves and the halves of its
    // rows.
    inline uint32_t transpose_corners(uint32_t a) {
        uint32_t t = (a ^ a >> 7) & 0x00aa00aa;
        a ^= t ^ t << 7;
        t = (a ^ a >> 14) & 0x0000cccc;
        return a ^ t ^ t << 14;
    }

    inline Board transpose(Board a) {
        const uint32_t low = transpose_corners(a.low);
        const uint32_t high = transpose_corners(a.high);
        return {
            (low & 0x0f0f0f0f) | (high & 0x0f0f0f0f) << 4,
            (high & 0xf0f0f0f0) | (low & 0xf0f0f0f0) >> 4
        };
    }

    inline Board symmetry(Board a, uint32_t which) {
        if (which & 1) {
            a = {mirror_columns(a.low), mirror_columns(a.high)};
        }
        if (which & 2) {
            a = {__builtin_bswap32(a.high), __builtin_bswap32(a.low)};
        }
        return which & 4 ? transpose(a) : a;
    }

}  // namespace othello
