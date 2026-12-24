// A whole game with a stand-in for the network, made of the position's bits: the host,
// the RISC-V simulator and a card's core must leave the same record of it.
#pragma once

#include "tree.hpp"

namespace othello {

    constexpr uint32_t kRecordWords = 128;  // plies, simulations, discs, hash, the moves

    // An answer as the network gives it: |value| under 1/4, logits of 1 to 2 or -1 to
    // -2.
    inline void stand_in(const Position& p, uint16_t& value, uint16_t* logits) {
        uint32_t state = (
            p.own.low ^ p.own.high * 3 ^ p.other.low * 5 ^ p.other.high * 7
        );
        state |= 1;
        value = 0x3e00 | (next_random(state) & 0x807f);
        for (uint32_t s = 0; s < kSquares; s += 2) {
            const uint32_t bits = next_random(state);
            logits[s] = 0x3f80 | (bits & 0x807f);
            logits[s + 1] = 0x3f80 | (bits >> 16 & 0x807f);
        }
    }

    inline void play_stand_in(
        Tree& tree, uint32_t seed, uint32_t simulations, uint32_t* record
    ) {
        uint16_t value, logits[kSquares];
        uint32_t plies = 0, answers = 0, hash = 0;
        for (uint32_t i = 0; i < kRecordWords; ++i) {
            record[i] = 0;
        }
        begin(tree, start(), seed | 1, 1);
        while (!over(root(tree))) {
            while (searching(tree, simulations)) {
                if (select(tree)) {
                    stand_in(leaf(tree), value, logits);
                    expand(tree, value, logits);
                    answers++;
                }
            }
            const Node& node = tree.nodes[0];
            for (uint32_t i = 0; i < node.edges; ++i) {
                hash = hash * 31 + tree.edges[node.first_edge + i].sum;
            }
            const uint32_t move = choose(tree, plies < 16);
            record[4 + plies++] = move;
            advance(tree, move);
        }
        record[0] = plies;
        record[1] = answers;
        record[2] = disc_difference(root(tree));
        record[3] = hash;
    }

}  // namespace othello
