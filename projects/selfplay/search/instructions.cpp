// The game of stand_in.hpp for rv32.cpp, what it executes counted by part. No C
// library.
#include "stand_in.hpp"

using namespace othello;

extern "C" {

void* memcpy(void* to, const void* from, unsigned n) {  // of whole words
    for (unsigned i = 0; i < n / 4; ++i) {
        static_cast<volatile uint32_t*>(to)[i] = static_cast<const uint32_t*>(from)[i];
    }
    return to;
}

void* memset(void* to, int value, unsigned n) {
    for (unsigned i = 0; i < n; ++i) {
        static_cast<volatile char*>(to)[i] = value;
    }
    return to;
}
}

namespace {

    Tree& tree = *reinterpret_cast<Tree*>(1 << 20);  // rv32.cpp's L1

    enum Counter { kInstructions, kL1Loads, kL1Stores, kDivisions, kCounters };

    int call(int what, int a, const void* b, int c) {
        register int a0 asm("a0") = a;
        register const void* a1 asm("a1") = b;
        register int a2 asm("a2") = c;
        register int a7 asm("a7") = what;
        asm volatile("ecall" : "+r"(a0) : "r"(a1), "r"(a2), "r"(a7) : "memory");
        return a0;
    }

    void print(const char* name, uint32_t value) {
        char line[64];
        int n = 0;
        while (*name) {
            line[n++] = *name++;
        }
        line[n++] = ' ';
        for (uint32_t unit = 1000000000; unit != 0; unit /= 10) {
            line[n++] = '0' + value / unit % 10;
        }
        line[n++] = '\n';
        call(64, 1, line, n);
    }

    struct Part {
        const char* name;
        uint32_t sums[kCounters], before[kCounters];

        void enter() {
            for (int i = 0; i < kCounters; ++i) {
                before[i] = call(1000 + i, 0, nullptr, 0);
            }
        }

        void leave() {
            for (int i = 0; i < kCounters; ++i) {
                sums[i] += call(1000 + i, 0, nullptr, 0) - before[i];
            }
        }
    };

    void play_counted() {
        uint32_t record[kRecordWords];
        play_stand_in(tree, 1, SIMULATIONS, record);
        for (uint32_t i = 0; i < 4; ++i) {
            print("record", record[i]);
        }
        Part selects = {"select", {}, {}}, expands = {"expand", {}, {}};
        Part moves = {"one_legal_moves", {}, {}}, turns = {"advance", {}, {}};
        uint32_t simulations = 0, answers = 0, depth = 0, edges = 0, plies = 0;
        uint32_t most_nodes = 0, most_edges = 0;
        uint16_t value, logits[kSquares];
        begin(tree, start(), 1, 1);
        while (!over(root(tree))) {
            while (searching(tree, SIMULATIONS)) {
                selects.enter();
                const bool asks = select(tree);
                selects.leave();
                simulations++;
                if (asks) {
                    for (uint32_t n = tree.leaf; n != 0; n = tree.nodes[n].parent) {
                        depth++;
                    }
                    edges += count(tree.leaf_moves);
                    moves.enter();
                    const Board found = legal_moves(leaf(tree));
                    asm volatile("" : : "r"(found.low), "r"(found.high));
                    moves.leave();
                    stand_in(leaf(tree), value, logits);
                    expands.enter();
                    expand(tree, value, logits);
                    expands.leave();
                    answers++;
                }
            }
            most_nodes = tree.node_count > most_nodes ? tree.node_count : most_nodes;
            most_edges = tree.edge_count > most_edges ? tree.edge_count : most_edges;
            const uint32_t move = choose(tree, plies++ < 16);
            turns.enter();
            advance(tree, move);
            turns.leave();
        }
        print("plies", plies);
        print("simulations", simulations);
        print("answers", answers);
        print("depth_sum", depth);
        print("edges_sum", edges);
        print("most_nodes", most_nodes);
        print("most_edges", most_edges);
        const Part* parts[] = {&selects, &expands, &moves, &turns};
        for (const Part* part : parts) {
            for (uint32_t sum : part->sums) {
                print(part->name, sum);
            }
        }
    }

}  // namespace

extern "C" __attribute__((section(".first"))) void _start() {
    play_counted();
    call(93, 0, nullptr, 0);
}
