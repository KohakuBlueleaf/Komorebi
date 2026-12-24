// The search tree of one game in a fixed block: PUCT over the network's priors, in
// integers only, so the card's CPUs and the host take the same decisions.
#pragma once

#include "../game/othello.hpp"

namespace othello {

    constexpr int32_t kOne = 1 << 14;         // a value of 1: the player to move wins
    constexpr int32_t kUnvisited = kOne / 5;  // a move not tried yet: the node's value
                                              // less this
    constexpr uint32_t kExplore = 589824;     // (1.5 x 2^9)^2: PUCT's constant is 1.5
    constexpr uint32_t kMostExplored = 7281;  // visits x kExplore stays under 2^32
    constexpr uint32_t kMostMoves = 34;       // edges one simulation may add
    constexpr uint16_t kNone = 0xffff;

    struct Edge {
        int32_t sum;  // of the values its visits brought, for the player who moves
        uint16_t visits, child;
        uint16_t prior;    // of 65536
        uint16_t explore;  // prior / (1 + visits)
        int16_t mean;      // sum / visits
        uint8_t move, unused;
    };

    // A node's edges are neighbours; children have larger indices than their parent.
    struct Node {
        Position position;
        uint16_t visits, parent, first_edge;
        uint8_t edges;  // 0: not expanded, or the game is over
        uint8_t slot;   // which of the parent's edges leads here
    };

    static_assert(sizeof(Edge) == 16 && sizeof(Node) == 24);

    template <uint32_t Nodes, uint32_t Edges>
    struct TreeOf {
        static constexpr uint32_t kNodes = Nodes, kEdges = Edges;
        static_assert(Nodes < kNone && Edges < kNone);
        uint32_t node_count, edge_count;
        uint32_t leaf;  // the node that waits for the network's answer
        Board leaf_moves;
        uint32_t random;  // the state of the game's own generator, never 0
        uint32_t noise;   // 1: random priors are mixed in at the root (self-play)
        uint32_t unused;
        Node nodes[Nodes];  // node 0 is the root
        Edge edges[Edges];
    };

    // One game's tree on a core: 64 KiB.
    using Tree = TreeOf<416, 3470>;
    static_assert(sizeof(Tree) <= 65536);

    inline uint32_t next_random(uint32_t& state) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    // ---- fixed point
    // ------------------------------------------------------------------

    // A bfloat16 as a fixed-point number of `fraction` bits, cut towards 0; |x| < 2^15.
    inline int32_t fixed_point(uint16_t bits, int32_t fraction) {
        const int32_t up = static_cast<int32_t>(bits >> 7 & 0xff) - 134 + fraction;
        const uint32_t digits = 0x80 | (bits & 0x7f);
        const uint32_t size = (
            up >= 0 ? (up > 7 ? 32767 : digits << up) : (up < -8 ? 0 : digits >> -up)
        );
        return bits & 0x8000 ? -static_cast<int32_t>(size) : static_cast<int32_t>(size);
    }

    // 2^15 x e^(-x / 256), x >= 0, within 0.4 % (a parabola for 2^-f).
    inline uint32_t exponential(uint32_t x) {
        const uint32_t halvings = x * 1477 >> 10;  // x / ln 2, still 8 fraction bits
        const uint32_t f = halvings & 0xff, whole = halvings >> 8;
        return whole > 15 ? 0 : (32768 - f * 86 + (f * f * 11 >> 7)) >> whole;
    }

    // tanh(x / 512), 14 fraction bits.
    inline int32_t tanh_of(int32_t x) {
        const uint32_t size = x < 0 ? -x : x;
        const uint32_t small = exponential(size < 2600 ? size : 2600);
        const int32_t value = (32768 - small) * 16384 / (32768 + small);
        return x < 0 ? -value : value;
    }

    // -log2 of a uniform number in (0, 1], 10 fraction bits, within 0.01.
    inline uint32_t negative_log2(uint32_t bits) {
        const uint32_t zeros = __builtin_clz(bits | 1);
        const uint32_t f = (bits | 1) << zeros << 1 >> 22;
        return (zeros + 1) * 1024 - f - (f * (1024 - f) * 11 >> 15);
    }

    inline uint32_t square_root(uint32_t x) {
        uint32_t root = 0;
        for (uint32_t bit = 1u << 30; bit != 0; bit >>= 2) {
            if (x >= root + bit) {
                x -= root + bit;
                root = (root >> 1) + bit;
            } else {
                root >>= 1;
            }
        }
        return root;
    }

    // ---- the tree
    // ---------------------------------------------------------------------

    template <class T>
    inline uint32_t add_node(
        T& tree, const Position& p, uint32_t parent, uint32_t slot
    ) {
        Node& node = tree.nodes[tree.node_count];
        node.position = p;
        node.visits = 0;
        node.parent = parent;
        node.edges = 0;
        node.slot = slot;
        return tree.node_count++;
    }

    template <class T>
    inline void add_edge(
        T& tree, Node& node, uint32_t move, uint32_t prior, int32_t mean
    ) {
        if (node.edges == 0) {
            node.first_edge = tree.edge_count;
        }
        Edge& edge = tree.edges[tree.edge_count++];
        edge.sum = 0;
        edge.visits = 0;
        edge.child = kNone;
        edge.prior = edge.explore = prior;
        edge.mean = mean;
        edge.move = move;
        node.edges++;
    }

    // A tree of one node. `seed` is not 0.
    template <class T>
    inline void begin(T& tree, const Position& p, uint32_t seed, uint32_t noise) {
        tree.node_count = tree.edge_count = 0;
        tree.random = seed;
        tree.noise = noise;
        add_node(tree, p, 0, 0);
    }

    template <class T>
    inline const Position& root(const T& tree) {
        return tree.nodes[0].position;
    }

    template <class T>
    inline const Position& leaf(const T& tree) {
        return tree.nodes[tree.leaf].position;
    }

    // False when the root has its visits, or the block has no room for one more leaf.
    template <class T>
    inline bool searching(const T& tree, uint32_t simulations) {
        return (
            tree.nodes[0].visits < simulations && tree.node_count + 2 <= T::kNodes &&
            tree.edge_count + kMostMoves <= T::kEdges
        );
    }

    // Adds `value`, of `node`'s player to move, to every edge from the root to it.
    template <class T>
    inline void backup(T& tree, uint32_t node, int32_t value) {
        tree.nodes[node].visits++;
        while (node != 0) {
            const uint32_t slot = tree.nodes[node].slot;
            node = tree.nodes[node].parent;
            tree.nodes[node].visits++;
            value = -value;
            Edge& edge = tree.edges[tree.nodes[node].first_edge + slot];
            edge.sum += value;
            edge.visits++;
            edge.mean = edge.sum / static_cast<int32_t>(edge.visits);
            edge.explore = edge.prior / (edge.visits + 1u);
        }
    }

    // The slot of the edge with the largest mean + 1.5 prior sqrt(visits) / (1 + n).
    template <class T>
    inline uint32_t best_slot(const T& tree, const Node& node) {
        const uint32_t visits = (
            node.visits < kMostExplored ? node.visits : kMostExplored
        );
        const uint32_t scale = square_root(visits * kExplore);  // 9 fraction bits
        const Edge* edges = tree.edges + node.first_edge;
        uint32_t best = 0;
        int32_t most = INT32_MIN;
        for (uint32_t i = 0; i < node.edges; ++i) {
            const int32_t score = edges[i].mean + (edges[i].explore * scale >> 11);
            if (score > most) {
                most = score;
                best = i;
            }
        }
        return best;
    }

    // One simulation down to a new leaf. True: leaf(tree) waits for expand(). False:
    // the game ended there, and its result is already in the tree.
    template <class T>
    inline bool select(T& tree) {
        uint32_t at = 0;
        while (true) {
            Node& node = tree.nodes[at];
            if (node.edges == 0) {
                const Board moves = legal_moves(node.position);
                if (any(moves)) {
                    tree.leaf = at;
                    tree.leaf_moves = moves;
                    return true;
                }
                if (!any(legal_moves(pass(node.position)))) {
                    const int32_t discs = disc_difference(node.position);
                    backup(tree, at, discs > 0 ? kOne : discs < 0 ? -kOne : 0);
                    return false;
                }
                add_edge(tree, node, kPass, 65535, 0);
            }
            const uint32_t slot = best_slot(tree, node);
            Edge& edge = tree.edges[node.first_edge + slot];
            if (edge.child == kNone) {
                edge.child = add_node(tree, play(node.position, edge.move), at, slot);
            }
            at = edge.child;
        }
    }

    // A quarter of the root's priors becomes a Dirichlet(1) sample: exponential
    // variables over their sum.
    template <class T>
    inline void add_noise(T& tree) {
        Node& node = tree.nodes[0];
        Edge* edges = tree.edges + node.first_edge;
        uint32_t draws = tree.random, total = 1;
        for (uint32_t i = 0; i < node.edges; ++i) {
            total += negative_log2(next_random(draws));
        }
        for (uint32_t i = 0; i < node.edges; ++i) {
            const uint32_t draw = negative_log2(next_random(tree.random));
            edges[i].prior = (edges[i].prior * 3u + draw * 65535u / total) >> 2;
            edges[i].explore = edges[i].prior / (edges[i].visits + 1u);
        }
    }

    // The network's answer for leaf(tree), in bfloat16: the value of its player to move
    // before tanh, and a logit a square, of which the legal ones are taken.
    template <class T>
    inline void expand(T& tree, uint16_t value, const uint16_t* logits) {
        Node& node = tree.nodes[tree.leaf];
        const int32_t mean = tanh_of(fixed_point(value, 9));
        int32_t most = INT32_MIN;
        for (Board moves = tree.leaf_moves; any(moves);) {
            const int32_t logit = fixed_point(logits[take_square(moves)], 8);
            most = logit > most ? logit : most;
        }
        uint32_t total = 0;
        for (Board moves = tree.leaf_moves; any(moves);) {
            const uint32_t square = take_square(moves);
            const uint32_t weight = exponential(most - fixed_point(logits[square], 8));
            add_edge(tree, node, square, weight, mean - kUnvisited);
            total += weight;
        }
        const uint32_t scale = 0x7fffffff / total;
        Edge* edges = tree.edges + node.first_edge;
        for (uint32_t i = 0; i < node.edges; ++i) {
            edges[i].prior = edges[i].explore = edges[i].prior * scale >> 15;
        }
        if (tree.leaf == 0 && tree.noise) {
            add_noise(tree);
        }
        backup(tree, tree.leaf, mean);
    }

    // The root's most visited move, or with `sample` one drawn in proportion to visits.
    template <class T>
    inline uint32_t choose(T& tree, bool sample) {
        const Node& node = tree.nodes[0];
        const Edge* edges = tree.edges + node.first_edge;
        uint32_t best = 0, total = 0;
        for (uint32_t i = 0; i < node.edges; ++i) {
            total += edges[i].visits;
            best = edges[i].visits > edges[best].visits ? i : best;
        }
        if (sample && total != 0) {
            uint32_t left = next_random(tree.random) % total;
            for (best = 0; left >= edges[best].visits; ++best) {
                left -= edges[best].visits;
            }
        }
        return edges[best].move;
    }

    // Moves the subtree of node `top` to the front of the block, in place: indices only
    // fall, and a parent is moved before its children.
    template <class T>
    inline void keep_subtree(T& tree, uint32_t top) {
        constexpr uint8_t kKept = 0x80;  // set in Node::edges
        const uint32_t nodes = tree.node_count;
        tree.nodes[top].edges |= kKept;
        tree.node_count = tree.edge_count = 0;
        for (uint32_t i = top; i < nodes; ++i) {
            if (!(tree.nodes[i].edges & kKept)) {
                continue;
            }
            const uint32_t to = tree.node_count++;
            Node& node = tree.nodes[to];
            node = tree.nodes[i];
            node.edges &= ~kKept;
            if (to == 0) {
                node.parent = node.slot = 0;
            } else {
                tree.edges[tree.nodes[node.parent].first_edge + node.slot].child = to;
            }
            const Edge* from = tree.edges + node.first_edge;
            node.first_edge = tree.edge_count;
            for (uint32_t e = 0; e < node.edges; ++e) {
                const Edge edge = from[e];
                if (edge.child != kNone) {
                    tree.nodes[edge.child].edges |= kKept;
                    tree.nodes[edge.child].parent = to;
                }
                tree.edges[tree.edge_count++] = edge;
            }
        }
    }

    // The root becomes the position after `move`, with what the tree knows of it.
    template <class T>
    inline void step_root(T& tree, uint32_t move) {
        const Node& node = tree.nodes[0];
        for (uint32_t i = 0; i < node.edges; ++i) {
            const Edge& edge = tree.edges[node.first_edge + i];
            if (edge.move == move && edge.child != kNone) {
                keep_subtree(tree, edge.child);
                return;
            }
        }
        begin(tree, play(node.position, move), tree.random, tree.noise);
    }

    // Plays `move`, and the other player's pass when it must pass: the root then has a
    // legal move, or the game is over.
    template <class T>
    inline void advance(T& tree, uint32_t move) {
        step_root(tree, move);
        if (must_pass(root(tree))) {
            step_root(tree, kPass);
        }
        if (tree.noise && tree.nodes[0].edges != 0) {
            add_noise(tree);
        }
    }

}  // namespace othello
