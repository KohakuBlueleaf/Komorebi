// Many games on the host's cores, stopped wherever one waits for the network, and the
// reference functions the tests call. native.py is the Python side.
#include <cstring>
#include <memory>
#include <vector>

#include "../reference/solver.hpp"
#include "../search/stand_in.hpp"

using namespace othello;

namespace {

    constexpr uint8_t kEnded = 255;

    // What a search left of one position: the training's row.
    struct Turn {
        Position position;
        uint16_t visits[kSquares];
        int16_t value;  // the search's, for the player to move
        uint8_t move, side;
    };

    // One game: side 0 moves first. A player is a network (0, 1) or alpha-beta
    // (-depth).
    struct Game {
        std::unique_ptr<Tree>
            trees[2];  // a side's; one for both when they are one player
        Position position;
        int32_t players[2];
        uint32_t side = 0;
        bool ended = false;
        std::vector<Turn> turns;

        Tree* tree(uint32_t of) {
            return players[0] == players[1] ? trees[0].get() : trees[of].get();
        }
    };

    struct Games {
        std::vector<Game> games;
        uint32_t simulations, sample_plies, most_plies;
    };

    Position load(const uint32_t* words) {
        return {{words[0], words[1]}, {words[2], words[3]}};
    }

    void store(const Position& p, uint32_t* words) {
        std::memcpy(words, &p, sizeof(p));
    }

    // Plays the side to move's choice; the game's side and position become the next
    // ones.
    void turn(Games& all, Game& game) {
        Turn row = {game.position, {}, 0, 0, static_cast<uint8_t>(game.side)};
        Tree* mine = game.players[game.side] >= 0 ? game.tree(game.side) : nullptr;
        if (mine != nullptr) {
            const Node& node = mine->nodes[0];
            int32_t sum = 0;
            for (uint32_t i = 0; i < node.edges; ++i) {
                const Edge& edge = mine->edges[node.first_edge + i];
                row.visits[edge.move] = edge.visits;
                sum += edge.sum;
            }
            row.value = sum / std::max(1, node.visits - 1);
            row.move = choose(*mine, game.turns.size() < all.sample_plies);
        } else {
            row.move = alpha_beta_move(game.position, -game.players[game.side]);
        }
        game.turns.push_back(row);
        for (auto& tree : game.trees) {
            if (tree) {
                advance(*tree, row.move);
            }
        }
        game.position = play(game.position, row.move);
        game.side ^= 1;
        if (must_pass(game.position)) {
            game.position = pass(game.position);
            game.side ^= 1;
        }
        game.ended = over(game.position) || game.turns.size() >= all.most_plies;
    }

    // Plays on until the game waits for an answer (its network) or has ended (kEnded).
    uint8_t run(Games& all, Game& game) {
        while (!game.ended) {
            const int32_t player = game.players[game.side];
            if (player >= 0) {
                Tree& tree = *game.tree(game.side);
                while (searching(tree, all.simulations)) {
                    if (select(tree)) {
                        return player;
                    }
                }
            }
            turn(all, game);
        }
        return kEnded;
    }

}  // namespace

extern "C" {

// `positions`: n x 4 words, neither over nor a forced pass; `players`: n x 2.
Games* games_make(
    int n,
    const uint32_t* positions,
    const int32_t* players,
    uint32_t simulations,
    uint32_t sample_plies,
    uint32_t most_plies,
    uint32_t noise,
    uint32_t seed
) {
    auto* all = new Games{std::vector<Game>(n), simulations, sample_plies, most_plies};
    for (int i = 0; i < n; ++i) {
        Game& game = all->games[i];
        game.position = load(positions + 4 * i);
        for (uint32_t side = 0; side < 2; ++side) {
            game.players[side] = players[2 * i + side];
            if (game.players[side] >= 0 && game.tree(side) == nullptr) {
                game.trees[side] = std::make_unique<Tree>();
                uint32_t state = (seed + 2 * i + side) * 2654435769u | 1;
                next_random(state);
                begin(*game.trees[side], game.position, state, noise);
            }
        }
    }
    return all;
}

void games_free(Games* all) {
    delete all;
}

// Games first .. first + n - 1 take their answers (those with asked[i] != 255 before
// the call), play on, and write their next questions to `boards` and `asked`.
void games_run(
    Games* all,
    int first,
    int n,
    int threads,
    uint8_t* asked,
    uint32_t* boards,
    const uint16_t* values,
    const uint16_t* logits
) {
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        Game& game = all->games[first + i];
        if (values != nullptr && asked[i] != kEnded) {
            expand(*game.tree(game.side), values[i], logits + kSquares * i);
        }
        asked[i] = run(*all, game);
        if (asked[i] != kEnded) {
            store(leaf(*game.tree(game.side)), boards + 4 * i);
        }
    }
}

int games_turns(const Games* all) {
    size_t turns = 0;
    for (const Game& game : all->games) {
        turns += game.turns.size();
    }
    return static_cast<int>(turns);
}

// Every turn of every game in order, and each game's discs, side 0's less side 1's.
void games_take(
    const Games* all,
    int32_t* game_of,
    uint32_t* positions,
    uint16_t* visits,
    int16_t* values,
    uint8_t* moves,
    uint8_t* sides,
    int32_t* discs
) {
    size_t at = 0;
    for (size_t g = 0; g < all->games.size(); ++g) {
        const Game& game = all->games[g];
        const int32_t difference = disc_difference(game.position);
        discs[g] = game.side == 0 ? difference : -difference;
        for (const Turn& row : game.turns) {
            game_of[at] = g;
            store(row.position, positions + 4 * at);
            std::memcpy(visits + kSquares * at, row.visits, sizeof(row.visits));
            values[at] = row.value;
            moves[at] = row.move;
            sides[at] = row.side;
            ++at;
        }
    }
}

// The rows of n whole games from othello.py's records, `room` bytes each: their number,
// or -1 - g when record g is no game that ends with `discs`.
int games_read(
    int n,
    int room,
    const uint8_t* records,
    const int32_t* lengths,
    const int32_t* discs,
    uint32_t* positions,
    uint16_t* visits,
    int8_t* results
) {
    int at = 0;
    for (int g = 0; g < n; ++g) {
        const uint8_t* byte = records + static_cast<size_t>(room) * g;
        const uint8_t* end = byte + lengths[g];
        const int first = at;
        Position p = start();
        int32_t side = 1;
        while (byte < end) {
            Board moves = legal_moves(p);
            uint32_t left = *byte++, move = kSquares;
            if (!any(moves) || byte + count(moves) > end) {
                return -1 - g;
            }
            store(p, positions + 4 * at);
            uint16_t* row = visits + kSquares * at;
            std::memset(row, 0, kSquares * sizeof(*row));
            while (any(moves)) {
                const uint32_t square = take_square(moves);
                row[square] = *byte++;
                move = left-- == 0 ? square : move;
            }
            if (move == kSquares) {
                return -1 - g;
            }
            results[at++] = side;
            p = play(p, move);
            side = -side;
            if (!any(legal_moves(p)) && any(legal_moves(pass(p)))) {
                p = pass(p);
                side = -side;
            }
        }
        const int32_t last = disc_difference(p);
        if (any(legal_moves(p)) || last != discs[g]) {
            return -1 - g;
        }
        const int32_t won = side * ((last > 0) - (last < 0));
        for (int turn = first; turn < at; ++turn) {
            results[turn] *= won;
        }
    }
    return at;
}

// ---- references and the tests' entries
// ------------------------------------------------

// Positions `plies` random legal moves after the start, none over or a forced pass.
void random_positions(int n, uint32_t plies, uint32_t seed, uint32_t* out) {
    uint32_t state = seed * 2654435769u | 1;
    for (int i = 0; i < n;) {
        Position p = start();
        for (uint32_t ply = 0; ply < plies && any(legal_moves(p)); ++ply) {
            Board moves = legal_moves(p);
            for (uint32_t k = next_random(state) % count(moves); k != 0; --k) {
                take_square(moves);
            }
            p = play(p, take_square(moves));
        }
        if (any(legal_moves(p))) {
            store(p, out + 4 * i++);
        }
    }
}

uint64_t perft(const uint32_t* position, int depth, uint64_t* ended) {
    const Position p = load(position);
    Board moves = legal_moves(p);
    if (depth == 0) {
        return 1;
    }
    uint32_t next[4];
    if (!any(moves)) {
        if (!any(legal_moves(pass(p)))) {
            ++*ended;
            return 0;
        }
        store(pass(p), next);
        return perft(next, depth - 1, ended);
    }
    if (depth == 1) {
        return count(moves);
    }
    uint64_t leaves = 0;
    while (any(moves)) {
        store(play(p, take_square(moves)), next);
        leaves += perft(next, depth - 1, ended);
    }
    return leaves;
}

void board_moves(int n, const uint32_t* positions, uint32_t* moves) {
    for (int i = 0; i < n; ++i) {
        const Board found = legal_moves(load(positions + 4 * i));
        moves[2 * i] = found.low;
        moves[2 * i + 1] = found.high;
    }
}

void board_play(const uint32_t* position, uint32_t move, uint32_t* next) {
    store(play(load(position), move), next);
}

void board_symmetry(const uint32_t* board, uint32_t which, uint32_t* out) {
    const Board turned = symmetry({board[0], board[1]}, which);
    out[0] = turned.low;
    out[1] = turned.high;
}

// Each position's discs with best play, and each legal move's: exact, or with `exact` 0
// the sign alone (-1, 0, 1). 127: not a legal move.
void solve_all(
    int n,
    int threads,
    int exact,
    const uint32_t* positions,
    int8_t* best,
    int8_t* of_move
) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < n; ++i) {
        const Position p = load(positions + 4 * i);
        const int bound = exact ? 64 : 1;
        int8_t* row = of_move + kSquares * i;
        std::memset(row, 127, kSquares);
        int most = -65;
        for (Board moves = legal_moves(p); any(moves);) {
            const uint32_t move = take_square(moves);
            const int score = -solve(play(p, move), -bound, bound);
            row[move] = std::max(-bound, std::min(bound, score));
            most = std::max<int>(most, row[move]);
        }
        best[i] = most;
    }
}

// The search alone, a network that knows nothing (value 0, equal priors) and a tree
// with room for a whole small endgame. Returns the move.
int uniform_search(const uint32_t* position, uint32_t simulations, int32_t* visits) {
    static const uint16_t kFlat[kSquares] = {};
    auto tree = std::make_unique<TreeOf<60000, 65000>>();
    begin(*tree, load(position), 1, 0);
    while (searching(*tree, simulations)) {
        if (select(*tree)) {
            expand(*tree, 0, kFlat);
        }
    }
    *visits = tree->nodes[0].visits;
    return choose(*tree, false);
}

// The games of stand_in.hpp from seeds 1, 3, 5, ..., kRecordWords words a game.
void stand_in_games(int games, int threads, uint32_t simulations, uint32_t* records) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < games; ++i) {
        auto tree = std::make_unique<Tree>();
        play_stand_in(*tree, 2 * i + 1, simulations, records + kRecordWords * i);
    }
}
}
