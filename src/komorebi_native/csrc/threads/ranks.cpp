// The ranks of a dynamic run on the host: km::Messages as km_threads.hpp uses it, the
// messages of a rank handed over in any order; the generated threads.hpp on it.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <vector>

namespace km {
    constexpr uint32_t kWhereMessagesFault = 101;

    inline uint32_t wall() {
        return 0;
    }

    inline uint64_t wall64() {
        return 0;
    }

    struct Message {
        uint32_t handler;
        uint32_t words[64];
    };

    std::vector<std::vector<Message>> queues;
    uint64_t sent = 0;

    struct Packet {
        uint32_t count;
        const Message* messages;
        uint32_t* handler;

        const volatile uint32_t* operator[](uint32_t index) const {
            *handler = messages[index].handler;
            return messages[index].words;
        }
    };

    class Messages {
    public:
        Messages(uint32_t rank, uint32_t quota) :
            handler_(0), rank_(rank), quota_(quota) {
        }

        uint32_t rank() const {
            return rank_;
        }

        uint32_t count() const {
            return queues.size();
        }

        uint32_t quota() const {
            return quota_;
        }

        uint32_t handler() const {
            return handler_;
        }

        void consume() {
            quota_++;
        }

        void take(uint32_t units) {
            quota_ -= units;
        }

        volatile uint32_t* reserve(uint32_t to) {
            if (to >= count()) {
                stop("rank", to, 0);
            }
            return line_.words;
        }

        void commit(uint32_t to, uint32_t handler) {
            line_.handler = handler;
            queues[to].push_back(line_);
            sent++;
        }

        void forward(uint32_t to, const uint32_t* words, uint32_t handler) {
            volatile uint32_t* line = reserve(to);
            for (uint32_t word = 1; word < kWords; word++) {
                line[word] = words[word];
            }
            commit(to, handler);
        }

        void send_or_give_up(uint32_t to, const uint32_t* words, uint32_t handler) {
            if (quota_ == 0) {
                stop("quota", to, 0);
            }
            quota_--;
            forward(to, words, handler);
        }

        void give_up(uint32_t, uint32_t site, uint32_t seen) {
            stop("fault", site, seen);
        }

        static void stop(const char* why, uint32_t a, uint32_t b) {
            std::printf("%s %u %u\n", why, a, b);
            std::exit(3);
        }

        static uint32_t kWords;
        uint32_t handler_;

    private:
        uint32_t rank_, quota_;
        Message line_ = {};
    };

    uint32_t Messages::kWords = 0;
}  // namespace km

#include "threads.hpp"

static uint32_t next(FILE* file) {
    uint32_t word = 0;
    if (std::fread(&word, 4, 1, file) != 1) {
        std::exit(4);
    }
    return word;
}

// ranks IN OUT: the run's words, then the states' rows; the rows and the status after
// it.
int main(int, char** argv) {
    FILE* in = std::fopen(argv[1], "rb");
    const uint32_t ranks = next(in), quota = next(in);
    km::Messages::kWords = next(in);
    std::mt19937 random(next(in));
    std::vector<uint32_t> args(next(in));
    for (uint32_t& word : args) {
        word = next(in);
    }
    std::vector<std::vector<uint32_t>> rows(next(in));
    for (std::vector<uint32_t>& row : rows) {
        row.resize(next(in));
        for (uint32_t& word : row) {
            word = next(in);
        }
    }
    std::fclose(in);
    km::queues.resize(ranks);
    using Layout = km_program::Program;
    const uint32_t frame_words = Layout::kLayout.frames * Layout::kLayout.frame_words;
    const uint32_t slot_words = (
        km::kBoxHead + km::most<uint32_t>(Layout::kLayout.value_words, 2)
    );
    std::vector<uint32_t> status(km::kThreadsStatusWords * ranks),
        frames((frame_words + 1) * ranks);
    std::vector<uint32_t> turns(ranks * ranks),
        box((Layout::kLayout.slots * slot_words + 1) * ranks);
    std::deque<km::Messages> messages;
    std::deque<km::ThreadsRun<km_program::Program>> runs;
    const auto bind = [&](uint32_t rank) {
        km_program::Program::bind([&](uint32_t n) {
            return (
                reinterpret_cast<uintptr_t>(
                    rows[n].data() + rank * (rows[n].size() / ranks)
                )
            );
        });
    };
    for (uint32_t rank = 0; rank < ranks; rank++) {
        messages.emplace_back(rank, quota);
        const km::ThreadMemory memory = {
            &status[km::kThreadsStatusWords * rank],
            &frames[rank * (frames.size() / ranks)],
            &box[rank * (box.size() / ranks)],
            &turns[rank * ranks]
        };
        runs.emplace_back(messages.back(), memory, args.data());
    }
    for (uint32_t rank = 0; rank < ranks; rank++) {
        bind(rank);
        runs[rank].begin();
    }
    for (;;) {
        std::vector<uint32_t> busy;
        for (uint32_t rank = 0; rank < ranks; rank++) {
            if (!km::queues[rank].empty()) {
                busy.push_back(rank);
            }
        }
        if (busy.empty()) {
            break;
        }
        const uint32_t rank = busy[random() % busy.size()];
        std::vector<km::Message>& queue = km::queues[rank];
        const uint32_t most = queue.size() < 32 ? queue.size() : 32;
        const uint32_t count = 1 + random() % most;
        std::shuffle(queue.begin(), queue.end(), random);  // any may overtake any
        const std::vector<km::Message> taken(queue.end() - count, queue.end());
        queue.erase(queue.end() - count, queue.end());
        bind(rank);
        runs[rank].packet({count, taken.data(), &messages[rank].handler_});
    }
    uint32_t units = 0;
    for (uint32_t rank = 0; rank < ranks; rank++) {
        runs[rank].close();
        units += messages[rank].quota();
    }
    if (units != quota * ranks) {
        km::Messages::stop("units", units, quota * ranks);
    }
    FILE* out = std::fopen(argv[2], "wb");
    std::fwrite(status.data(), 4, status.size(), out);
    for (const std::vector<uint32_t>& row : rows) {
        std::fwrite(row.data(), 4, row.size(), out);
    }
    std::fwrite(frames.data(), 4, frames.size(), out);
    std::fclose(out);
    std::printf("sent %llu\n", static_cast<unsigned long long>(km::sent));
    return 0;
}
