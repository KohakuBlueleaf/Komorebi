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
            if (units > quota_) {
                stop("quota", units, quota_);
            }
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
            for (uint32_t& word : line_.words) {
                word = 0xBAD0BAD0;  // a word nobody writes is one nobody may read
            }
        }

        void give_up(uint32_t, uint32_t site, uint32_t seen) {
            stop("fault", site, seen);
        }

        static void stop(const char* why, uint32_t a, uint32_t b) {
            std::fprintf(stderr, "%s %u %u\n", why, a, b);
            std::exit(3);
        }

        uint32_t handler_;

    private:
        uint32_t rank_, quota_;
        Message line_ = {};
    };
}  // namespace km

#include "threads.hpp"

static uint32_t next(FILE* file) {
    uint32_t word = 0;
    if (std::fread(&word, 4, 1, file) != 1) {
        std::exit(4);
    }
    return word;
}

// Answers a packet's questions to the batch method: their rows go out on stdout, the
// answers come in on stdin (making/host.py works them out).
template <typename Program, typename Run>
static void answer(Run& run, const km::Packet& packet) {
    if constexpr (Program::kBatch != 0) {
        std::vector<const volatile uint32_t*> asked;
        for (uint32_t index = 0; index < packet.count; index++) {
            const volatile uint32_t* in = packet[index];
            if (*packet.handler == Program::kBatch) {
                asked.push_back(in);
            }
        }
        const uint32_t count = asked.size();
        if (count == 0) {
            return;
        }
        std::vector<uint32_t> rows(count * Program::kRow);
        auto fill = [&] {
            for (uint32_t row = 0; row < count; row++) {
                Program::row(asked[row], &rows[row * Program::kRow]);
            }
        };
        if (!km::faultless(fill)) {
            km::Messages::stop("fault", km::thread_fault.site, km::thread_fault.seen);
        }
        std::fwrite(&count, 4, 1, stdout);
        std::fwrite(rows.data(), 4, rows.size(), stdout);
        std::fflush(stdout);
        run.batch(count);
        for (const volatile uint32_t* in : asked) {
            volatile uint32_t* message = run.answering(in);
            for (uint32_t word = 0; word < Program::kAnswer; word++) {
                message[2 + word] = next(stdin);
            }
            run.answered();
        }
        run.batch_end();
    }
}

// ranks IN OUT: the run's words, then the states' rows; the rows and the status after
// it.
int main(int, char** argv) {
    FILE* in = std::fopen(argv[1], "rb");
    const uint32_t ranks = next(in), quota = next(in);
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
        for (uint32_t last = queue.size(); last > queue.size() - count; last--) {
            std::swap(queue[last - 1], queue[random() % last]);  // any overtakes any
        }
        const std::vector<km::Message> taken(queue.end() - count, queue.end());
        queue.erase(queue.end() - count, queue.end());
        bind(rank);
        const km::Packet packet = {count, taken.data(), &messages[rank].handler_};
        runs[rank].packet(packet);
        answer<Layout>(runs[rank], packet);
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
    return 0;
}
