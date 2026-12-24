// Threads written straight (komorebi.dsl.threads), on pack: state in L1, a thread's own
// in a message, units of quota. After km_messages.hpp (or a stand-in's Messages).
#pragma once

#include <stdint.h>

namespace km {

    // km.Words[N], km.Floats[N].
    template <typename T, uint32_t N>
    struct Values {
        T at[N];

        T& operator[](uint32_t index) {
            return at[index];
        }

        const T& operator[](uint32_t index) const {
            return at[index];
        }
    };

    // The fault that ended a packet's work: the generated code's site, the value seen.
    // Python would raise there; the thread is left where it is and the run given up.
    struct ThreadFault {
        void* back[5];
        uint32_t site, seen;
    };

    inline ThreadFault thread_fault = {};

    [[noreturn]] __attribute__((noinline)) inline void fault(
        uint32_t site, uint32_t seen
    ) {
        thread_fault.site = site;
        thread_fault.seen = seen;
        __builtin_longjmp(thread_fault.back, 1);
    }

    // Runs `body`; false when a fault left it.
    template <typename Body>
    __attribute__((noinline)) bool faultless(Body& body) {
        if (__builtin_setjmp(thread_fault.back) != 0) {
            return false;
        }
        body();
        return true;
    }

    // Python's arithmetic where C++'s differs. An index of `count` elements.
    inline uint32_t index(uint32_t at, uint32_t count, uint32_t site) {
        if (at >= count) {
            fault(site, at);
        }
        return at;
    }

    inline uint32_t divided(uint32_t a, uint32_t b, uint32_t site) {
        if (b == 0) {
            fault(site, a);
        }
        return a / b;
    }

    inline uint32_t remainder(uint32_t a, uint32_t b, uint32_t site) {
        if (b == 0) {
            fault(site, a);
        }
        return a % b;
    }

    inline uint32_t left(uint32_t a, uint32_t by) {
        return by < 32 ? a << by : 0;
    }

    inline uint32_t right(uint32_t a, uint32_t by) {
        return by < 32 ? a >> by : 0;
    }

    // int(x): toward zero, a negative one as its word mod 2^32.
    inline uint32_t whole(float x) {
        return (
            x < 0.0f
                ? static_cast<uint32_t>(static_cast<int32_t>(x))
                : static_cast<uint32_t>(x)
        );
    }

    inline float magnitude(float x) {
        return x < 0.0f ? -x : x;
    }

    inline float floor_of(float x) {
        if (!(magnitude(x) < 8388608.0f)) {  // 2^23: a whole number already
            return x;
        }
        const float toward_zero = static_cast<float>(static_cast<int32_t>(x));
        return toward_zero > x ? toward_zero - 1.0f : toward_zero;
    }

    inline float remainder(float a, float b) {
        return a - floor_of(a / b) * b;
    }

    // min(a, b) and max(a, b): the first of two equals.
    template <typename T>
    inline T least(const T& a, const T& b) {
        return b < a ? b : a;
    }

    template <typename T>
    inline T most(const T& a, const T& b) {
        return b > a ? b : a;
    }

    // Where index i lives: its rank among `Ranks`, its place there.
    template <uint32_t Count, uint32_t Ranks>
    struct Block {
        static constexpr uint32_t kPart = (Count + Ranks - 1) / Ranks;

        static uint32_t owner(uint32_t index) {
            return index / kPart;
        }

        static uint32_t place(uint32_t index) {
            return index % kPart;
        }
    };

    template <uint32_t Count, uint32_t Ranks>
    struct Cyclic {
        static uint32_t owner(uint32_t index) {
            return index % Ranks;
        }

        static uint32_t place(uint32_t index) {
            return index / Ranks;
        }
    };

    // A list of ranks: a word an index in L1, its rank above kPlaceBits, its place
    // below.
    constexpr uint32_t kPlaceBits = 20;

    struct Table {
        const uint32_t* words;

        uint32_t owner(uint32_t index) const {
            return words[index] >> kPlaceBits;
        }

        uint32_t place(uint32_t index) const {
            return words[index] & ((1u << kPlaceBits) - 1);
        }
    };

    struct Whole {  // km.Everywhere

        static uint32_t place(uint32_t index) {
            return index;
        }
    };

    // A state of the program: this core's part at `base`. `Group` ranks hold one copy
    // of it, `Copies` such groups one after another (one: a home).
    template <typename T, typename Place, uint32_t Group = 0, uint32_t Copies = 1>
    struct State {
        T* base;
        Place rule;

        // The rank with index `index`, of the copy rank `me` is among (or the last).
        uint32_t owner(uint32_t index, uint32_t me) const {
            if (Copies == 1) {
                return rule.owner(index);
            }
            return least(me / Group, Copies - 1) * Group + rule.owner(index);
        }

        T& operator()(uint32_t index) const {
            return base[rule.place(index)];
        }
    };

    // How an emitted value meets the one it lands on.
    template <typename T>
    inline void merge_add(T& old, const T& value) {
        old = old + value;
    }

    template <typename T>
    inline void merge_min(T& old, const T& value) {
        old = least(old, value);
    }

    template <typename T>
    inline void merge_max(T& old, const T& value) {
        old = most(old, value);
    }

    template <typename T>
    inline void merge_store(T& old, const T& value) {
        old = value;
    }

    template <typename T, uint32_t N>
    inline void merge_add(Values<T, N>& old, const Values<T, N>& value) {
        for (uint32_t k = 0; k < N; k++) {
            merge_add(old[k], value[k]);
        }
    }

    template <typename T, uint32_t N>
    inline void merge_min(Values<T, N>& old, const Values<T, N>& value) {
        for (uint32_t k = 0; k < N; k++) {
            merge_min(old[k], value[k]);
        }
    }

    template <typename T, uint32_t N>
    inline void merge_max(Values<T, N>& old, const Values<T, N>& value) {
        for (uint32_t k = 0; k < N; k++) {
            merge_max(old[k], value[k]);
        }
    }

    constexpr uint32_t kThreadMessageWords = 64;  // a message's most, 256 bytes
    // A rank's status words, which the host reads after the run.
    constexpr uint32_t kThreadsEnded = 0;  // threads that ended on this rank
    constexpr uint32_t kThreadsLeft = 1;   // threads of this rank that never started
    constexpr uint32_t kThreadsStatusWords = 4;

    // What a rank wants units for, the first the most pressing.
    constexpr uint32_t kWantSend = 0;   // a thread here waits to emit a value
    constexpr uint32_t kWantStart = 1;  // threads wait to start
    constexpr uint32_t kWantNone = 2;

    // A rank's threads of one run. A message (a thread, a value, a token) takes a unit
    // where it is sent and leaves it where it ends; a token goes round for more.
    class Threads {
    public:
        // `token`: the token's handler; `lines`: this rank's status words in L1.
        Threads(Messages& messages, uint32_t token, uint32_t* lines) :
            messages_(messages), token_(token), lines_(lines) {
            lines_[kThreadsEnded] = 0;
            lines_[kThreadsLeft] = 0;
        }

        uint32_t rank() const {
            return messages_.rank();
        }

        // Word `word` on of the message to send, and of one that arrived. Copied by
        // words: the compiler takes a memcpy between these for one of bytes.
        template <typename T>
        void put(uint32_t word, const T& value) {
            const Word* words = reinterpret_cast<const Word*>(&value);
            for (uint32_t k = 0; k < sizeof(T) / 4; k++) {
                out_[word + k] = words[k];
            }
        }

        template <typename T>
        static void get(const volatile uint32_t* in, uint32_t word, T& value) {
            Word* words = reinterpret_cast<Word*>(&value);
            for (uint32_t k = 0; k < sizeof(T) / 4; k++) {
                words[k] = in[word + k];
            }
        }

        // The thread, its state put, goes on at rank `to` as handler `entry`.
        void go(uint32_t to, uint32_t entry) {
            if (fresh_) {
                fresh_ = false;
                messages_.send_or_give_up(to, out_, entry);
            } else {
                messages_.forward(to, out_, entry);
            }
        }

        // Whether a value may be emitted now; if not, the thread puts its state and is
        // sent to its own rank, `again`, to try once more when units are back.
        bool unit() {
            stalled_ = free() == 0;
            return !stalled_;
        }

        void again(uint32_t entry) {
            go(rank(), entry);
            ask_units();
        }

        // A value for the merge `entry` of rank `to`, while the thread goes on.
        void emit(uint32_t to, uint32_t entry) {
            messages_.send_or_give_up(to, out_, entry);
        }

        // The thread, or a message, ends here.
        void end() {
            leave();
            lines_[kThreadsEnded]++;
        }

        // The thread ends with a value for the merge `entry` of rank `to`.
        void last(uint32_t to, uint32_t entry) {
            lines_[kThreadsEnded]++;
            go(to, entry);
        }

        void leave() {
            if (!fresh_) {
                messages_.consume();
            }
            fresh_ = false;
        }

        // Threads 0 to count - 1: thread i starts on rank i mod the ranks, while the
        // rank has `units` units free (its own message's, one more if it emits).
        void begin(uint32_t count, uint32_t units) {
            next_ = rank();
            count_ = count;
            units_ = units;
        }

        template <typename Start>
        void more(Start start) {
            while (next_ < count_ && free() >= units_) {
                fresh_ = true;
                const uint32_t index = next_;
                next_ = (
                    count_ - next_ > messages_.count()
                        ? next_ + messages_.count()
                        : count_
                );
                start(index);
            }
            if (next_ < count_) {
                ask_units();
            }
        }

        // A token at a rank it passes. The most pressing want, then the lowest rank,
        // gets all the units the others have free: one of them can always go on.
        void token(const volatile uint32_t* in) {
            const uint32_t owner = in[1];
            uint32_t units = in[2];
            if (owner == rank()) {
                asked_ = false;
                for (units++; units != 0; units--) {  // its own unit too
                    messages_.consume();
                }
                return;
            }
            const uint32_t wanted = in[3], mine = want();
            if (units == 0) {
                if (mine == kWantNone) {
                    units = (free() + 1) / 2;
                } else if (wanted < mine || (wanted == mine && owner < rank())) {
                    units = free();
                }
                messages_.take(units);
            }
            out_[1] = owner;
            out_[2] = units;
            out_[3] = wanted;
            messages_.forward(units != 0 ? owner : after(), out_, token_);
        }

        void close() {
            lines_[kThreadsLeft] = next_ < count_;
        }

    private:
        using Word __attribute__((may_alias)) = uint32_t;

        uint32_t after() const {
            return rank() + 1 < messages_.count() ? rank() + 1 : 0;
        }

        // Units free: the quota less a started thread's own and the token's.
        uint32_t free() const {
            const uint32_t kept = fresh_ + !asked_;
            return messages_.quota() > kept ? messages_.quota() - kept : 0;
        }

        void ask_units() {
            if (asked_ || messages_.count() == 1) {
                return;
            }
            asked_ = true;
            out_[1] = rank();
            out_[2] = 0;
            out_[3] = want();
            messages_.send_or_give_up(after(), out_, token_);
        }

        uint32_t want() const {
            return stalled_ ? kWantSend : next_ < count_ ? kWantStart : kWantNone;
        }

        Messages& messages_;
        uint32_t token_;
        uint32_t* lines_;
        bool fresh_ = false;    // the thread in hand started here: no unit taken yet
        bool asked_ = false;    // the token is on its way
        bool stalled_ = false;  // a thread goes round this rank for want of a unit
        uint32_t next_ = 0, count_ = 0, units_ = 1;
        uint32_t out_[kThreadMessageWords] = {};
    };

    // A run of the threads of `Program` (the generated struct) as one dynamic run, on
    // pack: `messages` its side of it.
    template <typename Program>
    class ThreadsRun {
    public:
        // `args` the RUN command's words: how many threads, then their arguments.
        ThreadsRun(
            Messages& messages, uint32_t* lines, uint32_t method, const uint32_t* args
        ) :
            messages_(messages),
            threads_(messages, Program::kToken, lines),
            method_(method),
            args_(args) {
        }

        // Starts what may start now; the rest after a packet.
        void begin() {
            threads_.begin(args_[0], Program::units(method_));
            work([&] {
                start();
            });
        }

        void packet(const Packet& packet) {
            work([&] {
                for (uint32_t index = 0; index < packet.count; index++) {
                    const volatile uint32_t* in = packet[index];
                    const uint32_t entry = messages_.handler();
                    if (entry == Program::kToken) {
                        threads_.token(in);
                    } else {
                        Program::enter(threads_, entry, in, args_);
                    }
                }
                start();
            });
        }

        void close() {
            threads_.close();
        }

    private:
        void start() {
            threads_.more([&](uint32_t index) {
                Program::start(threads_, method_, index, args_);
            });
        }

        template <typename Body>
        void work(Body body) {
            if (!failed_ && !faultless(body)) {
                failed_ = true;
                messages_.give_up(
                    kWhereMessagesFault, thread_fault.site, thread_fault.seen
                );
            }
        }

        Messages& messages_;
        Threads threads_;
        uint32_t method_;
        const uint32_t* args_;
        bool failed_ = false;
    };

}  // namespace km
