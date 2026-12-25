// Threads written straight (komorebi.dsl.threads), on pack: state in L1, a thread's own
// in a message, units of quota. After km_messages.hpp (or a stand-in's Messages).
#pragma once

#include <stdint.h>

#include "komorebi/device/core/km_bits.hpp"
#include "komorebi/device/core/km_float.hpp"

KM_FLOATS_BEGIN

namespace km {

    // km.Words[N], km.Floats[N].
    template <typename T, uint32_t N>
    struct Values {
        alignas(4) T at[N];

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

    [[noreturn]] KM_ONCE inline void fault(uint32_t site, uint32_t seen) {
        thread_fault.site = site;
        thread_fault.seen = seen;
        __builtin_longjmp(thread_fault.back, 1);
    }

    // Runs `body`; false when a fault left it.
    template <typename Body>
    KM_ONCE bool faultless(Body& body) {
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

    // min(a, b) and max(a, b): the first of two equals.
    template <typename T>
    inline T least(const T& a, const T& b) {
        return b < a ? b : a;
    }

    template <typename T>
    inline T most(const T& a, const T& b) {
        return b > a ? b : a;
    }

    // A word of a value of any type. The attribute is lost where a template deduces
    // the type, so what copies values names Word itself.
    using Word __attribute__((may_alias)) = uint32_t;

    inline void copy(Word* to, const Word* from, uint32_t words) {
        for (uint32_t k = 0; k < words; k++) {
            to[k] = from[k];
        }
    }

    inline void copy(Word* to, const volatile Word* from, uint32_t words) {
        for (uint32_t k = 0; k < words; k++) {
            to[k] = from[k];
        }
    }

    // A held object before its __init__: every field 0.
    template <typename T>
    inline void clear(T& object) {
        Word* words = reinterpret_cast<Word*>(&object);
        for (uint32_t word = 0; word < sizeof(T) / 4; word++) {
            words[word] = 0;
        }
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

    // The values a function returns together.
    template <typename T, typename... Rest>
    struct Several {
        T first;
        Several<Rest...> rest;
    };

    template <typename T>
    struct Several<T> {
        T first;
    };

    // Value `K` of them.
    template <uint32_t K, typename... T>
    inline const auto& value_of(const Several<T...>& values) {
        if constexpr (K == 0) {
            return values.first;
        } else {
            return value_of<K - 1>(values.rest);
        }
    }

    // A state of the program: this core's part at `base`. `Group` ranks hold one copy
    // of it, `Copies` such groups one after another (one: a home).
    template <typename T, typename Place, uint32_t Group = 0, uint32_t Copies = 1>
    struct State {
        T* base;
        Place rule;

        // The rank with index `index`, of the copy rank `me` is among; the ranks after
        // the last copy take one each.
        uint32_t owner(uint32_t index, uint32_t me) const {
            if (Copies == 1) {
                return rule.owner(index);
            }
            const uint32_t copy = (
                me < Copies * Group ? me / Group : me - Copies * Group
            );
            return copy * Group + rule.owner(index);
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

    constexpr uint32_t kThreadMethods = 4;  // thread methods of a program, at most
    // A rank's status words, which the host reads after the run.
    constexpr uint32_t kThreadsEnded = 0;    // threads that ended on this rank
    constexpr uint32_t kThreadsLeft = 1;     // threads of this rank that never started
    constexpr uint32_t kThreadsUnread = 2;   // values sent to threads that never waited
    constexpr uint32_t kThreadsBatches = 3;  // batches of questions this rank answered
    constexpr uint32_t kThreadsQuestions = 4;  // the questions in them
    // Two words each, the low one first: a run may last longer than 2^32 cycles, 3 s.
    constexpr uint32_t kThreadsBusy = 6;    // cycles pack's CPU worked on threads
    constexpr uint32_t kThreadsCycles = 8;  // cycles of its run, begin to end
    constexpr uint32_t kThreadsStatusWords = 12;

    // A frame: a thread that waits on a core. Its head, the value it waited for, its
    // state, its held objects.
    constexpr uint32_t kFrameState = 0;
    constexpr uint32_t kFrameEntry = 1;   // where the thread goes on
    constexpr uint32_t kFrameThread = 2;  // its index
    constexpr uint32_t kFrameHead = 4;
    constexpr uint32_t kFrameFree = 0;
    constexpr uint32_t kFrameHeld = 1;   // its thread runs
    constexpr uint32_t kFrameWaits = 2;  // for an answer or a value
    constexpr uint32_t kFrameReady = 3;  // the value is in it
    constexpr uint32_t kFrameMeets = 4;  // for a value, its permit given back

    // A slot of a rank's box, where a value sent and the thread that waits for it meet:
    // the value's words, or the thread's rank and entry, then its frame.
    constexpr uint32_t kBoxKind = 0;
    constexpr uint32_t kBoxPair = 1;  // the two methods
    constexpr uint32_t kBoxTo = 2;    // the two threads
    constexpr uint32_t kBoxFrom = 3;
    constexpr uint32_t kBoxHead = 4;
    // Word 1 of a value's message: the pair, the sending rank above it, then the number
    // of the value among those from that rank to this one.
    constexpr uint32_t kValueRank = 4;
    constexpr uint32_t kValueNumber = 16;
    static_assert(kThreadMethods * kThreadMethods <= 1u << kValueRank, "a pair");
    constexpr uint32_t kBoxValue = 1;
    constexpr uint32_t kBoxWaits = 2;

    // The ranks a method's threads run on or its questions go to: index i to rank
    // first + i mod count.
    struct Span {
        uint32_t first, count;

        uint32_t home(uint32_t index) const {
            return first + index % count;
        }
    };

    // What the program's threads need of a rank's L1 and of the messages' handlers.
    struct ThreadLayout {
        uint32_t frames, frame_words;
        uint32_t value_words;                  // of the longest answer or value
        uint32_t held;                         // a frame's first word of held objects
        uint32_t slots;                        // of the box
        uint32_t token, box_value, box_waits;  // handlers
        uint32_t box_site;                     // of a full box
        Span spans[kThreadMethods];            // where each method's threads run
    };

    struct ThreadMemory {
        uint32_t *status, *frames, *box;
        uint32_t* turns;  // a rank: values sent to it (above), values taken from it
    };

    // What a rank wants units for, the first the most pressing.
    constexpr uint32_t kWantSend = 0;   // a thread here waits to emit a value
    constexpr uint32_t kWantStart = 1;  // threads wait to start or to go on
    constexpr uint32_t kWantNone = 2;
    constexpr uint32_t kLacksUnits = 1;  // what its token goes round for, a bit each
    constexpr uint32_t kLacksPermits = 2;

    // A rank's threads of one run. A message (a thread, a value, a token) takes a unit
    // where it is sent and leaves it where it ends; a token goes round for more.
    class Threads {
        static constexpr uint32_t kPermitsAll = 1u << 20;  // no thread needs two units
        // Some rank can always send: each keeps a unit for its token, and a thread that
        // holds one has a permit too, of which there are a quarter as many.

    public:
        Threads(
            Messages& messages, const ThreadLayout& layout, const ThreadMemory& memory
        ) :
            messages_(messages), layout_(layout), memory_(memory) {
            for (uint32_t word = 0; word < kThreadsStatusWords; word++) {
                memory_.status[word] = 0;
            }
            count(kThreadsCycles, 0 - wall64());
            for (uint32_t number = 0; number < layout_.frames; number++) {
                frame(number)[kFrameState] = kFrameFree;
            }
            for (
                uint32_t rank = 0; layout_.slots != 0 && rank < messages_.count();
                rank++
            ) {
                memory_.turns[rank] = 0;
            }
        }

        uint32_t rank() const {
            return messages_.rank();
        }

        // The rank thread `index` of method `method` starts on, and has its values at.
        uint32_t home(uint32_t method, uint32_t index) const {
            return layout_.spans[method].home(index);
        }

        // Where the next message, to rank `to`, is written, from word 1 on; nullptr
        // once the run is given up. The sender's word 0 follows with the message.
        uint32_t* out(uint32_t to) {
            return const_cast<uint32_t*>(messages_.reserve(to));
        }

        // Words `word` on of a message or a frame, read and written. By words: the
        // compiler takes a memcpy between these for one of bytes.
        template <typename T>
        static void get(const volatile uint32_t* in, uint32_t word, T& value) {
            copy(reinterpret_cast<Word*>(&value), in + word, sizeof(T) / 4);
        }

        template <typename T>
        static void set(uint32_t* to, uint32_t word, const T& value) {
            copy(to + word, reinterpret_cast<const Word*>(&value), sizeof(T) / 4);
        }

        // The thread, its state put, goes on at rank `to` as handler `entry`.
        void go(uint32_t to, uint32_t entry) {
            release();
            pass(to, entry);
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
            messages_.take(1);
            send(to, entry);
        }

        // The thread, or a message, ends here.
        void end() {
            release();
            leave();
            permits_++;
            memory_.status[kThreadsEnded]++;
        }

        // The thread ends with a value for the merge `entry` of rank `to`.
        void last(uint32_t to, uint32_t entry) {
            memory_.status[kThreadsEnded]++;
            permits_++;
            go(to, entry);
        }

        void leave() {
            if (!fresh_) {
                messages_.consume();
            }
            fresh_ = false;
        }

        // Whether the thread has a frame, or one is free.
        bool room() const {
            return frame_ != nullptr || held_ < layout_.frames;
        }

        // The thread's frame, taken if it has none: its state's words (`held()`: its
        // held objects'). None free: the fault of `site`.
        KM_ONCE uint32_t* hold(uint32_t site) {
            for (uint32_t number = 0; frame_ == nullptr; number++) {
                if (number == layout_.frames) {
                    fault(site, layout_.frames);
                }
                if (frame(number)[kFrameState] == kFrameFree) {
                    frame_ = frame(number);
                    frame_[kFrameState] = kFrameHeld;
                    held_++;
                }
            }
            return frame_ + kFrameHead + layout_.value_words;
        }

        uint32_t* held() const {
            return frame_ + layout_.held;
        }

        // Thread `thread`, its state in its frame, asks `method` at rank `to` (its
        // values put, from word 3) and goes on as `entry` when the answer is here.
        void ask(uint32_t to, uint32_t method, uint32_t entry, uint32_t thread) {
            const uint32_t number = park(kFrameWaits, entry, thread);
            if (uint32_t* message = out(to)) {
                message[1] = rank() | entry << 16;
                message[2] = number;
            }
            pass(to, method);
        }

        // The answer to the question `in`.
        template <typename T>
        void answer(const volatile uint32_t* in, const T& value) {
            reply(in[1], in[2], reinterpret_cast<const Word*>(&value), sizeof(T) / 4);
        }

        // The outgoing message that answers the question `in` of a batch, the answer's
        // words to be set in it from word 2 on, nullptr once the run is given up.
        volatile uint32_t* answering(const volatile uint32_t* in) {
            asker_ = in[1];
            volatile uint32_t* message = messages_.reserve(asker_ & 0xFFFF);
            if (message != nullptr) {
                message[1] = in[2];
            }
            return message;
        }

        // That message sent.
        void answered() {
            messages_.commit(asker_ & 0xFFFF, asker_ >> 16);
        }

        void batched(uint32_t questions) {
            memory_.status[kThreadsBatches]++;
            memory_.status[kThreadsQuestions] += questions;
        }

        // Thread `thread` goes on as `entry` when units are back, its state in its
        // frame.
        void later(uint32_t entry, uint32_t thread) {
            park(kFrameReady, entry, thread);
            ready_++;
            permits_++;
            stalled_ = false;
            leave();
        }

        // Whether the thread the answer `in` is for goes on now. With no permit it is
        // ready: more(), after every packet, starts it or sends the token for one.
        bool answered(const volatile uint32_t* in) {
            uint32_t* waiting = frame(in[1]);
            if (waiting[kFrameState] == kFrameMeets) {
                if (permits_ == 0) {
                    copy(waiting + kFrameHead, in + 2, layout_.value_words);
                    waiting[kFrameState] = kFrameReady;
                    ready_++;
                    leave();
                    return false;
                }
                permits_--;
            }
            resume(in[1]);
            return true;
        }

        // The thread of frame `number` goes on.
        void resume(uint32_t number) {
            frame_ = frame(number);
            frame_[kFrameState] = kFrameHeld;
        }

        // Word 1 of the message with the next value from here to home rank `to`: two
        // messages of a pair of ranks may overtake each other, two values may not.
        uint32_t numbered(uint32_t pair, uint32_t to) {
            const uint32_t number = memory_.turns[to] >> kValueNumber;
            memory_.turns[to] += 1u << kValueNumber;
            return number << kValueNumber | rank() << kValueRank | pair;
        }

        // A value from thread `from` to thread `to`, at `to`'s home rank.
        template <typename T>
        KM_ONCE void deliver(
            uint32_t pair, uint32_t to, uint32_t from, const T& value
        ) {
            const uint32_t words = sizeof(T) / 4;
            const Word* in = reinterpret_cast<const Word*>(&value);
            uint32_t* slot = met(kBoxWaits, pair, to, from);
            if (slot == nullptr) {
                copy(store(kBoxValue, pair, to, from), in, words);
            } else if (!give(slot, in, words)) {
                messages_.take(1);
                reply(slot[kBoxHead], slot[kBoxHead + 1], in, words);
                remove(slot);
            }
        }

        // The same of a value that came as a message: words 1 to 3, then the value. One
        // before its turn goes round this rank: a box may be full of others.
        void value(const volatile uint32_t* in) {
            const uint32_t words = layout_.value_words;
            const uint32_t pair = in[1] & ((1u << kValueRank) - 1);
            const uint32_t number = in[1] >> kValueNumber;
            uint32_t& turn = (
                memory_.turns[(in[1] & ((1u << kValueNumber) - 1)) >> kValueRank]
            );
            if (((turn ^ number) & ((1u << kValueNumber) - 1)) != 0) {
                if (uint32_t* message = out(rank())) {
                    copy(message + 1, in + 1, 3 + words);
                }
                send(rank(), layout_.box_value);
                return;
            }
            turn = (
                (turn & ~((1u << kValueNumber) - 1)) |
                ((number + 1) & ((1u << kValueNumber) - 1))
            );
            uint32_t* slot = met(kBoxWaits, pair, in[2], in[3]);
            if (slot == nullptr) {
                copy(store(kBoxValue, pair, in[2], in[3]), in + 4, words);
                leave();
            } else if (give(slot, in + 4, words)) {
                leave();
            } else {
                reply(slot[kBoxHead], slot[kBoxHead + 1], in + 4, words);
                remove(slot);
            }
        }

        // Whether the value thread `from` sent to `to` is on this rank: then it is
        // taken.
        template <typename T>
        bool take(uint32_t pair, uint32_t to, uint32_t from, T& value) {
            uint32_t* slot = (
                home(pair / kThreadMethods, to) == rank()
                    ? met(kBoxValue, pair, to, from)
                    : nullptr
            );
            if (slot != nullptr) {
                get(slot, kBoxHead, value);
                remove(slot);
            }
            return slot != nullptr;
        }

        // Thread `to`, its state in its frame, goes on as `entry` when that value is
        // here.
        KM_ONCE void wait(uint32_t pair, uint32_t to, uint32_t from, uint32_t entry) {
            const uint32_t number = park(kFrameMeets, entry, to);
            permits_++;
            if (home(pair / kThreadMethods, to) == rank()) {
                uint32_t* words = store(kBoxWaits, pair, to, from);
                words[0] = rank() | entry << 16;
                words[1] = number;
                leave();
                return;
            }
            const uint32_t at = home(pair / kThreadMethods, to);
            if (uint32_t* message = out(at)) {
                message[1] = pair;
                message[2] = to;
                message[3] = from;
                message[4] = rank() | entry << 16;
                message[5] = number;
            }
            pass(at, layout_.box_waits);
        }

        // A thread that waits elsewhere, at its home rank. No number: it waits for one
        // value at a time, so no other wait of its own can overtake this one.
        void waits(const volatile uint32_t* in) {
            uint32_t* slot = met(kBoxValue, in[1], in[2], in[3]);
            if (slot == nullptr) {
                copy(store(kBoxWaits, in[1], in[2], in[3]), in + 4, 2);
                leave();
            } else {
                reply(in[4], in[5], slot + kBoxHead, layout_.value_words);
                remove(slot);
            }
        }

        // `count` threads of method `method` (0 on): thread i starts on its home rank,
        // while that has `units` units free and, `framed`, a frame.
        void begin(uint32_t method, uint32_t count, uint32_t units, bool framed) {
            Starts& starts = starts_[method];
            const uint32_t at = rank() - layout_.spans[method].first;
            starts.next = at;
            starts.count = at < layout_.spans[method].count ? count : 0;
            starts.framed = framed;
            units_ = most<uint32_t>(units_, units);
            const uint32_t quota = messages_.quota();  // the rest is the values'
            permits_ = units_ == 1 ? kPermitsAll : most<uint32_t>(quota / 4, 1);
        }

        // Goes on with the threads whose value came, then starts new ones.
        template <typename Start, typename Resume>
        void more(Start start, Resume resume_at) {
            for (bool moved = true; moved && may_go();) {
                moved = false;
                for (uint32_t n = 0; ready_ != 0 && n < layout_.frames; n++) {
                    if (!may_go()) {
                        break;
                    }
                    if (frame(n)[kFrameState] == kFrameReady) {
                        ready_--;
                        permits_--;
                        resume(n);
                        fresh_ = moved = true;
                        resume_at(frame_[kFrameEntry], frame_ + kFrameHead);
                    }
                }
                for (uint32_t method = 0; method < kThreadMethods; method++) {
                    Starts& starts = starts_[method];
                    while (may_start(starts) && may_go()) {
                        const uint32_t index = starts.next;
                        const uint32_t ranks = layout_.spans[method].count;
                        starts.next = (
                            starts.count - index > ranks ? index + ranks : starts.count
                        );
                        permits_--;
                        fresh_ = moved = true;
                        start(method, index);
                    }
                }
            }
            if (want() != kWantNone) {
                ask_units();
            }
        }

        // A token at a rank it passes. The most pressing want, then the lowest rank,
        // gets all that the others have free of what it lacks: permits, then units.
        void token(const volatile uint32_t* in) {
            const uint32_t owner = in[1], wanted = in[3], mine = want();
            uint32_t units = in[2], permits = in[4];
            if (owner == rank()) {
                asked_ = false;
                permits_ += permits;
                for (units++; units != 0; units--) {  // its own unit too
                    messages_.consume();
                }
                return;
            }
            const bool half = mine == kWantNone;
            const bool first = wanted < mine || (wanted == mine && owner < rank());
            if ((in[5] & kLacksPermits) != 0 && permits == 0 && (half || first)) {
                permits = half ? (permits_ + 1) / 2 : permits_;
                permits_ -= permits;
            }
            // Units are of no use to a rank with no permit, nor to a token with none.
            const bool may = (in[5] & kLacksPermits) == 0 || permits != 0;
            bool found = may && (in[5] & kLacksUnits) == 0;
            if (may && !found) {
                if (half || first || (wanted == mine && permits_ == 0)) {
                    units = half ? (free() + 1) / 2 : free();
                    messages_.take(units);
                }
                found = units != 0;
            }
            put_token(found ? owner : after(), owner, units, wanted, permits, in[5]);
        }

        // Pack's CPU has worked since `started`.
        void worked(uint32_t started) {
            count(kThreadsBusy, wall() - started);
        }

        void close() {
            count(kThreadsCycles, wall64());
            for (const Starts& starts : starts_) {
                memory_.status[kThreadsLeft] += starts.next < starts.count;
            }
            for (uint32_t n = 0; n < boxed_; n++) {
                memory_.status[kThreadsUnread] += slot_at(n)[kBoxKind] == kBoxValue;
            }
        }

    private:
        // `cycles` more in the two status words from `word` on.
        void count(uint32_t word, uint64_t cycles) {
            uint32_t* at = memory_.status + word;
            cycles += static_cast<uint64_t>(at[1]) << 32 | at[0];
            at[0] = static_cast<uint32_t>(cycles);
            at[1] = static_cast<uint32_t>(cycles >> 32);
        }

        struct Starts {
            uint32_t next = 0, count = 0;
            bool framed = false;
        };

        uint32_t after() const {
            return rank() + 1 < messages_.count() ? rank() + 1 : 0;
        }

        // The message to send goes with the thread's own unit.
        void pass(uint32_t to, uint32_t entry) {
            if (fresh_) {
                fresh_ = false;
                messages_.take(1);
            }
            send(to, entry);
        }

        // The message written, if any word of it was, goes to rank `to` for `entry`.
        void send(uint32_t to, uint32_t entry) {
            if (messages_.reserve(to) != nullptr) {
                messages_.commit(to, entry);
            }
        }

        // The value goes to the thread in frame `number` at `where`: its rank, its
        // entry above.
        void reply(
            uint32_t where, uint32_t number, const volatile Word* value, uint32_t words
        ) {
            if (uint32_t* message = out(where & 0xFFFF)) {
                message[1] = number;
                copy(message + 2, value, words);
            }
            send(where & 0xFFFF, where >> 16);
        }

        void put_token(
            uint32_t to,
            uint32_t owner,
            uint32_t units,
            uint32_t wanted,
            uint32_t permits,
            uint32_t lacks
        ) {
            if (uint32_t* message = out(to)) {
                message[1] = owner;
                message[2] = units;
                message[3] = wanted;
                message[4] = permits;
                message[5] = lacks;
            }
            send(to, layout_.token);
        }

        uint32_t* frame(uint32_t number) const {
            return memory_.frames + number * layout_.frame_words;
        }

        void release() {
            if (frame_ != nullptr) {
                frame_[kFrameState] = kFrameFree;
                frame_ = nullptr;
                held_--;
            }
        }

        // The thread leaves its frame in `state`; the frame's number.
        uint32_t park(uint32_t state, uint32_t entry, uint32_t thread) {
            frame_[kFrameState] = state;
            frame_[kFrameEntry] = entry;
            frame_[kFrameThread] = thread;
            const uint32_t number = (frame_ - memory_.frames) / layout_.frame_words;
            frame_ = nullptr;
            return number;
        }

        uint32_t* slot_at(uint32_t number) const {
            return (
                memory_.box +
                number * (kBoxHead + most<uint32_t>(layout_.value_words, 2))
            );
        }

        // The oldest slot of a kind for two threads, or none.
        KM_ONCE uint32_t* met(
            uint32_t kind, uint32_t pair, uint32_t to, uint32_t from
        ) const {
            for (uint32_t n = 0; n < boxed_; n++) {
                uint32_t* slot = slot_at(n);
                if (
                    slot[kBoxTo] == to && slot[kBoxFrom] == from &&
                    slot[kBoxPair] == pair && slot[kBoxKind] == kind
                ) {
                    return slot;
                }
            }
            return nullptr;
        }

        // A new slot's words after its head.
        KM_ONCE uint32_t* store(
            uint32_t kind, uint32_t pair, uint32_t to, uint32_t from
        ) {
            if (boxed_ == layout_.slots) {
                fault(layout_.box_site, boxed_);
            }
            uint32_t* slot = slot_at(boxed_++);
            slot[kBoxKind] = kind;
            slot[kBoxPair] = pair;
            slot[kBoxTo] = to;
            slot[kBoxFrom] = from;
            return slot + kBoxHead;
        }

        // Takes a slot out, the later ones moved up: they stay in their order.
        KM_ONCE void remove(uint32_t* slot) {
            boxed_--;
            const uint32_t* end = slot_at(boxed_);
            const uint32_t words = slot_at(1) - slot_at(0);
            for (; slot != end; slot++) {
                *slot = slot[words];
            }
        }

        // The value to the thread that waits in `slot`, when its frame is on this rank.
        template <typename From>
        bool give(uint32_t* slot, const From* value, uint32_t words) {
            if ((slot[kBoxHead] & 0xFFFF) != rank()) {
                return false;
            }
            uint32_t* waiting = frame(slot[kBoxHead + 1]);
            copy(waiting + kFrameHead, value, words);
            waiting[kFrameState] = kFrameReady;
            ready_++;
            remove(slot);
            return true;
        }

        bool may_start(const Starts& starts) const {
            return (
                starts.next < starts.count && (!starts.framed || held_ < layout_.frames)
            );
        }

        // Whether a thread may start, or go on from its frame.
        bool may_go() const {
            return permits_ != 0 && free() >= units_;
        }

        // Units free: the quota less a started thread's own and the token's.
        uint32_t free() const {
            const uint32_t kept = fresh_ + !asked_;
            return messages_.quota() > kept ? messages_.quota() - kept : 0;
        }

        uint32_t want() const {
            if (stalled_) {
                return kWantSend;
            }
            bool waiting = ready_ != 0;
            for (const Starts& starts : starts_) {
                waiting = waiting || may_start(starts);
            }
            return waiting ? kWantStart : kWantNone;
        }

        KM_ONCE void ask_units() {
            if (asked_ || messages_.count() == 1) {
                return;
            }
            const uint32_t lacks = (
                (free() < units_ || stalled_ ? kLacksUnits : 0) |
                (permits_ == 0 && !stalled_ ? kLacksPermits : 0)
            );
            asked_ = true;
            messages_.take(1);
            put_token(after(), rank(), 0, want(), 0, lacks);
        }

        Messages& messages_;
        const ThreadLayout& layout_;
        ThreadMemory memory_;
        uint32_t* frame_ = nullptr;  // the running thread's
        uint32_t held_ = 0;          // frames not free
        uint32_t ready_ = 0;         // frames whose value came
        uint32_t boxed_ = 0;         // slots of the box in use
        bool fresh_ = false;    // the thread in hand started here: no unit taken yet
        bool asked_ = false;    // the token is on its way
        bool stalled_ = false;  // a thread goes round this rank for want of a unit
        uint8_t units_ = 1;     // a thread needs to go on: 1 or 2
        uint32_t permits_ = 0;  // threads that may start here, or go on from a frame
        uint32_t asker_ = 0;    // who gets the answer being made: its rank, its entry
        Starts starts_[kThreadMethods];
    };

    // A run of the threads of `Program` (the generated struct) as one dynamic run, on
    // pack: `messages` its side of it.
    template <typename Program>
    class ThreadsRun {
    public:
        // `args` the RUN command's words: how many threads, their arguments, and in the
        // last one the methods that start, a bit each.
        ThreadsRun(
            Messages& messages, const ThreadMemory& memory, const uint32_t* args
        ) :
            messages_(messages),
            threads_(messages, Program::kLayout, memory),
            args_(args) {
        }

        // Starts what may start now; the rest after a packet.
        void begin() {
            for (uint32_t method = 0; method < Program::kMethods; method++) {
                if (args_[Program::kStarts] >> method & 1u) {
                    threads_.begin(
                        method,
                        args_[0],
                        Program::kUnits[method],
                        Program::kFramed[method]
                    );
                }
            }
            work([&] {
                more();
            });
        }

        void packet(const Packet& packet) {
            work([&] {
                for (uint32_t index = 0; index < packet.count; index++) {
                    const volatile uint32_t* in = packet[index];
                    const uint32_t entry = messages_.handler();
                    if (entry == Program::kBatch) {
                        continue;  // answered with the packet's others, after this
                    }
                    if (entry == Program::kLayout.token) {
                        threads_.token(in);
                    } else if (entry == Program::kLayout.box_value) {
                        threads_.value(in);
                    } else if (entry == Program::kLayout.box_waits) {
                        threads_.waits(in);
                    } else {
                        Program::enter(threads_, entry, in, args_);
                    }
                }
                more();
            });
        }

        // A batch of `questions` begins; its answers one by one; it ends.
        void batch(uint32_t questions) {
            batch_began_ = wall();
            threads_.batched(questions);
        }

        volatile uint32_t* answering(const volatile uint32_t* in) {
            return threads_.answering(in);
        }

        void answered() {
            threads_.answered();
        }

        void batch_end() {
            threads_.worked(batch_began_);
        }

        void close() {
            threads_.close();
        }

    private:
        KM_ONCE void more() {
            threads_.more(
                [&](uint32_t method, uint32_t index) {
                    Program::start(threads_, method, index, args_);
                },
                [&](uint32_t entry, const volatile uint32_t* value) {
                    Program::resume(threads_, entry, value, args_);
                }
            );
        }

        template <typename Body>
        void work(Body body) {
            const uint32_t started = wall();
            if (!failed_ && !faultless(body)) {
                failed_ = true;
                messages_.give_up(
                    kWhereMessagesFault, thread_fault.site, thread_fault.seen
                );
            }
            threads_.worked(started);
        }

        Messages& messages_;
        Threads threads_;
        const uint32_t* args_;
        uint32_t batch_began_ = 0;
        bool failed_ = false;
    };

}  // namespace km

KM_FLOATS_END
