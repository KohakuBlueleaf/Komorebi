// Messages from L1 to L1: every core has slots for each core of its card, a count byte
// a sender beside them, and a byte for the slots each receiver has given back.
#pragma once

#include <stdint.h>

#include "../core/km_core.hpp"

namespace km {

    // A core's area: byte offsets in it, the same on every core.
    constexpr uint32_t kSlotsCounts = 0;     // byte s: lines core s has written here
    constexpr uint32_t kSlotsCredits = 128;  // byte r: slots core r has given back
    constexpr uint32_t kSlotsGiven = 256;  // the reader's: lines taken, a byte a sender
    constexpr uint32_t kSlotsSent = 384;   // the writer's: lines written, a receiver
    constexpr uint32_t kSlotsReaderWords = 512;   // what a small write leaves from
    constexpr uint32_t kSlotsWriterWords = 1536;  // the same, the writer's
    constexpr uint32_t kSlotsLines = 2560;        // the slots, sender by sender
    constexpr uint32_t kSlotsWords = 64;  // small writes of 16 bytes, one after another
    constexpr uint32_t kSlotsDeep = 4;    // slots a sender
    constexpr uint32_t kSlotsDeepLong = 2;  // of messages longer than kSlotsLong bytes
    constexpr uint32_t kSlotsLong = 128;
    constexpr uint32_t kSlotsGroups = 8;      // a writer's groups on their way, at most
    constexpr uint32_t kSlotsGroupLines = 8;  // the lines of one, at most
    constexpr uint32_t kSlotsCountWords = 32;  // the count bytes as words
    static_assert(KM_CORES_MAX == 4 * kSlotsCountWords, "a byte a core");

    struct SlotsArea {
        uint32_t base, message_bytes;

        uint32_t deep() const {
            return message_bytes > kSlotsLong ? kSlotsDeepLong : kSlotsDeep;
        }

        // The slot of line `line` (mod 256) of core `sender`.
        uint32_t slot(uint32_t sender, uint32_t line) const {
            return (
                base + kSlotsLines +
                (sender * deep() + (line & (deep() - 1))) * message_bytes
            );
        }

        volatile tt_l1_ptr uint8_t* bytes(uint32_t offset) const {
            return reinterpret_cast<volatile tt_l1_ptr uint8_t*>(l1(base + offset));
        }
    };

#if !defined(COMPILE_FOR_TRISC)
    // One mover's small writes: each leaves from a line of its own, so the caller goes
    // on; a line is used again once every write before has left.
    class SmallWrites {
    public:
        explicit SmallWrites(uint32_t words) : words_(words) {
        }

        // 16 bytes to write into; the next write() sends from them.
        volatile tt_l1_ptr uint32_t* line() {
            if (next_ % kSlotsWords == 0) {
                while (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                    ;
                }
            }
            return l1(words_ + next_ % kSlotsWords * 16);
        }

        void write(uint64_t to) {
            const uint32_t from = words_ + next_++ % kSlotsWords * 16;
            invalidate_l1_cache();  // a fence: the NoC reads the stored words
            noc_async_write_one_packet(from, to, 16);
        }

        // One byte at `to`, whose address there is `address`.
        void byte(uint64_t to, uint32_t address, uint32_t value) {
            const uint32_t at = address & 15;  // the NoC keeps a byte's place in 16
            volatile tt_l1_ptr uint8_t*
                bytes = (reinterpret_cast<volatile tt_l1_ptr uint8_t*>(line()));
            bytes[at] = value;
            const uint32_t from = words_ + next_++ % kSlotsWords * 16 + at;
            invalidate_l1_cache();
            noc_async_write_one_packet(from, to, 1);
        }

    private:
        uint32_t words_, next_ = 0;
    };

    // A reader's slots: the lines that landed, and the slots given back. The counts run
    // over the load's runs (mod 256), kept in the area between two.
    class SlotsIn {
    public:
        SlotsIn(const SlotsArea& area, uint32_t me) :
            area_(area), me_(me), small_(area.base + kSlotsReaderWords) {
            for (uint32_t word = 0; word < kSlotsCountWords; word++) {
                given_[word] = l1(area_.base + kSlotsGiven)[word];
            }
            for (uint32_t core = 0; core < KM_CORES_MAX; core++) {
                freed_[core] = credited_[core] = count(given_, core);
            }
        }

        // Whether a line has landed that take() has not given.
        bool waiting() const {
            volatile tt_l1_ptr uint32_t* counts = l1(area_.base + kSlotsCounts);
            for (uint32_t word = 0; word < kSlotsCountWords; word++) {
                if (counts[word] != given_[word]) {
                    return true;
                }
            }
            return false;
        }

        // The addresses of at most `most` landed lines, and their senders; from the
        // sender the last call stopped at. How many.
        uint32_t take(
            volatile tt_l1_ptr uint32_t* addresses, uint8_t* senders, uint32_t most
        ) {
            volatile tt_l1_ptr uint32_t* counts = l1(area_.base + kSlotsCounts);
            uint32_t taken = 0;
            for (uint32_t seen = 0; seen < kSlotsCountWords; seen++) {
                const uint32_t now = counts[word_];
                uint32_t given = given_[word_];
                for (uint32_t shift = 0; now != given && shift < 32; shift += 8) {
                    const uint32_t sender = 4 * word_ + shift / 8;
                    uint32_t line = given >> shift & 0xFF;
                    uint32_t landed = ((now >> shift) - line) & 0xFF;
                    given &= ~(0xFFu << shift);
                    for (; landed != 0 && taken < most; landed--) {
                        addresses[taken] = area_.slot(sender, line);
                        senders[taken++] = sender;
                        line = (line + 1) & 0xFF;
                    }
                    given |= line << shift;
                }
                given_[word_] = given;
                if (taken == most) {
                    break;  // this word's others are the next call's first
                }
                word_ = word_ + 1 < kSlotsCountWords ? word_ + 1 : 0;
            }
            return taken;
        }

        // Compute has left these lines: their slots go back, half a sender's at a time.
        template <typename CoreType>
        void release(const CoreType& core, const uint8_t* senders, uint32_t count) {
            for (uint32_t index = 0; index < count; index++) {
                const uint32_t sender = senders[index];
                freed_[sender]++;
                owed_++;
                if (
                    static_cast<uint8_t>(freed_[sender] - credited_[sender]) >=
                    area_.deep() / 2
                ) {
                    credit(core, sender);
                }
            }
        }

        // Every slot free here goes back: when nothing else is there to do.
        template <typename CoreType>
        void settle(const CoreType& core) {
            for (uint32_t sender = 0; owed_ != 0 && sender < KM_CORES_MAX; sender++) {
                if (freed_[sender] != credited_[sender]) {
                    credit(core, sender);
                }
            }
        }

        // The run's end: every line was taken and given back.
        void keep() const {
            for (uint32_t word = 0; word < kSlotsCountWords; word++) {
                l1(area_.base + kSlotsGiven)[word] = given_[word];
            }
            invalidate_l1_cache();
        }

    private:
        static uint32_t count(const uint32_t* counts, uint32_t core) {
            return counts[core / 4] >> core % 4 * 8 & 0xFF;
        }

        template <typename CoreType>
        void credit(const CoreType& core, uint32_t sender) {
            owed_ -= static_cast<uint8_t>(freed_[sender] - credited_[sender]);
            credited_[sender] = freed_[sender];
            const uint32_t to = area_.base + kSlotsCredits + me_;
            small_.byte(core.core_noc(sender, to), to, freed_[sender]);
        }

        SlotsArea area_;
        uint32_t me_;
        SmallWrites small_;
        uint32_t given_[kSlotsCountWords];  // a byte a sender: the lines take() gave
        uint8_t freed_[KM_CORES_MAX], credited_[KM_CORES_MAX];
        uint32_t word_ = 0, owed_ = 0;
    };

    // A writer's lines, in groups: a group's receivers hear of its lines once all of
    // them have landed (its transaction id), while the next groups go out.
    class SlotsOut {
    public:
        SlotsOut(const SlotsArea& area, uint32_t me) :
            area_(area), me_(me), small_(area.base + kSlotsWriterWords) {
            for (uint32_t core = 0; core < KM_CORES_MAX; core++) {
                sent_[core] = area_.bytes(kSlotsSent)[core];
            }
        }

        // Whether the open group takes a line: the groups before it may all be out.
        bool open() const {
            return head_ - tail_ < kSlotsGroups;
        }

        bool started() const {
            return group().pages != 0;
        }

        // No group is on its way or open.
        bool empty() const {
            return head_ == tail_ && !started();
        }

        // Outgoing pages not free yet: the caller's next is this many on.
        uint32_t pages() const {
            return pages_;
        }

        // Whether core `to` has a free slot of this core's (its credits read anew).
        bool room(uint32_t to) const {
            return (
                static_cast<uint8_t>(sent_[to] - area_.bytes(kSlotsCredits)[to]) <
                area_.deep()
            );
        }

        // The outgoing page at `source` into core `to`'s next slot.
        template <typename CoreType>
        void line(const CoreType& core, uint32_t to, uint32_t source) {
            id(1 + head_ % kSlotsGroups);
            noc_async_write_one_packet(
                source,
                core.core_noc(to, area_.slot(me_, sent_[to])),
                area_.message_bytes
            );
            Group& open = group();
            open.to[open.lines] = to;
            open.count[open.lines] = ++sent_[to];
            open.lines++;
            page();
            if (open.lines == kSlotsGroupLines) {
                close();
            }
        }

        // Writes that follow count as the open group's.
        void join() {
            id(1 + head_ % kSlotsGroups);
        }

        // Writes that follow are no group's.
        void leave() {
            id(0);
        }

        // Ends the open group with `lines` queue lines from `source` on: once landed,
        // the first's 16 bytes go to `to` with `mark`, and `bell` has `lines` added.
        void commit(
            uint32_t source,
            uint64_t to,
            uint32_t mark,
            uint64_t bell,
            uint32_t lines,
            uint32_t bodies
        ) {
            Group& open = group();
            open.source = source;
            open.commit = to;
            open.mark = mark;
            open.bell = bell;
            open.queued = lines;
            page(bodies, lines);
            close();
        }

        // Pages whose messages have gone otherwise; `bodies` that left with them.
        void page(uint32_t bodies = 0, uint32_t pages = 1) {
            group().pages += pages;
            group().bodies += bodies;
            pages_ += pages;
        }

        void close() {
            if (started()) {
                id(0);
                head_++;
                if (open()) {
                    group() = {};
                }
            }
        }

        // Tells the receivers of every group that has landed, oldest first. `done` gets
        // the pages (messages) and bodies that are free.
        template <typename CoreType, typename Done>
        void settle(const CoreType& core, Done done) {
            while (tail_ != head_ && landed(1 + tail_ % kSlotsGroups)) {
                const Group& group = groups_[tail_ % kSlotsGroups];
                const uint32_t to = area_.base + kSlotsCounts + me_;
                const bool was_open = id_ != 0;
                id(0);
                for (uint32_t line = 0; line < group.lines; line++) {
                    small_.byte(
                        core.core_noc(group.to[line], to), to, group.count[line]
                    );
                }
                if (group.commit != 0) {
                    volatile tt_l1_ptr uint32_t* words = small_.line();
                    volatile tt_l1_ptr uint32_t* first = l1(group.source);
                    words[0] = (first[0] & 0xFFFF0000) | group.mark;
                    for (uint32_t word = 1; word < 4; word++) {
                        words[word] = first[word];
                    }
                    small_.write(group.commit);
                    if (group.bell != 0) {
                        noc_semaphore_inc<true>(group.bell, group.queued);
                    }
                }
                if (was_open) {
                    join();
                }
                pages_ -= group.pages;
                done(group.pages, group.bodies);
                const bool full = !open();
                tail_++;
                if (full) {
                    this->group() = {};
                }
            }
        }

        // The run's end: every group has landed and been told.
        void keep() const {
            for (uint32_t core = 0; core < KM_CORES_MAX; core++) {
                area_.bytes(kSlotsSent)[core] = sent_[core];
            }
            invalidate_l1_cache();
        }

    private:
        struct Group {
            uint8_t pages = 0, lines = 0, queued = 0, bodies = 0;
            uint8_t to[kSlotsGroupLines] = {}, count[kSlotsGroupLines] = {};
            uint32_t source = 0, mark = 0;
            uint64_t commit = 0, bell = 0;
        };

        Group& group() {
            return groups_[head_ % kSlotsGroups];
        }

        const Group& group() const {
            return groups_[head_ % kSlotsGroups];
        }

        void id(uint32_t next) {
            if (next != id_) {
                id_ = next;
                noc_async_write_set_trid(next);
            }
        }

        // Nothing of transaction id `number` is on its way, nor waits to leave.
        static bool landed(uint32_t number) {
            return (
                noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
                ncrisc_noc_nonposted_write_with_transaction_id_flushed(
                    noc_index, number
                )
            );
        }

        SlotsArea area_;
        uint32_t me_;
        SmallWrites small_;
        uint8_t sent_[KM_CORES_MAX];
        Group groups_[kSlotsGroups];
        uint32_t head_ = 0, tail_ = 0;  // the open group; the oldest not settled
        uint32_t pages_ = 0, id_ = 0;
    };
#endif

}  // namespace km
