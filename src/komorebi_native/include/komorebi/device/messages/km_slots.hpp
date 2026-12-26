// Messages from L1 to L1: every core has slots for each rank of a run on its card, a
// count byte a sender beside them, and a byte for the slots each receiver gave back.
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
    constexpr uint32_t kSlotsAll = 512;   // a core's slots, shared by a run's ranks
    constexpr uint32_t kSlotsAllLong = 256;  // of messages longer than kSlotsLong bytes
    constexpr uint32_t kSlotsLong = 128;
    // After the slots, of a program with bodies: a line with a byte a stage (1: its
    // body is not read yet), then the stages, which this core's bodies are read from.
    constexpr uint32_t kSlotsStages = 4;
    constexpr uint32_t kSlotsStagesLine = 64;
    // A sender's slots at most: its lines on their way fit a count byte, half its
    // range.
    constexpr uint32_t kSlotsDeep = 128;
    constexpr uint32_t kSlotsGroups = 8;      // a writer's groups on their way, at most
    constexpr uint32_t kSlotsGroupLines = 8;  // of so many lines a group is full
    constexpr uint32_t kSlotsCountWords = 32;  // the count bytes as words
    static_assert(KM_CORES_MAX == 4 * kSlotsCountWords, "a byte a core");

    // The area at `base` in a run of `ranks` ranks here, cores `first` on. Between two
    // runs every slot is free, so the next may share them out otherwise.
    struct SlotsArea {
        uint32_t base, message_bytes, first, ranks;
        uint32_t deep = kSlotsDeep;  // slots a sender, a power of two

        SlotsArea(uint32_t at, uint32_t bytes, uint32_t from, uint32_t count) :
            base(at), message_bytes(bytes), first(from), ranks(count) {
            const uint32_t all = bytes > kSlotsLong ? kSlotsAllLong : kSlotsAll;
            while (deep * ranks > all) {
                deep /= 2;
            }
        }

        // The slot of line `line` (mod 256) of core `sender`.
        uint32_t slot(uint32_t sender, uint32_t line) const {
            return (
                base + kSlotsLines +
                ((sender - first) * deep + (line & (deep - 1))) * message_bytes
            );
        }

        // The bytes of the stages, and stage `stage` of bodies of `bytes` bytes.
        uint32_t stages() const {
            const uint32_t all = message_bytes > kSlotsLong ? kSlotsAllLong : kSlotsAll;
            return base + kSlotsLines + all * message_bytes;
        }

        uint32_t stage(uint32_t stage, uint32_t bytes) const {
            return stages() + kSlotsStagesLine + stage * bytes;
        }

        // The words with the ranks' bytes among the counts: from, and up to.
        uint32_t word() const {
            return first / 4;
        }

        uint32_t word_end() const {
            return (first + ranks + 3) / 4;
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
        // `stop`: the address of the core's stop word.
        SmallWrites(uint32_t words, uint32_t stop) : words_(words), stop_(stop) {
        }

        // 16 bytes to write into; the next write() sends from them.
        volatile tt_l1_ptr uint32_t* line() {
            if (next_ % kSlotsWords == 0) {
                while (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                    invalidate_l1_cache();
                    if (*l1(stop_) != 0) {  // the grid stops: nothing reads them
                        break;
                    }
                }
            }
            return l1(words_ + next_ % kSlotsWords * 16);
        }

        void write(uint64_t to) {
            const uint32_t from = words_ + next_++ % kSlotsWords * 16;
            invalidate_l1_cache();  // a fence: the NoC reads the stored words
            noc_async_write_one_packet(from, to, 16);
        }

        // One byte at `to`, whose address there is `address`; acknowledged, never
        // posted: the receiver looks at its counts only when such a write has landed.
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
        uint32_t words_, stop_, next_ = 0;
    };

    // A reader's slots: the lines that landed, and the slots given back. The counts run
    // over the load's runs (mod 256), kept in the area between two.
    class SlotsIn {
    public:
        SlotsIn(const SlotsArea& area, uint32_t me, uint32_t stop) :
            area_(area),
            me_(me),
            small_(area.base + kSlotsReaderWords, stop),
            word_(area.word()) {
            for (uint32_t word = area_.word(); word < area_.word_end(); word++) {
                given_[word] = l1(area_.base + kSlotsGiven)[word];
            }
            for (
                uint32_t core = 4 * area_.word(); core < 4 * area_.word_end(); core++
            ) {
                freed_[core] = credited_[core] = count(given_, core);
            }
        }

        // Whether a line has landed that take() has not given. The counts are read only
        // when a write has landed in this core since a look that found none.
        bool waiting() {
            if (some_) {
                return true;
            }
            const uint32_t writes = landed();
            if (writes == writes_ && !again_) {
                return false;
            }
            writes_ = writes;
            again_ = false;
            // The counts are loaded once the sum above is made (Wormhole's fence does
            // nothing): a write it does not hold moves the counter, and is seen then.
            asm volatile("" : : "r"(writes) : "memory");
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* counts = l1(area_.base + kSlotsCounts);
            for (
                uint32_t word = area_.word(); !some_ && word < area_.word_end(); word++
            ) {
                some_ = counts[word] != given_[word];
            }
            return some_;
        }

        // The addresses of at most `most` landed lines, and their senders; from the
        // sender the last call stopped at. How many.
        uint32_t take(
            volatile tt_l1_ptr uint32_t* addresses, uint8_t* senders, uint32_t most
        ) {
            volatile tt_l1_ptr uint32_t* counts = l1(area_.base + kSlotsCounts);
            uint32_t taken = 0;
            some_ = false;
            again_ = true;  // it may leave lines behind
            for (uint32_t seen = area_.word(); seen < area_.word_end(); seen++) {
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
                word_ = word_ + 1 < area_.word_end() ? word_ + 1 : area_.word();
            }
            return taken;
        }

        // The body of a line of core `sender`, `bytes` at its `stage`, on its way to
        // `to`.
        template <typename CoreType>
        void read_body(
            const CoreType& core,
            uint32_t sender,
            uint32_t stage,
            uint32_t page_bytes,
            uint32_t to,
            uint32_t bytes
        ) const {
            noc_async_read(
                core.core_noc(sender, area_.stage(stage, page_bytes)), to, bytes
            );
        }

        // That body is here: core `sender`'s stage is free again.
        template <typename CoreType>
        void free_stage(const CoreType& core, uint32_t sender, uint32_t stage) {
            const uint32_t to = area_.stages() + stage;
            small_.byte(core.core_noc(sender, to), to, 0);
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
                    area_.deep / 2
                ) {
                    credit(core, sender);
                }
            }
        }

        // Every slot free here goes back: when nothing else is there to do.
        template <typename CoreType>
        void settle(const CoreType& core) {
            const uint32_t end = area_.first + area_.ranks;
            for (uint32_t sender = area_.first; owed_ != 0 && sender < end; sender++) {
                if (freed_[sender] != credited_[sender]) {
                    credit(core, sender);
                }
            }
        }

        // The run's end: every line was taken and given back.
        void keep() const {
            for (uint32_t word = area_.word(); word < area_.word_end(); word++) {
                l1(area_.base + kSlotsGiven)[word] = given_[word];
            }
            invalidate_l1_cache();
        }

    private:
        // The acknowledged writes whose bytes are here, over both NoCs, this core's own
        // to itself too. A posted write, an atomic or a plain store is not counted.
        static uint32_t landed() {
            return (
                NOC_STATUS_READ_REG(0, NIU_SLV_WR_ACK_SENT) +
                NOC_STATUS_READ_REG(1, NIU_SLV_WR_ACK_SENT)
            );
        }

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
        uint32_t word_, owed_ = 0;
        uint32_t writes_ = 0;               // landed() at the last look at the counts
        bool some_ = false, again_ = true;  // that look found a line; look anyway
    };

    // A writer's lines, in groups: a group's receivers hear of its lines once all of
    // them have landed (its transaction id), while the next groups go out.
    class SlotsOut {
    public:
        SlotsOut(const SlotsArea& area, uint32_t me, uint32_t stop) :
            area_(area), me_(me), small_(area.base + kSlotsWriterWords, stop) {
            for (
                uint32_t core = area_.first; core < area_.first + area_.ranks; core++
            ) {
                sent_[core] = area_.bytes(kSlotsSent)[core];
            }
        }

        // Whether the open group takes a line: the groups before it may all be out.
        bool open() const {
            return head_ - tail_ < kSlotsGroups;
        }

        bool started() const {
            return (group().pages | group().handed) != 0;
        }

        // No group is on its way or open.
        bool empty() const {
            return head_ == tail_ && !started();
        }

        // Outgoing pages not free yet: the caller's next is this many on.
        uint32_t pages() const {
            return pages_;
        }

        // Core `to`'s free slots of this core's (its credits read anew).
        uint32_t room(uint32_t to) const {
            return (
                area_.deep -
                static_cast<uint8_t>(sent_[to] - area_.bytes(kSlotsCredits)[to])
            );
        }

        // A free stage, or kSlotsStages: every body there waits for its reader.
        uint32_t free_stage() const {
            uint32_t stage = 0;
            while (stage < kSlotsStages && area_.bytes(0)[stages() + stage] != 0) {
                stage++;
            }
            return stage;
        }

        // The body at `from` into this core's free stage `stage`, in the open group: a
        // receiver hears of its line once both have landed.
        template <typename CoreType>
        void put_body(
            const CoreType& core,
            uint32_t stage,
            uint32_t page_bytes,
            uint32_t from,
            uint32_t bytes
        ) {
            area_.bytes(0)[stages() + stage] = 1;
            join();
            noc_async_write(
                from, core.core_noc(me_, area_.stage(stage, page_bytes)), bytes
            );
        }

        // The lines `places` from `base` on, `bodies` with a body put before, into core
        // `to`'s next `count` slots; `handed`: how many of them another card sent.
        template <typename CoreType>
        void lines(
            const CoreType& core,
            uint32_t to,
            uint32_t base,
            const uint8_t* places,
            uint32_t count,
            uint32_t bodies = 0,
            uint32_t handed = 0
        ) {
            id(1 + head_ % kSlotsGroups);
            for (uint32_t line = 0; line < count;) {
                const uint32_t end = area_.deep - (sent_[to] & (area_.deep - 1));
                const uint32_t most = count - line < end ? count - line : end;
                uint32_t chunk = 1;
                while (chunk < most && places[line + chunk] == places[line] + chunk) {
                    chunk++;
                }
                noc_async_write(
                    base + places[line] * area_.message_bytes,
                    core.core_noc(to, area_.slot(me_, sent_[to])),
                    chunk * area_.message_bytes
                );
                sent_[to] += chunk;
                line += chunk;
            }
            Group& open = group();
            open.to[open.receivers] = to;
            open.count[open.receivers++] = sent_[to];
            open.lines += count;
            took(bodies, handed);
            if (open.lines >= kSlotsGroupLines) {
                close();
            }
        }

        // `count` outgoing pages, the first this turn's, written since join() for the
        // other card.
        void crossed(uint32_t count) {
            Group& open = group();
            open.crossed += count;
            open.lines += count;
            page();
            if (open.lines >= kSlotsGroupLines) {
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
            uint32_t bodies,
            uint32_t handed = 0
        ) {
            Group& open = group();
            open.source = source;
            open.commit = to;
            open.mark = mark;
            open.bell = bell;
            open.queued = lines;
            took(bodies, handed);
            close();
        }

        // A page whose message has gone otherwise; `bodies` that left with it.
        void page(uint32_t bodies = 0) {
            group().pages++;
            group().bodies += bodies;
            pages_++;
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

        // Tells the receivers of every group that has landed, oldest first; done(free
        // pages, bodies, lines that crossed, lines handed on).
        template <typename CoreType, typename Done>
        void settle(const CoreType& core, Done done) {
            while (tail_ != head_ && landed(1 + tail_ % kSlotsGroups)) {
                const Group& group = groups_[tail_ % kSlotsGroups];
                const uint32_t to = area_.base + kSlotsCounts + me_;
                const bool was_open = id_ != 0;
                id(0);
                for (uint32_t told = 0; told < group.receivers; told++) {
                    small_.byte(
                        core.core_noc(group.to[told], to), to, group.count[told]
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
                done(group.pages, group.bodies, group.crossed, group.handed);
                const bool full = !open();
                tail_++;
                if (full) {
                    this->group() = {};
                }
            }
        }

        // The run's end: every group has landed and been told.
        void keep() const {
            for (
                uint32_t core = area_.first; core < area_.first + area_.ranks; core++
            ) {
                area_.bytes(kSlotsSent)[core] = sent_[core];
            }
            invalidate_l1_cache();
        }

    private:
        struct Group {
            uint8_t pages = 0, lines = 0, receivers = 0, queued = 0, bodies = 0;
            uint8_t crossed = 0, handed = 0;  // lines put for, and come from, a card
            uint8_t to[kSlotsGroupLines] = {}, count[kSlotsGroupLines] = {};
            uint32_t source = 0, mark = 0;
            uint64_t commit = 0, bell = 0;
        };

        // What a group's lines are: this turn's page, or lines handed on.
        void took(uint32_t bodies, uint32_t handed) {
            if (handed != 0) {
                group().handed += handed;
            } else {
                page(bodies);
            }
        }

        uint32_t stages() const {  // from the area's base
            return area_.stages() - area_.base;
        }

        Group& group() {
            return groups_[head_ % kSlotsGroups];
        }

        const Group& group() const {
            return groups_[head_ % kSlotsGroups];
        }

        // A group: a few lines and bodies, then a packet of lines and a body: under 64
        // writes of the 255 that its id's counter holds (hazards.md).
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
