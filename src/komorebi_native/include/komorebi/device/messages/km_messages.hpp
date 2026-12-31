// Routed messages: a message moves into a slot in another core's L1, or without a free
// one to its queue in DRAM; the generic reader and writer, and compute's calls.
#pragma once

#include <stdint.h>

#include "../core/km_core.hpp"
#include "../core/km_command.hpp"
#include "km_slots.hpp"

#if defined(KM_MESSAGE_PARTS)
#include "../overlays/km_overlay_core.hpp"
#elif defined(KM_MESSAGE_HANDLERS)
#error "the runtime's messages kernels of handlers as parts define KM_MESSAGE_PARTS"
#endif

namespace km {

    // Arguments of a dynamic program: reader and writer program arguments 0 to
    // kMessagesArgs - 1 (the program's own follow), compute program arguments 0 and 1.
    struct MessagesArgs {
        uint32_t handler;  // the dynamic handlers, one per byte (KM_IS_DYNAMIC)
        uint32_t
            queue;  // DRAM address of the queues, kMessagesPageMessages messages a page
        uint32_t
            cap;  // messages per queue: a power of two, at least kMessagesPageMessages
        uint32_t message_bytes;  // a multiple of 64, at most kMessagesMessageMax
        uint32_t lines;     // status lines at the submitter: core me at lines + 16 me
        uint32_t idle;      // cycles the idle condition holds before a line says so
        uint32_t slots;     // L1 address of each core's slots (km_slots.hpp)
        uint32_t counters;  // K: the group's last K cores are counter tiles
        uint32_t body;  // DRAM address of the bodies: a page of body_bytes a position
        uint32_t body_bytes;  // the most bytes of a body; 0: the program has none
        uint32_t
            x280;  // X280 ranks after the group's cores (0: none), KM_X280_RANK_CORE
        uint32_t x280_queue;  // bank address of X280 rank 0's queue, cap messages each
        uint32_t x280_bank;   // that bank's DRAM tile, x | y << 16
        uint32_t x280_tile;   // the X280 ranks' cluster: its tile, x | y << 16
        uint32_t x280_credits;  // LIM address there of core 0's credit line (c: + 16 c)
        uint32_t inbox;   // L1 address of this core's inbox, kMessagesInbox messages
        uint32_t direct;  // L1 address of this core's direct area (0: no direct pairs)
        uint32_t stamps;  // L1 address of this core's stamps (0: none)
    };

    constexpr uint32_t kMessagesArgs = sizeof(MessagesArgs) / 4;
    constexpr uint32_t kMessagesCArgMessage = 0;  // compute: message bytes, body bytes
                                                  // above kMessagesCArgBodyShift
    constexpr uint32_t kMessagesCArgBodyShift = 16;
    constexpr uint32_t kMessagesCArgMaxLive = 1;  // compute: max_live, the run's ranks'
                                                  // sends (quota: an equal share)
    constexpr uint32_t kMessagesCArgCounters = 2;  // compute: K, as MessagesArgs::counters
    constexpr uint32_t kMessagesCArgX280 = 3;  // compute: X280 ranks, as MessagesArgs::x280
    constexpr uint32_t kMessagesCArgDirect = 4;  // compute: as MessagesArgs::direct
    constexpr uint32_t kMessagesCArgs = 5;

    // Buffers: packets reader -> compute, outgoing messages compute -> writer, fetches.
    constexpr uint32_t kCbMessagesIn = 26;
    constexpr uint32_t kCbMessagesOut = 27;
    constexpr uint32_t kCbMessagesFetch = 28;
    constexpr uint32_t kMessagesPacket = 32;      // messages of a packet, at most
    constexpr uint32_t kMessagesPackets = 2;      // packets compute has, at most
    constexpr uint32_t kMessagesOutPages = 128;   // outgoing messages, at most
    constexpr uint32_t kMessagesOutBytes = 8192;  // of them, but 64 messages at least
    constexpr uint32_t kMessagesLooks = 8;  // looks for a message a look for the end
    constexpr uint32_t kMessagesOutNone = 0xFF;  // no page of them
    constexpr uint32_t kMessagesPageMessages = 32;  // messages of a DRAM page of a queue
    // A packet: its header (word 0 the count), the L1 address of each message, then
    // room for those that do not lie in L1 already (a DRAM read lands 64-byte aligned).
    constexpr uint32_t kMessagesHeader = 64;
    constexpr uint32_t kMessagesAddresses = kMessagesHeader;
    constexpr uint32_t kMessagesLines = 192;
    static_assert(kMessagesAddresses + 4 * kMessagesPacket <= kMessagesLines, "words");
    constexpr uint32_t kMessagesMessageMax = 256;  // bytes
    // A core's inbox: the X280 ranks' messages to it, in L1; its reader credits them
    // back every kMessagesInbox / kMessagesCredit messages.
    constexpr uint32_t kMessagesInbox = 32;
    constexpr uint32_t kMessagesCredit = 4;
    static_assert((kMessagesInbox & (kMessagesInbox - 1)) == 0, "an inbox of 2^n");
    constexpr uint32_t kMessagesEnd = 0xFFFFFFFF;  // packet n / outgoing dest: the run ended
    constexpr uint32_t kMessagesWaiting = 1u << 31;  // idle word bit (compute, writer)

    // Idle words (KM_MESSAGES_FLAGS): word 0 the run, word 1 the state.
    constexpr uint32_t kMessagesFlagReader = 0x00;
    constexpr uint32_t kMessagesFlagCompute = 0x10;  // waiting in next() | messages pushed
    constexpr uint32_t kMessagesFlagWriter = 0x20;  // nothing on its way | messages taken

    // Positions per core and load; positions never restart. Word 0 of a message: its
    // lap mark (low 16 bits), its handler and its program (0 for now) above it.
    constexpr uint32_t kMessagesPositionMax = 1u << 30;
    constexpr uint32_t kMessagesMarkMask = 0xFFFF;
    constexpr uint32_t kMessagesHandlerShift = 16;
    constexpr uint32_t kMessagesProgramShift = 24;
    constexpr uint32_t kMessagesLaps = 0xFFFF;  // marks 1 to 65535; 0 is empty
    // The word compute hands the writer: the destination rank (16 bits, flat over the
    // islands), the handler above it.
    constexpr uint32_t kMessagesOutHandlerShift = 16;
    constexpr uint32_t kMessagesOutDestination = 0xFFFF;
    constexpr uint32_t kMessagesOutTo = 0x8000FFFF;  // and what kind of line it is
    // A message for a rank of another island: this bit above its flat rank.
    constexpr uint32_t kMessagesAway = 1u << 31;

    // A body beside a message (MessagesArgs::body_bytes > 0): word 1 of the message is
    // its body's bytes (0: none); a packet holds at most kMessagesBodyPacket messages.
    constexpr uint32_t kMessagesBodyMax = 4096;
    constexpr uint32_t kMessagesBodyPacket = 4;
// Whether the program has bodies (Dynamic's body_bytes=): without, no code for stages.
#if defined(KM_MESSAGES_BODIES)
#define KM_MBODIES() true
#else
#define KM_MBODIES() false
#endif
// The messages of a packet of a program with bodies (Dynamic's body_packet=).
#if defined(KM_MESSAGES_BODY_PACKET)
#define KM_MBODY_PACKET()       \
    uint32_t {                  \
        KM_MESSAGES_BODY_PACKET \
    }
#else
#define KM_MBODY_PACKET() kMessagesBodyPacket
#endif
// Whether a packet waits to be full while compute works (Dynamic's full_packets=).
#if defined(KM_MESSAGES_FULL)
#define KM_MFULL() true
#else
#define KM_MFULL() false
#endif
    constexpr uint32_t kMessagesBodyWord = 1;
    // Word 1 of an outgoing message: the bytes, the body's L1 address / 64 above.
    constexpr uint32_t kMessagesOutBodyShift = 16;
    constexpr uint32_t kMessagesOutBodyBytes = 0xFFFF;
    // Word 1 of a line in a slot: the bytes, its body's stage at the sender above.
    constexpr uint32_t kMessagesFlagBodies = 2;  // writer's flag word: bodies written

    // Stamps (KM_MESSAGES_STAMPS): words of a core's area, wall-clock cycles summed and
    // counts over the load's runs. Writer first, then reader.
    constexpr uint32_t kMessagesStampWords = 32;
    constexpr uint32_t kStampTaken = 0;     // lines taken from compute
    constexpr uint32_t kStampQueued = 1;    // of them: no free slot, to a queue in DRAM
    constexpr uint32_t kStampReserve = 2;   // cycles of their reservations' round trips
    constexpr uint32_t kStampOutEmpty = 3;  // cycles with no outgoing line
    constexpr uint32_t kStampPackets = 16;  // reader: packets pushed
    constexpr uint32_t kStampMessages = 17;  // reader: their messages
    constexpr uint32_t kStampQueue = 18;     // reader: of them, read from the queue
    constexpr uint32_t kStampRead = 19;      // reader: cycles of those lines' NoC reads
    constexpr uint32_t kStampGaps = 20;      // reader: reads with no valid mark at head

    // A core's direct messages (Program.dynamic(direct=)): an L1 area the host writes;
    // its header words are byte offsets in it (program.direct_layout).
    constexpr uint32_t kDirectHeader = 48;
    constexpr uint32_t kDirectReceivers = 0;  // header word: declared receivers
    constexpr uint32_t kDirectSenders = 1;    // header word: declared senders
    constexpr uint32_t kDirectOut = 2;  // a word a receiver: rank | its slot there / 16
    constexpr uint32_t kDirectIn = 3;   // a word a sender: rank | its credit line / 16
    constexpr uint32_t kDirectCredit = 4;   // 16 B a receiver: word 0, lines it took
    constexpr uint32_t kDirectSent = 5;     // a word a receiver: pack's lines to it
    constexpr uint32_t kDirectWritten = 6;  // a word a receiver: the writer's
    constexpr uint32_t kDirectTaken = 7;  // 16 B a sender: word 0, lines this reader took
    constexpr uint32_t kDirectSlots = 8;  // message_bytes a sender, in kDirectIn's order
    constexpr uint32_t kDirectRank = 0xFFFF;
    constexpr uint32_t kDirectFarShift = 16;  // an entry's offset at the far core / 16
    constexpr uint32_t kDirectNone = 0xFFFFFFFF;
    // The word compute hands the writer for a direct line: the receiver's entry, the
    // handler above it.
    constexpr uint32_t kMessagesOutDirect = 1u << 31;
    constexpr uint32_t kMessagesOutEntry = 0xFFFF;

    // A core's direct area at L1 address `base` (0: none).
    struct DirectArea {
        uint32_t base;

        uint32_t word(uint32_t header) const {
            return l1(base)[header];
        }

        uint32_t receivers() const {
            return base == 0 ? 0 : word(kDirectReceivers);
        }

        uint32_t senders() const {
            return base == 0 ? 0 : word(kDirectSenders);
        }

        // Word `index` of the array at header word `header`.
        volatile tt_l1_ptr uint32_t* at(uint32_t header, uint32_t index = 0) const {
            return l1(base + word(header)) + index;
        }

        // The entry of declared receiver `rank`, or kDirectNone (a linear search).
        uint32_t find(uint32_t rank) const {
            const uint32_t count = receivers();
            volatile tt_l1_ptr uint32_t* out = count != 0 ? at(kDirectOut) : nullptr;
            for (uint32_t entry = 0; entry < count; entry++) {
                if ((out[entry] & kDirectRank) == rank) {
                    return entry;
                }
            }
            return kDirectNone;
        }

        // Sender `sender`'s slot (message_bytes) and this reader's taken line for it.
        uint32_t slot(uint32_t sender, uint32_t message_bytes) const {
            return base + word(kDirectSlots) + sender * message_bytes;
        }

        uint32_t taken(uint32_t sender) const {
            return base + word(kDirectTaken) + 16 * sender;
        }
    };

    // The area of the pages compute asks for (km_fetch.hpp), a buffer. Its first lines,
    // each one CPU's: {the run, a count}.
    constexpr uint32_t kFetchAsked = 0;   // pack: requests written
    constexpr uint32_t kFetchFreed = 16;  // unpack: requests whose packet is done
    constexpr uint32_t kFetchTaken = 32;  // reader: the waiting form's requests landed
    constexpr uint32_t kFetchNow = 48;    // pack: the waiting form's requests
    constexpr uint32_t kFetchNowRead = 64;  // pack: the waiting form's request
    constexpr uint32_t kFetchRecords = 128;             // then a ring of FetchPages, a request each
    constexpr uint32_t kFetchHead = 16;  // the bytes of one
    // Its requests: 64 messages, each with the one it came by and the one it asks for.
    // After them their messages, which compute reads where they lie.
    constexpr uint32_t kFetchRecordCount = 128;
    // Transaction ids: 1 to kFetchIds the requests', then the waiting form's and the
    // reader's other reads' (id 0 is every other request's of the core, never empty).
    constexpr uint32_t kFetchIds = 13;
    constexpr uint32_t kFetchNowId = 14;
    constexpr uint32_t kFetchOwnId = 15;
    constexpr uint32_t kFetchPagesMost = 64;  // pages of one request
    // Requests a core has open at once. With more, on a full grid, some cores' reads
    // wait far longer than others' and the run waits for those cores.
    constexpr uint32_t kFetchOpen = 4;
    constexpr uint32_t kFetchSlotsMost = 32;     // KM_MESSAGES_FETCH
    constexpr uint32_t kFetchBytesMost = 16384;  // KM_MESSAGES_FETCH_BYTES
    // Header word: slot 0's address, 0: no pages.
    constexpr uint32_t kMessagesPages = 3;
    // Why a fetch gave up: kWhereMessagesFetch's word seen, its position a page.
    constexpr uint32_t kFetchSize = 1;   // its bytes: not 64s, or more than a slot
    constexpr uint32_t kFetchRange = 2;  // past its tensor's end
    constexpr uint32_t kFetchFar = 3;    // a page another island holds
    constexpr uint32_t kFetchLate = 4;   // not landed in time (position: the request)
    constexpr uint32_t kFetchMany = 5;   // a second fetch for one message, or a seed's

    // The place in the area of request `request`'s message, and of the page slots.
    inline uint32_t fetch_message_at(uint32_t request, uint32_t message_bytes) {
        return (
            kFetchRecords + kFetchRecordCount * kFetchHead +
            request % kFetchRecordCount * message_bytes
        );
    }

    inline uint32_t fetch_pages_at(uint32_t message_bytes) {
        return (
            kFetchRecords + kFetchRecordCount * kFetchHead +
            kFetchRecordCount * message_bytes
        );
    }

    // What a fetch reads: `count` pages of `bytes` from page `first` of tensor
    // `tensor` (its reference word), side by side in one slot.
    struct FetchPages {
        uint32_t tensor, bytes, first, count = 1;
    };

    // The DRAM page of the body at queue position `position` of core `core`.
    inline uint32_t messages_body_page(
        uint32_t core, uint32_t position, uint32_t capacity
    ) {
        return core * capacity + (position & (capacity - 1));
    }

    // A body's bytes as DRAM moves them: whole 64-byte lines.
    inline uint32_t messages_body_lines(uint32_t bytes) {
        return (bytes + 63) & ~63u;
    }

    // The mark of `position` in a queue of 2^shift messages: its lap, 1 to 65535 and
    // round again. A slot holds 0, the previous lap's mark or its own: never confused.
    inline uint32_t messages_mark(uint32_t position, uint32_t shift) {
        const uint32_t lap = position >> shift;
        uint32_t folded = (lap & 0xFFFF) + (lap >> 16);  // lap mod 65535, one fold
        folded = folded >= kMessagesLaps ? folded - kMessagesLaps : folded;
        return folded + 1;
    }

    // The marks of `count` messages (at most a queue) from `position` on, worked out
    // once: the first's lap mark, and the next lap's if the run passes the queue's end.
    struct MessageMarks {
        uint32_t before, after, left;

        MessageMarks(uint32_t position, uint32_t shift, uint32_t count) :
            before(messages_mark(position, shift)),
            after(before),
            left((1u << shift) - (position & ((1u << shift) - 1))) {
            if (left < count) {
                after = messages_mark(position + left, shift);
            }
        }

        uint32_t operator()(uint32_t index) const {
            return index < left ? before : after;
        }
    };

    // Word 0 of the message at `address` as two halves (little endian): the mark, then
    // the handler and program. Each is stored alone, with no read of the other.
    inline volatile tt_l1_ptr uint16_t* message_mark_half(uint32_t address) {
        return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(l1(address));
    }

    inline volatile tt_l1_ptr uint16_t* message_handler_half(uint32_t address) {
        return message_mark_half(address) + 1;
    }

    // The handler in a message's word 0.
    inline uint32_t messages_handler(uint32_t word) {
        return word >> kMessagesHandlerShift & 0xFF;
    }

    // Handlers as overlay parts (km_message): a RUN names one of the first four. The
    // packet header's groups by handler: their count, each one's end, the messages.
    constexpr uint32_t kMessagesHandlersMax = 16;
    constexpr uint32_t kMessagesGroups = 2;      // header word: groups in the packet
    constexpr uint32_t kMessagesGroupEnds = 16;  // header byte: a byte per group
    constexpr uint32_t kMessagesOrder = 32;      // header byte: a byte per message
    static_assert(
        kMessagesGroupEnds + kMessagesHandlersMax <= kMessagesOrder &&
            kMessagesOrder + kMessagesPacket <= kMessagesHeader,
        "a packet's groups fit its header"
    );

#if defined(KM_MESSAGE_HANDLERS)
    // The overlay of the handler of a message with word 0 `word`: 1 + the handler's
    // place in the program's list (KM_MESSAGE_HANDLERS, from the host); 0: none.
    inline uint32_t message_overlay(uint32_t word) {
        static const uint8_t handlers[] = {KM_MESSAGE_HANDLERS};
        static_assert(sizeof(handlers) <= kMessagesHandlersMax, "too many handlers");
        if (word >> kMessagesProgramShift != 0) {
            return 0;  // another program's
        }
        const uint32_t handler = messages_handler(word);
        for (uint32_t index = 0; index < sizeof(handlers); index++) {
            if (handlers[index] == handler) {
                return index + 1;
            }
        }
        return 0;
    }

    // The reader's message_overlay(): a handler the program's list does not have is
    // overlay n when the live run added it as dynamic handler n (kOverlayMessages).
    inline uint32_t message_number(uint32_t control, uint32_t word) {
        const uint32_t listed = message_overlay(word);
        if (listed != 0 || word >> kMessagesProgramShift != 0) {
            return listed;
        }
        const uint32_t handler = messages_handler(word);
        const uint32_t added = overlay_area(control)[kOverlayMessages / 4];
        return (
            handler <= kMessagesHandlersMax && (added >> handler & 1u) != 0
                ? handler
                : 0
        );
    }
#endif

    // Queue position `position` of core `core`: DRAM page and byte offset in it.
    inline uint32_t messages_page(uint32_t core, uint32_t position, uint32_t capacity) {
        return (
            core * (capacity / kMessagesPageMessages) +
            (position & (capacity - 1)) / kMessagesPageMessages
        );
    }

    // A run's cores: the group's cores before its last `counter_tiles` (counter tiles:
    // a tile that submits atomics can lose an answer; they submit none).
    inline uint32_t messages_ranks(
        const km_command_t& command, uint32_t counter_tiles
    ) {
        return count(command) > counter_tiles ? count(command) - counter_tiles : 0;
    }

    // The counter tile that holds the tail of flat rank `rank`, as this island's core
    // (`island_first`: the island's first rank, held by its core `island_base`).
    inline uint32_t messages_counter(
        const km_command_t& command,
        uint32_t counter_tiles,
        uint32_t rank,
        uint32_t island_first,
        uint32_t island_base
    ) {
        return (
            island_base + first(command) - island_first +
            messages_ranks(command, counter_tiles) +
            (rank - first(command)) % counter_tiles
        );
    }

    // A run's message ranks over the islands its group spans: each island's part gives
    // its cores but its last K, its counter tiles. One island: messages_ranks above.
    class MessageRanks {
    public:
        static constexpr uint32_t kNone = 0xFFFFFFFF;

        MessageRanks(
            const Islands& view, const km_command_t& command, uint32_t counter_tiles
        ) :
            view_(view),
            group_first_(km::first(command)),
            group_end_(km::first(command) + km::count(command)),
            counters_(counter_tiles) {
            for (uint32_t island = 0; island < tables(); island++) {
                uint32_t low = 0, high = 0;
                part(island, low, high);
                parts_ += high > low;
            }
            reserved_ = counters_;
            for (uint32_t island = 0; island < tables(); island++) {
                uint32_t low = 0, high = 0;
                part(island, low, high);
                if (island == here()) {
                    low_ = low;
                    high_ = high;
                    before_ = count_;
                }
                count_ += held(low, high);
            }
        }

        // The run's message ranks; whether its group has parts on several islands.
        uint32_t count() const {
            return count_;
        }

        bool spans() const {
            return parts_ > 1;
        }

        // This island's part, flat: message ranks from low(), then the reserved cores.
        uint32_t low() const {
            return low_;
        }

        uint32_t ranks_here() const {
            return held(low_, high_);
        }

        // Whether flat rank `flat` of this island's part is reserved (no message rank).
        bool reserved(uint32_t flat) const {
            return flat - low_ >= ranks_here();
        }

        // The message rank of flat rank `flat` of this island (reserved: count() on).
        uint32_t rank_of(uint32_t flat) const {
            return (
                reserved(flat)
                    ? count_ + flat - low_ - ranks_here()
                    : before_ + flat - low_
            );
        }

        // The flat rank of message rank `rank` (< count()).
        uint32_t flat_of(uint32_t rank) const {
            for (uint32_t island = 0; island < tables(); island++) {
                uint32_t low = 0, high = 0;
                part(island, low, high);
                if (rank < held(low, high)) {
                    return low + rank;
                }
                rank -= held(low, high);
            }
            return kNone;
        }

        // Counter tile `tile` of this island as its core, and the one that holds flat
        // rank `flat`'s tail (`flat` a message rank of this island).
        uint32_t tile_core(uint32_t tile) const {
            return low_ + ranks_here() + tile - view_.offset();
        }

        uint32_t counter_core(uint32_t flat) const {
            return tile_core((flat - low_) % (counters_ == 0 ? 1 : counters_));
        }

        // Counter tile index of this island's flat rank `flat` (counter tiles: < K).
        uint32_t tile_of(uint32_t flat) const {
            return flat - low_ - ranks_here();
        }

    private:
        // Islands in the table (one, as [0, 2^32), when no table was written).
        uint32_t tables() const {
            return view_.ranks() == 0 ? 1 : view_.count();
        }

        uint32_t here() const {
            return view_.ranks() == 0 ? 0 : view_.here();
        }

        uint32_t held(uint32_t low, uint32_t high) const {
            return high - low > reserved_ ? high - low - reserved_ : 0;
        }

        void part(uint32_t island, uint32_t& low, uint32_t& high) const {
            uint32_t start = 0, end = 0xFFFFFFFF;
            if (view_.ranks() != 0) {
                start = view_.entry_first(island);
                end = start + view_.entry_count(island);
            }
            low = start > group_first_ ? start : group_first_;
            high = end < group_end_ ? end : group_end_;
            high = high > low ? high : low;
        }

        Islands view_;
        uint32_t group_first_, group_end_, counters_;
        uint32_t reserved_ = 0, count_ = 0, before_ = 0, low_ = 0, high_ = 0;
        uint32_t parts_ = 0;
    };

    // Commands the first give-up of a dynamic run (where, position, run).
    inline void messages_gave_up(
        uint32_t control,
        uint32_t where,
        uint32_t position,
        uint32_t run,
        uint32_t seen = 0
    ) {
        volatile tt_l1_ptr uint32_t* gave = (
            l1(control + KM_CONTROL_MESSAGES + KM_MESSAGES_GAVE)
        );
        if (gave[0] == 0) {
            gave[1] = position;
            gave[2] = run;
            gave[3] = seen;
            gave[0] = where;
        }
    }

}  // namespace km

#if !defined(COMPILE_FOR_TRISC)
namespace km {
#if defined(KM_MESSAGES_STAMPS)
#define KM_MSTAMP(statement) statement
#else
#define KM_MSTAMP(statement)
#endif
    // The reader's own reads have landed. A program that fetches has others on the way:
    // its last command has left its buffer and id kFetchOwnId has nothing outstanding.
#if defined(KM_MESSAGES_FETCH)
#define KM_MREADS_LANDED()                         \
    (noc_cmd_buf_ready(noc_index, read_cmd_buf) && \
     ncrisc_noc_read_with_transaction_id_flushed(noc_index, km::kFetchOwnId))
#else
#define KM_MREADS_LANDED() ncrisc_noc_reads_flushed(noc_index)
#endif
    // Adds `value` to word `word` of the stamps at `area` (KM_MESSAGES_STAMPS).
    inline void messages_stamp(uint32_t area, uint32_t word, uint32_t value) {
        if (area != 0) {
            volatile tt_l1_ptr uint32_t* words = l1(area);
            words[word] = words[word] + value;
        }
    }

    // Reads the dynamic arguments that follow the start-up arguments.
    inline MessagesArgs messages_args(const Core& core) {
        MessagesArgs messages_arguments;
        uint32_t* words = &messages_arguments.handler;
        for (uint32_t index = 0; index < kMessagesArgs; index++) {
            words[index] = core.arg(index);
        }
        return messages_arguments;
    }

    // Polls a NoC counter `done()` for at most the wait limit. False: it did not.
    template <typename Done>
    inline bool noc_timeout(const Core& core, Done done) {
        const uint64_t end = (
            wall64() + (static_cast<uint64_t>(core.args().wait_limit) << 10)
        );
        for (uint32_t polls = 0;; polls++) {
            if (done()) {
                return true;
            }
            if ((polls & 15) == 15 && wall64() > end) {
                return false;
            }
        }
    }

    // Waits (with a timeout) until counter tile `counter` shows READY for `run`,
    // reading its line into `scratch` (KM_TAILS_READER or _WRITER). False: it did not.
    template <typename CoreType>
    inline bool messages_ready(
        const CoreType& core, uint32_t counter, uint32_t scratch, uint32_t run
    ) {
        const uint32_t control = core.args().control;
        volatile tt_l1_ptr uint32_t* words = l1(control + KM_CONTROL_TAILS + scratch);
        const uint64_t end = (
            wall64() + (static_cast<uint64_t>(core.args().wait_limit) << 10)
        );
        for (;;) {
            noc_async_read(
                core.core_noc(counter, control + KM_CONTROL_TAILS + KM_TAILS_READY),
                control + KM_CONTROL_TAILS + scratch,
                16
            );
            if (!noc_timeout(core, [] {
                return ncrisc_noc_reads_flushed(noc_index);
            })) {
                return false;
            }
            invalidate_l1_cache();
            if (words[0] == run && words[1] == 1) {
                return true;
            }
            if (core.stop() || wall64() > end) {
                return false;
            }
        }
    }

    // True when the next command of rank `me` in the ring is the end of run `run`.
    template <typename CoreType>
    inline bool messages_ended(const CoreType& core, uint32_t run, uint32_t me) {
        const Args& arguments = core.args();
        const volatile km_command_t*
            ring = (
                reinterpret_cast<const volatile km_command_t*>(
                    core.control(KM_CONTROL_RING)
                )
            );
        volatile tt_l1_ptr uint32_t* last = core.state() + kStLast;
        for (uint32_t slot_index = 0; slot_index < arguments.depth; slot_index++) {
            const uint32_t sequence = ring[slot_index].sequence;
            if (sequence == last[slot_index]) {  // taken before
                continue;
            }
            km_command_t candidate;
            copy_command(&ring[slot_index], &candidate);
            if (
                candidate.sequence == sequence && KM_LANDED(&candidate) &&
                handler(candidate) == KM_HANDLER_MESSAGES_END && candidate.a0 == run &&
                in_group(candidate, me)
            ) {
                return true;
            }
        }
        return false;
    }

    // Before the first command: this core's queue (from the packet buffer's zeroed
    // first page) and its slots' counts to 0, which is empty. False: a write stalled.
    template <typename ReaderType>
    inline bool messages_zero_fill(ReaderType& reader) {
        const MessagesArgs messages_arguments = messages_args(reader);
        const uint32_t page_bytes = (
            kMessagesPageMessages * messages_arguments.message_bytes
        );
        const InterleavedAddrGen<true> queue_addresses = {
            .bank_base_address = messages_arguments.queue, .page_size = page_bytes
        };
        const uint32_t source = get_write_ptr(kCbMessagesIn) + kMessagesLines;
        for (uint32_t word = 0; word < page_bytes / 4; word++) {
            l1(source)[word] = 0;
        }
        invalidate_l1_cache();  // a fence: the NoC reads the stored zeros
        const uint32_t pages = messages_arguments.cap / kMessagesPageMessages;
        for (uint32_t page = 0; page < pages; page++) {
            noc_async_write(
                source,
                queue_addresses.get_noc_addr(reader.args().me * pages + page),
                page_bytes
            );
            if ((page & 15) == 15 || page + 1 == pages) {
                if (!noc_timeout(reader, [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                })) {
                    return false;
                }
            }
        }
        for (uint32_t at = 0; at < kSlotsReaderWords; at += 4) {
            *l1(messages_arguments.slots + at) = 0;  // no line has landed, none is owed
        }
        invalidate_l1_cache();
        return true;
    }

    // Where one more line in core `destination`'s queue is told: 1 added there once it
    // has its mark. The add may overtake the mark: the reader looks at both.
    template <typename CoreType>
    inline uint64_t messages_bell(const CoreType& core, uint32_t destination) {
        return (
            core.core_noc(
                destination, core.args().control + KM_CONTROL_MESSAGES + KM_MESSAGES_QUEUED
            )
        );
    }

#if defined(KM_MESSAGE_HANDLERS)
    // Groups the packet's `count` messages by handler into its header, held handlers
    // first. 0, or the word 0 of a message whose handler is not the program's.
    inline uint32_t message_groups(uint32_t control, uint32_t page, uint32_t count) {
        volatile tt_l1_ptr uint32_t* addresses = l1(page + kMessagesAddresses);
        uint8_t numbers[kMessagesPacket];
        uint8_t sizes[kMessagesHandlersMax + 1] = {};
        uint8_t starts[kMessagesHandlersMax + 1];
        for (uint32_t index = 0; index < count; index++) {
            const uint32_t word = l1(addresses[index])[0];
            const uint32_t number = message_number(control, word);
            if (number == 0) {
                return word;
            }
            numbers[index] = number;
            sizes[number]++;
        }
        volatile tt_l1_ptr uint8_t*
            header = (reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page));
        uint32_t groups = 0, at = 0;
        for (uint32_t held = 2; held-- > 0;) {
            for (uint32_t number = 1; number <= kMessagesHandlersMax; number++) {
                if (
                    sizes[number] != 0 &&
                    overlay_members_held(control, number) == (held != 0)
                ) {
                    starts[number] = at;
                    at += sizes[number];
                    header[kMessagesGroupEnds + groups++] = at;
                }
            }
        }
        for (uint32_t index = 0; index < count; index++) {
            header[kMessagesOrder + starts[numbers[index]]++] = index;
        }
        l1(page)[kMessagesGroups] = groups;
        return 0;
    }

    // The overlay of group `group` of the packet at `page`: its first message's.
    inline uint32_t message_group_overlay(
        uint32_t control, uint32_t page, uint32_t group
    ) {
        volatile tt_l1_ptr uint8_t*
            header = (reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page));
        const uint32_t first = group == 0 ? 0 : header[kMessagesGroupEnds + group - 1];
        return (
            message_number(
                control,
                l1(l1(page + kMessagesAddresses)[header[kMessagesOrder + first]])[0]
            )
        );
    }

    // The reader loads the part of every group of a packet it has pushed, in order:
    // compute meets it there when the tile does not hold one. False: gave up.
    template <typename ReaderType>
    inline bool message_loads(ReaderType& reader, uint32_t page) {
        const uint32_t groups = l1(page)[kMessagesGroups];
        for (uint32_t group = 0; group < groups; group++) {
            Overlay<ReaderType> part(
                reader, message_group_overlay(reader.args().control, page, group)
            );
            if (!part.load()) {
                return false;
            }
        }
        return true;
    }
#endif

#if defined(KM_DELIVER) && !defined(COMPILE_FOR_TRISC)
    // A direct pair across islands (km_deliver.hpp): the line by km::write_l1, its slot
    // back by a posted km::add_word. kGave* codes.
    template <typename Kernel>
    uint32_t direct_far_line(
        const Kernel&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    template <typename Kernel>
    uint32_t direct_far_credit(const Kernel&, uint32_t, uint32_t);
#endif

    // Generic reader: the messages that land here, to compute in packets; idle and busy
    // lines to the submitter; leaves on the run's end, the stop flag or an error.
#if defined(KM_MESSAGES_FETCH)  // `fetches`: km_fetch.hpp's FetchReads
    template <typename ReaderType, typename Fetches>
    inline void messages_reader(
        ReaderType& reader, const km_command_t& command, bool filled, Fetches fetches
    ) {
#else
    template <typename ReaderType>
    inline void messages_reader(
        ReaderType& reader, const km_command_t& command, bool filled = true
    ) {
#endif
        const Args& arguments = reader.args();
        const MessagesArgs messages_arguments = messages_args(reader);
        const uint32_t message_bytes = messages_arguments.message_bytes;
        const uint32_t run = command.sequence;
        volatile tt_l1_ptr uint32_t* messages = reader.control(KM_CONTROL_MESSAGES);
        volatile tt_l1_ptr uint32_t* queued = messages + KM_MESSAGES_QUEUED / 4;
        volatile tt_l1_ptr uint32_t* head_word = messages + KM_MESSAGES_IN_HEAD / 4;
        volatile tt_l1_ptr uint32_t*
            compute_flags = (messages + (KM_MESSAGES_FLAGS + kMessagesFlagCompute) / 4);
        volatile tt_l1_ptr uint32_t*
            writer_flags = (messages + (KM_MESSAGES_FLAGS + kMessagesFlagWriter) / 4);
        volatile tt_l1_ptr uint32_t*
            reader_flags = (messages + (KM_MESSAGES_FLAGS + kMessagesFlagReader) / 4);
        volatile tt_l1_ptr uint32_t* out = messages + KM_MESSAGES_OUT / 4;
        const InterleavedAddrGen<true> queue_addresses = {
            .bank_base_address = messages_arguments.queue,
            .page_size = kMessagesPageMessages * message_bytes
        };
        const InterleavedAddrGen<true> body_addresses = {
            .bank_base_address = messages_arguments.body,
            .page_size = messages_arguments.body_bytes
        };
        const uint32_t in_pages = get_local_cb_interface(kCbMessagesIn).fifo_num_pages;
        const uint64_t line = (
            reader.disp_noc(messages_arguments.lines + 16 * arguments.me)
        );
        const uint64_t wait = static_cast<uint64_t>(arguments.wait_limit) << 10;
        const uint32_t shift = __builtin_ctz(messages_arguments.cap);
#if defined(KM_MESSAGES_FETCH)
        // before the reader's first read
        fetches.start(message_bytes, run, wait);
#endif
        reader_flags[1] = 0;
        reader_flags[0] = run;
        uint32_t head = *head_word, where = filled ? 0 : kWhereMessagesFill;
        if ((get_write_ptr(kCbMessagesIn) | message_bytes) % 64 != 0) {
            where = kWhereMessagesAlign;  // a DRAM read lands 64-byte aligned or not as
                                          // asked
        }
        if (head >= kMessagesPositionMax) {
            where = kWhereMessagesFull;  // positions stay below 2^31 in a load
        }
        // A counter tile sets its cores' tails to their heads, then shows READY.
        const uint32_t counter_tiles = messages_arguments.counters;
        // a core's flat rank less its core of the card (arguments.me: its core, for
        // queues, slots and lines)
        const uint32_t offset = islands_at(arguments.control).offset();
        const MessageRanks message_ranks(
            islands_at(arguments.control), command, counter_tiles
        );
        const uint32_t ranks = message_ranks.ranks_here();
        const uint32_t me = offset + arguments.me;
        const bool counter = message_ranks.reserved(me);
        if (counter_tiles == 0 || counter_tiles > KM_COUNTERS_MAX || ranks == 0) {
            where = where != 0 ? where : kWhereMessagesCounter;
        } else if (where == 0 && counter) {
            uint32_t served = 0;
            for (  // this tile's ranks: every counter_tiles-th of the run
                uint32_t rank = message_ranks.tile_of(me);
                rank < ranks && message_ranks.tile_of(me) < counter_tiles;
                rank += counter_tiles
            ) {
                const uint32_t core = message_ranks.low() + rank - offset;
                noc_async_read(
                    reader.core_noc(
                        core,
                        arguments.control + KM_CONTROL_MESSAGES + KM_MESSAGES_IN_HEAD
                    ),
                    arguments.control + KM_CONTROL_TAILS + KM_TAILS_LINE + 16 * core,
                    16
                );
                served++;
            }
            if (!noc_timeout(reader, [] {
                return KM_MREADS_LANDED();
            })) {
                where = kWhereMessagesRead;
            } else {
                volatile tt_l1_ptr uint32_t* ready = reader.control(KM_CONTROL_TAILS);
                ready[1] = 1;
                ready[2] = served;
                ready[3] = 0;
                invalidate_l1_cache();  // a fence: the run's word goes last
                ready[0] = run;
                invalidate_l1_cache();
            }
        }
#if defined(KM_MESSAGE_HANDLERS)
        // The RUN command's handler seeds: its part, met by compute before the seeds.
        uint32_t refused = 0;
        if (where == 0 && !counter) {
            Overlay<ReaderType> seeds(
                reader, message_overlay(handler(command) << kMessagesHandlerShift)
            );
            where = seeds.load() ? 0 : kWhereMessagesLoad;
        }
#endif
        KM_MSTAMP(const uint32_t stamps = messages_arguments.stamps);
        // The first source: the slots of the cores of this card. A packet names its
        // lines where they lie, and their slots go back when compute has left it.
        SlotsIn slots(
            {
                messages_arguments.slots,
                message_bytes,
                message_ranks.low() - offset,
                ranks
            },
            arguments.me,
            arguments.control + KM_CONTROL_STOP
        );

        struct Given {
            uint32_t count;
            uint8_t senders[kMessagesPacket];
        };

        Given given[kMessagesPackets];
        uint32_t pushed = 0, left = 0;  // packets compute was given, and seen to leave
        auto release = [&] {
            while (
                left != pushed &&
                cb_pages_reservable_at_back(
                    kCbMessagesIn, in_pages - (pushed - left) + 1
                )
            ) {
                const Given& packet = given[left++ % kMessagesPackets];
                slots.release(reader, packet.senders, packet.count);
            }
        };
        // The second source, this core's inbox in L1: the X280 ranks' messages, taken
        // as the prefix of valid marks from its head, credited back to their cluster.
        const bool inbox = messages_arguments.x280 != 0 && !counter;
        volatile tt_l1_ptr uint32_t* inbox_word = messages + KM_MESSAGES_INBOX_HEAD / 4;
        uint32_t inbox_head = *inbox_word, credited = inbox_head;
        auto arrived = [&] {
            uint32_t valid = 0;
            while (
                inbox && valid < kMessagesPacket &&
                (
                    l1(
                        messages_arguments.inbox +
                        ((inbox_head + valid) & (kMessagesInbox - 1)) * message_bytes
                    )[0] &
                    kMessagesMarkMask
                ) ==
                    messages_mark(inbox_head + valid, __builtin_ctz(kMessagesInbox))
            ) {
                valid++;
            }
            return valid;
        };
        // The inbox's head to this core's credit line in the X280 ranks' cluster.
        auto credit = [&] {
            inbox_word[1] = inbox_word[2] = inbox_word[3] = 0;
            invalidate_l1_cache();  // a fence: the NoC reads the stored line
            noc_async_write(
                arguments.control + KM_CONTROL_MESSAGES + KM_MESSAGES_INBOX_HEAD,
                get_noc_addr(
                    messages_arguments.x280_tile & 0xFFFF,
                    messages_arguments.x280_tile >> 16,
                    messages_arguments.x280_credits +
                        KM_X280_CREDIT_BYTES * arguments.me
                ),
                KM_X280_CREDIT_BYTES
            );
            credited = inbox_head;
            return noc_timeout(reader, [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            });
        };
        // The third source, the slots of this core's declared senders in L1: valid when
        // a slot's mark is that of its next line (the pair's count, as a lap).
        const DirectArea direct{counter ? 0 : messages_arguments.direct};
        const uint32_t direct_senders = direct.senders();
        if (direct_senders + direct.receivers() != 0 && first(command) != 0) {
            where = where != 0 ? where
                               : kWhereMessagesDirect;  // tables of ranks from 0
        }
        const uint32_t slot_bytes = message_bytes + messages_arguments.body_bytes;
        auto direct_valid = [&](uint32_t sender) {
            return (
                (l1(direct.slot(sender, slot_bytes))[0] & kMessagesMarkMask) ==
                messages_mark(l1(direct.taken(sender))[0], 0)
            );
        };
        auto direct_arrived = [&] {
            uint32_t valid = 0;
            for (uint32_t sender = 0; sender < direct_senders; sender++) {
                valid += direct_valid(sender);
            }
            return valid < kMessagesPacket ? valid : kMessagesPacket;
        };
        // Whether any source holds a message; the last source is this core's queue in
        // DRAM, its lines counted by their senders in QUEUED.
        auto waiting = [&] {
            return (
                slots.waiting() || *queued != head || arrived() != 0 ||
                direct_arrived() != 0
            );
        };
        bool idle_shown = false, busy = true, armed = false, queue_turn = false;
        uint32_t open = 0;   // messages in the packet at the page, not compute's yet
        uint32_t looks = 0;  // in a row, that found no message
        uint32_t key[2] = {0, 0};
        uint64_t quiet_from = 0, waiting_from = 0, held_from = 0;

        // The bodies of `count` lines taken from the slots, places `first` on of the
        // packet at `page`: from their senders' L1. 0, or where it gave up.
        auto staged = [&](
            uint32_t page, uint32_t first, const uint8_t* senders, uint32_t count
        ) -> uint32_t {
            const uint32_t page_bytes = messages_arguments.body_bytes;
            const uint32_t bodies = (
                page + kMessagesLines + kMessagesPacket * message_bytes
            );
            volatile tt_l1_ptr uint32_t* addresses = l1(page + kMessagesAddresses);
            uint8_t stages[kMessagesPacket];
            uint32_t some = 0;
            for (uint32_t index = 0; index < count; index++) {
                volatile tt_l1_ptr uint32_t* line = l1(addresses[first + index]);
                const uint32_t word = line[kMessagesBodyWord];
                const uint32_t bytes = word & kMessagesOutBodyBytes;
                stages[index] = kSlotsStages;
                if (bytes == 0) {
                    continue;
                }
                if (bytes > page_bytes) {
                    return kWhereMessagesBody;
                }
                some++;
                stages[index] = word >> kMessagesOutBodyShift;
                line[kMessagesBodyWord] = bytes;
                slots.read_body(
                    reader,
                    senders[index],
                    stages[index],
                    page_bytes,
                    bodies + (first + index) * page_bytes,
                    messages_body_lines(bytes)
                );
            }
            if (some == 0) {
                return 0;
            }
            if (!noc_timeout(reader, [] {
                return KM_MREADS_LANDED();
            })) {
                return kWhereMessagesRead;
            }
            invalidate_l1_cache();
            for (uint32_t index = 0; index < count; index++) {
                if (stages[index] != kSlotsStages) {
                    slots.free_stage(reader, senders[index], stages[index]);
                }
            }
            return 0;
        };

        // One 16-byte store of {run, state, sent, consumed} at the submitter.
        auto status = [&](uint32_t state, uint32_t sent, uint32_t consumed) {
            out[0] = run;
            out[1] = state;
            out[2] = sent;
            out[3] = consumed;
            invalidate_l1_cache();  // a fence: the NoC reads the stored line
            noc_async_write(
                arguments.control + KM_CONTROL_MESSAGES + KM_MESSAGES_OUT, line, 16
            );
            return noc_timeout(reader, [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            });
        };
        // The idle condition, as one comparable sample (compute and writer words).
        auto sample = [&](uint32_t* words) {
            words[0] = compute_flags[1];
            words[1] = writer_flags[1];
            return (
                !waiting() && compute_flags[0] == run && writer_flags[0] == run &&
                (words[0] & kMessagesWaiting) && words[0] == words[1] &&
                cb_pages_reservable_at_back(kCbMessagesIn, in_pages)
            );
        };
        // The packet at `page`, its `count` addresses written, to compute; the senders
        // whose slots go back after it are in given[pushed]. False: `where` says why.
        auto push = [&](uint32_t page, uint32_t count) {
            KM_MSTAMP(messages_stamp(stamps, kStampPackets, 1));
            KM_MSTAMP(messages_stamp(stamps, kStampMessages, count));
#if defined(KM_MESSAGE_HANDLERS)
            refused = message_groups(arguments.control, page, count);
            if (refused != 0) {
                where = kWhereMessagesHandler;
                return false;
            }
#endif
            l1(page)[0] = count;
#if defined(KM_MESSAGES_FETCH)
            fetches.pushed += count;
#endif
            invalidate_l1_cache();  // a fence: the packet before its push
            cb_push_back(kCbMessagesIn, 1);
            pushed++;
            open = 0;
#if defined(KM_MESSAGE_HANDLERS)
            if (!message_loads(reader, page)) {
                where = kWhereMessagesLoad;
                return false;
            }
#endif
            return true;
        };

        while (where == 0) {
            invalidate_l1_cache();
            if (reader.stop()) {
                where = kWhereMessagesStopped;
                break;
            }
            release();
#if defined(KM_MESSAGES_FETCH)
            // The reads go on whatever compute does: no wait here is for compute.
            where = fetches.step();
            if (where != 0) {
                break;
            }
#endif
            if (pushed - left == in_pages) {  // by its own count: given[] is in use
                if (!waiting()) {
                    held_from = 0;
                } else if (held_from == 0) {
                    held_from = wall64();
                } else if (wall64() - held_from > wait) {
                    where = kWhereMessagesInPage;
                }
                continue;
            }
            held_from = 0;
            const uint32_t page = get_write_ptr(kCbMessagesIn);
            volatile tt_l1_ptr uint32_t* addresses = l1(page + kMessagesAddresses);
            const uint32_t packet = (
                messages_arguments.body_bytes != 0 ? KM_MBODY_PACKET() : kMessagesPacket
            );
            if (open == 0) {
                given[pushed % kMessagesPackets].count = 0;
            } else {  // compute's when it is full, or compute has none, or a source
                      // that fills a packet of its own has something
                bool own = arrived() != 0 || direct_arrived() != 0;
#if defined(KM_MESSAGES_FETCH)
                own = own || fetches.ready() != 0;
#endif
                if (open == packet || pushed == left || own) {
                    if (!push(page, open)) {
                        break;
                    }
                    continue;
                }
            }
#if defined(KM_MESSAGES_FETCH)
            // Landed pages and the messages take turns while both are here.
            if (fetches.ready() != 0 && !fetches.gave_pages) {
                fetches.gave_pages = true;
                cb_reserve_back(kCbMessagesIn, 1);
                if (!push(page, fetches.give(page))) {
                    break;
                }
                continue;
            }
            fetches.gave_pages = false;
            if (!fetches.room(fetches.pushed, messages)) {
                continue;  // the requests left first: each has its record
            }
#endif
            if (*queued - head > messages_arguments.cap) {
                where = kWhereMessagesOverflow;
                break;
            }
            if (!waiting()) {
                if (looks == 0) {
                    quiet_from = wall64();
                }
                if (++looks % kMessagesLooks != 0) {
                    continue;
                }
                slots.settle(reader);
                if (open != 0) {
                    continue;  // the packet goes to compute before the end
                }
#if defined(KM_MESSAGES_FETCH)
                if (!fetches.quiet()) {
                    armed = false;
                    continue;  // a page is on its way: the core is not idle
                }
#endif
                if (messages_ended(reader, run, me)) {
                    break;
                }
                uint32_t first_sample[2];
                if (!busy || !sample(first_sample)) {
                    armed = false;
                    looks = 0;  // it is quiet from the next look on, at the earliest
                    continue;
                }
                const uint32_t sent = messages[KM_MESSAGES_SENT / 4];
                const uint32_t consumed = messages[KM_MESSAGES_CONSUMED / 4];
                uint32_t second_sample[2];
                invalidate_l1_cache();
                if (
                    !sample(second_sample) || second_sample[0] != first_sample[0] ||
                    second_sample[1] != first_sample[1]
                ) {
                    armed = false;
                    continue;
                }
#if defined(KM_MESSAGES_FETCH)
                if (!fetches.quiet()) {  // read after compute's words: its handlers
                    armed = false;       // have asked for theirs by then
                    continue;
                }
#endif
                if (!armed || key[0] != first_sample[0] || key[1] != first_sample[1]) {
                    armed = true;
                    key[0] = first_sample[0];
                    key[1] = first_sample[1];
                    continue;
                }
                if (wall64() - quiet_from < messages_arguments.idle) {
                    continue;
                }
#if defined(KM_MESSAGES_FETCH)
                // compute counts a fetch's message consumed again: sent again here
                if (!status(KM_MESSAGES_IDLE, sent + fetches.given(), consumed)) {
#else
                if (!status(KM_MESSAGES_IDLE, sent, consumed)) {
#endif
                    where = kWhereMessagesLine;
                    break;
                }
                reader_flags[1] = 1;
                idle_shown = true;
                busy = false;  // until the next message is taken
                continue;
            }
            busy = true;
            armed = false;
            looks = 0;
            if (idle_shown) {  // busy has landed before the first message is taken
                if (!status(KM_MESSAGES_BUSY, 0, 0)) {
                    where = kWhereMessagesLine;
                    break;
                }
                reader_flags[1] = 0;
                idle_shown = false;
            }
            cb_reserve_back(kCbMessagesIn, 1);
#if defined(KM_MESSAGES_FETCH)
            l1(page)[kMessagesPages] = 0;
#endif
            const uint32_t from_direct = direct_arrived();
            if (from_direct != 0) {  // the slots first: each sender waits for its own
                const uint32_t words = message_bytes / 4;
                const uint32_t most = (
                    messages_arguments.body_bytes != 0 ? KM_MBODY_PACKET() : from_direct
                );
                uint16_t senders[kMessagesPacket];
                uint32_t taken = 0;
                const uint32_t wanted = from_direct < most ? from_direct : most;
                for (uint32_t sender = 0; sender < direct_senders; sender++) {
                    if (taken == wanted || where != 0) {
                        break;
                    }
                    if (!direct_valid(sender)) {
                        continue;
                    }
                    const uint32_t slot = direct.slot(sender, slot_bytes);
                    volatile tt_l1_ptr uint32_t* message = l1(slot);
                    addresses[taken] = page + kMessagesLines + taken * message_bytes;
                    volatile tt_l1_ptr uint32_t* to = l1(addresses[taken]);
                    for (uint32_t word = 0; word < words; word++) {
                        to[word] = message[word];
                    }
                    // A body: from the slot into the packet page, by the NoC.
                    const uint32_t bytes = (
                        messages_arguments.body_bytes != 0
                            ? message[kMessagesBodyWord]
                            : 0
                    );
                    if (bytes > messages_arguments.body_bytes) {
                        where = kWhereMessagesBody;
                    } else if (bytes != 0) {
                        noc_async_read(
                            reader.core_noc(arguments.me, slot + message_bytes),
                            page + kMessagesLines + kMessagesPacket * message_bytes +
                                taken * messages_arguments.body_bytes,
                            messages_body_lines(bytes)
                        );
                    }
                    senders[taken++] = sender;
                }
                if (where != 0) {
                    break;
                }
                if (!noc_timeout(reader, [] {
                    return KM_MREADS_LANDED();
                })) {
                    where = kWhereMessagesRead;
                    break;
                }
                invalidate_l1_cache();
                // The slots go back: this reader's count to each sender's credit line.
                for (uint32_t index = 0; index < taken; index++) {
                    volatile tt_l1_ptr uint32_t* line = (
                        l1(direct.taken(senders[index]))
                    );
                    line[0] = line[0] + 1;
                    invalidate_l1_cache();  // a fence: the NoC reads the stored line
                    const uint32_t entry = direct.at(kDirectIn)[senders[index]];
#if defined(KM_DELIVER)
                    const uint32_t from = message_ranks.flat_of(entry & kDirectRank);
                    if (from - message_ranks.low() >= message_ranks.ranks_here()) {
                        if (direct_far_credit(
                            reader,
                            from,
                            messages_arguments.direct +
                                ((entry >> kDirectFarShift) << 4)
                        ) != kGaveNone) {
                            where = kWhereFar;
                            break;
                        }
                        continue;  // another island's sender: its count + 1 there
                    }
#endif
                    noc_async_write(
                        direct.taken(senders[index]),
                        reader.core_noc(
                            message_ranks.flat_of(entry & kDirectRank) - offset,
                            messages_arguments.direct +
                                ((entry >> kDirectFarShift) << 4)
                        ),
                        16
                    );
                }
                if (!noc_timeout(reader, [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                })) {
                    where = kWhereMessagesFlush;
                    break;
                }
                if (!push(page, taken)) {
                    break;
                }
                continue;
            }
            const uint32_t from_inbox = arrived();
            if (from_inbox != 0) {  // the inbox first: its room is the X280 ranks' wait
                const uint32_t words = message_bytes / 4;
                for (uint32_t i = 0; i < from_inbox; i++) {
                    volatile tt_l1_ptr uint32_t* message = (
                        l1(
                            messages_arguments.inbox +
                            ((inbox_head + i) & (kMessagesInbox - 1)) * message_bytes
                        )
                    );
                    addresses[i] = page + kMessagesLines + i * message_bytes;
                    volatile tt_l1_ptr uint32_t* to = l1(addresses[i]);
                    for (uint32_t word = 0; word < words; word++) {
                        to[word] = message[word];
                    }
                }
                if (!push(page, from_inbox)) {
                    break;
                }
                inbox_head += from_inbox;
                *inbox_word = inbox_head;
                if (
                    inbox_head - credited >= kMessagesInbox / kMessagesCredit &&
                    !credit()
                ) {
                    where = kWhereMessagesFlush;
                    break;
                }
                continue;
            }
            // The slots first, then the queue fills the packet up; the queue alone
            // every other time, so neither keeps the other waiting.
            queue_turn = *queued != head && !queue_turn;
            if (!queue_turn) {
                Given& now = given[pushed % kMessagesPackets];
                const uint32_t taken = (
                    slots.take(addresses + open, now.senders + now.count, packet - open)
                );
                if (KM_MBODIES() && taken != 0) {
                    where = staged(page, open, now.senders + now.count, taken);
                    if (where != 0) {
                        break;
                    }
                }
                now.count += taken;
                open += taken;
            }
            if (
                *queued == head || open == packet ||
                (!KM_MFULL() && open != 0 && pushed == left)  // compute has none
            ) {
                if (!KM_MFULL() && open != 0 && !push(page, open)) {
                    break;
                }
                continue;
            }
            const uint32_t behind = *queued - head, room = packet - open;
            const uint32_t batch = behind < room ? behind : room;
            const uint32_t lines = page + kMessagesLines + open * message_bytes;
            KM_MSTAMP(const uint32_t read_at = wall());
            for (uint32_t i = 0; i < batch;) {
                const uint32_t position = (head + i) & (messages_arguments.cap - 1);
                const uint32_t in_page = position % kMessagesPageMessages;
                uint32_t chunk = kMessagesPageMessages - in_page;
                chunk = chunk < batch - i ? chunk : batch - i;
                noc_async_read(
                    queue_addresses.get_noc_addr(
                        messages_page(arguments.me, position, messages_arguments.cap),
                        in_page * message_bytes
                    ),
                    lines + i * message_bytes,
                    chunk * message_bytes
                );
                i += chunk;
            }
            if (!noc_timeout(reader, [] {
                return KM_MREADS_LANDED();
            })) {
                where = kWhereMessagesRead;
                break;
            }
            invalidate_l1_cache();
            KM_MSTAMP(messages_stamp(stamps, kStampRead, wall() - read_at));
            uint32_t valid = 0;
            const MessageMarks marks(head, shift, batch);
            // The prefix of valid marks: a message's is written once it has landed.
            while (
                valid < batch &&
                (l1(lines + valid * message_bytes)[0] & kMessagesMarkMask) ==
                    marks(valid)
            ) {
                addresses[open + valid] = lines + valid * message_bytes;
                valid++;
            }
            if (valid == 0) {  // the message at head has not landed yet
                KM_MSTAMP(messages_stamp(stamps, kStampGaps, 1));
                const uint64_t now = wall64();
                if (waiting_from == 0) {
                    waiting_from = now;
                } else if (now - waiting_from > wait) {
                    where = kWhereMessagesGap;
                    break;
                }
                if (!KM_MFULL() && open != 0 && !push(page, open)) {
                    break;  // the slots' messages do not wait for it
                }
                continue;
            }
            waiting_from = 0;
            KM_MSTAMP(messages_stamp(stamps, kStampQueue, valid));
            if (messages_arguments.body_bytes != 0) {
                // The bodies after the packet's messages, a page each: landed before
                // the message's mark (the writer's group).
                const uint32_t bodies = (
                    page + kMessagesLines + kMessagesPacket * message_bytes
                );
                for (uint32_t index = 0; index < valid && where == 0; index++) {
                    const uint32_t place = open + index;
                    const uint32_t bytes = l1(addresses[place])[kMessagesBodyWord];
                    if (bytes > messages_arguments.body_bytes) {
                        where = kWhereMessagesBody;
                    } else if (bytes != 0) {
                        noc_async_read(
                            body_addresses.get_noc_addr(messages_body_page(
                                arguments.me, head + index, messages_arguments.cap
                            )),
                            bodies + place * messages_arguments.body_bytes,
                            messages_body_lines(bytes)
                        );
                    }
                }
                if (where != 0) {
                    break;
                }
                if (!noc_timeout(reader, [] {
                    return KM_MREADS_LANDED();
                })) {
                    where = kWhereMessagesRead;
                    break;
                }
                invalidate_l1_cache();
            }
            open += valid;
            if (!KM_MFULL() && !push(page, open)) {
                break;
            }
            head += valid;
            *head_word = head;
        }
#if defined(KM_MESSAGES_FETCH)
        if (!fetches.end() && where == 0) {
            where = kWhereMessagesFetch;
        }
#endif
        slots.keep();
        if (where == 0 && !noc_timeout(reader, [] {
            return ncrisc_noc_nonposted_writes_flushed(noc_index);
        })) {
            where = kWhereMessagesFlush;  // the slots given back have landed
        }
        if (where != 0) {
            // a gap: word 0 of the message found at the head, for the report
            const uint32_t seen = l1(get_write_ptr(kCbMessagesIn))[kMessagesLines / 4];
#if defined(KM_MESSAGES_FETCH)
            if (where == kWhereMessagesFetch) {  // the first give-up is kept
                messages_gave_up(
                    arguments.control, where, fetches.position, run, fetches.seen
                );
            }
#endif
#if defined(KM_MESSAGE_HANDLERS)
            messages_gave_up(
                arguments.control, where, head, run, refused != 0 ? refused : seen
            );
#else
            messages_gave_up(arguments.control, where, head, run, seen);
#endif
            status(KM_MESSAGES_GAVE_UP, head, where);
            reader.gave_up(kStReader, kGaveStop, kWhereData, slot(command), run);
        }
#if defined(KM_LINKS)
        if (where == 0 && counter) {  // the run is over: the links' services look here
            reader.control(KM_CONTROL_TAILS)[1] = 0;
            invalidate_l1_cache();
        }
#endif
        // Compute leaves its loop on the end packet (or on the stop flag).
        if (reader.poll(
            [] {
                return cb_pages_reservable_at_back(kCbMessagesIn, 1);
            },
            arguments.wait_limit,
            arguments.wait_limit
        ) == kGaveNone) {
            cb_reserve_back(kCbMessagesIn, 1);
            l1(get_write_ptr(kCbMessagesIn))[0] = kMessagesEnd;
            cb_push_back(kCbMessagesIn, 1);
        }
    }

    // Where a writer's messages go when their rank is not on this island:
    // nowhere (every destination is local). km_blocks.hpp's Blocks takes the others.
    struct LocalOnly {
        // Whether lines for the other card go in blocks, and its lines are handed on.
        static const bool kCrosses = false;

        bool takes(uint32_t) const {
            return false;
        }

        template <typename WriterType>
        uint32_t put(
            WriterType&,
            const km_command_t&,
            uint32_t,
            uint32_t,
            uint32_t,
            uint32_t,
            uint32_t = 0,
            uint32_t = 0
        ) {
            return 0;
        }
    };

    // The outgoing pages a writer has seen and not taken, oldest first, those for one
    // receiver linked: in this CPU's own memory, so none is looked at twice in L1.
    class OutLines {
    public:
        // From page `first` on, of `pages` pages that go round.
        OutLines(uint32_t first, uint32_t pages) :
            first_(first), end_(first), pages_(pages) {
            for (uint8_t& last : last_) {
                last = kMessagesOutNone;
            }
        }

        uint32_t count() const {
            return count_;
        }

        bool empty() const {
            return count_ == 0;
        }

        uint32_t first() const {
            return first_;
        }

        // The page the next add() is for.
        uint32_t end() const {
            return end_;
        }

        // The page at end(), for core `receiver`, for the other card (kAcross) or
        // linked to none (above).
        static const uint32_t kAcross = KM_CORES_MAX;

        void add(uint32_t receiver) {
            const uint32_t page = end_;
            receiver_[page] = receiver <= kAcross ? receiver : kMessagesOutNone;
            next_[page] = kMessagesOutNone;
            gone_[page] = false;
            if (receiver <= kAcross) {
                if (last_[receiver] != kMessagesOutNone) {
                    next_[last_[receiver]] = page;
                }
                last_[receiver] = page;
            }
            end_ = after(end_);
            count_++;
        }

        // Takes the first page; returns the next one for its receiver, or
        // kMessagesOutNone.
        uint32_t take() {
            const uint32_t page = first_;
            first_ = after(first_);
            count_--;
            return unlink(page);
        }

        // Takes page `page`, a take()'s answer, before its turn; returns as take().
        uint32_t take_ahead(uint32_t page) {
            gone_[page] = true;
            return unlink(page);
        }

        // Leaves the first page behind if it was taken before its turn.
        bool skip() {
            if (count_ == 0 || !gone_[first_]) {
                return false;
            }
            first_ = after(first_);
            count_--;
            return true;
        }

    private:
        uint32_t after(uint32_t page) const {
            return page + 1 < pages_ ? page + 1 : 0;
        }

        uint32_t unlink(uint32_t page) {
            const uint32_t receiver = receiver_[page];
            if (receiver != kMessagesOutNone && last_[receiver] == page) {
                last_[receiver] = kMessagesOutNone;
            }
            return next_[page];
        }

        uint32_t first_, end_, pages_, count_ = 0;
        uint8_t last_[KM_CORES_MAX + 1];  // a receiver: its newest page
        uint8_t receiver_[kMessagesOutPages], next_[kMessagesOutPages];
        bool gone_[kMessagesOutPages];
    };

    // Generic writer: each message into its receiver's next free slot; without one into
    // that core's queue in DRAM; another island's to `away`. True: ended.
    template <typename WriterType, typename Away = LocalOnly>
    inline bool messages_writer(
        WriterType& writer, const km_command_t& command, Away away = Away()
    ) {
        const Args& arguments = writer.args();
        const MessagesArgs messages_arguments = messages_args(writer);
        const uint32_t message_bytes = messages_arguments.message_bytes;
        const uint32_t run = command.sequence;
        const uint32_t shift = __builtin_ctz(messages_arguments.cap);
        volatile tt_l1_ptr uint32_t* messages = writer.control(KM_CONTROL_MESSAGES);
        volatile tt_l1_ptr uint32_t*
            writer_flags = (messages + (KM_MESSAGES_FLAGS + kMessagesFlagWriter) / 4);
        volatile tt_l1_ptr uint32_t* returned = messages + KM_MESSAGES_RETURNED / 4;
        const uint32_t returned_address = (
            arguments.control + KM_CONTROL_MESSAGES + KM_MESSAGES_RETURNED
        );
        const InterleavedAddrGen<true> queue_addresses = {
            .bank_base_address = messages_arguments.queue,
            .page_size = kMessagesPageMessages * message_bytes
        };
        const InterleavedAddrGen<true> body_addresses = {
            .bank_base_address = messages_arguments.body,
            .page_size = messages_arguments.body_bytes
        };
        const uint32_t island_first = islands_at(arguments.control).first();
        // a core's flat rank less its core of the card
        const uint32_t offset = islands_at(arguments.control).offset();
        uint32_t taken = 0, sent = 0, where = 0, flag = 0, lost_to = 0;
        uint32_t bodies = 0;
        messages[KM_MESSAGES_SENT / 4] = 0;
        // of the run, for the link's quiet: lines for the other card, lines from it
        volatile tt_l1_ptr uint32_t* across = messages + KM_MESSAGES_SENT / 4 + 1;
        across[0] = across[1] = 0;
        writer_flags[kMessagesFlagBodies] = 0;
        writer_flags[1] = 0;
        writer_flags[0] = run;
        const uint32_t counter_tiles = messages_arguments.counters;
        const MessageRanks message_ranks(
            islands_at(arguments.control), command, counter_tiles
        );
        const uint32_t island_ranks = islands_at(arguments.control).ranks();
#if defined(KM_DELIVER)
        const uint32_t island_here = islands_at(arguments.control).here();
#endif
        if (
            counter_tiles == 0 || counter_tiles > KM_COUNTERS_MAX ||
            message_ranks.ranks_here() == 0
        ) {
            where = kWhereMessagesCounter;
        }
        KM_MSTAMP(const uint32_t stamps = messages_arguments.stamps);
        KM_MSTAMP(uint32_t empty_from = 0);
        SlotsOut slots(
            {
                messages_arguments.slots,
                message_bytes,
                message_ranks.low() - offset,
                message_ranks.ranks_here()
            },
            arguments.me,
            arguments.control + KM_CONTROL_STOP
        );
        const uint64_t wait = static_cast<uint64_t>(arguments.wait_limit) << 10;
        uint64_t moved = wall64();  // when a group last landed, or none was out
        const uint32_t out_end = get_local_cb_interface(kCbMessagesOut).fifo_limit;
        const uint32_t out_base = (
            out_end - get_local_cb_interface(kCbMessagesOut).fifo_size
        );
        const uint32_t out_pages = (out_end - out_base) / message_bytes;
        auto out_page = [&](uint32_t place) {
            return out_base + place * message_bytes;
        };
        // `pages` outgoing pages back to compute; the buffer's pointer goes round only
        // from its very end.
        auto free_pages = [&](uint32_t pages) {
            const uint32_t left = (
                (out_end - get_read_ptr(kCbMessagesOut)) / message_bytes
            );
            if (pages > left) {
                cb_pop_front(kCbMessagesOut, left);
                pages -= left;
            }
            cb_pop_front(kCbMessagesOut, pages);
        };
        // What has landed: counted sent, its pages and bodies compute's again.
        auto settle = [&] {
            if (slots.empty()) {
                moved = wall64();
            } else {
                slots.settle(
                    writer,
                    [&](uint32_t pages, uint32_t left, uint32_t put, uint32_t handed) {
                        moved = wall64();
                        free_pages(pages);
                        sent += pages;
                        KM_MSTAMP(messages_stamp(stamps, kStampTaken, pages));
                        messages[KM_MESSAGES_SENT / 4] = sent;
                        if (left != 0) {  // compute may change a body's L1 again
                            bodies += left;
                            writer_flags[kMessagesFlagBodies] = bodies;
                        }
                        if constexpr (Away::kCrosses) {
                            away.landed(put, handed);
                            across[0] = across[0] + put;
                            across[1] = across[1] + handed;
                        }
                    }
                );
            }
            if constexpr (Away::kCrosses) {
                away.settle(writer, slots);
            }
        };
        // Every group landed and told; false: not within the wait limit.
        auto settle_all = [&] {
            slots.close();
            while (!slots.empty()) {
                invalidate_l1_cache();
                settle();
                if (wall64() - moved > wait) {
                    where = kWhereMessagesFlush;
                    return false;
                }
            }
            return true;
        };
        // The lines `places` from `base` on (the first with its body, `handed`: as in
        // SlotsOut::lines) into `destination`'s queue: one add on a tile reserves them.
        uint32_t ready = 0;  // counter tiles seen READY for this run, a bit each
        auto queue_lines = [&](
            uint32_t destination,
            uint32_t base,
            const uint8_t* places,
            uint32_t lines,
            uint32_t body,
            uint32_t body_bytes,
            uint32_t handed = 0
        ) {
            auto line_at = [&](uint32_t line) {
                return base + places[line] * message_bytes;
            };
            const uint32_t tile = message_ranks.counter_core(offset + destination);
            const uint32_t bit = 1u << (tile - message_ranks.tile_core(0));
            if ((ready & bit) == 0) {
                if (!messages_ready(writer, tile, KM_TAILS_WRITER, run)) {
                    where = kWhereMessagesCounter;
                    return false;
                }
                ready |= bit;
            }
            KM_MSTAMP(messages_stamp(stamps, kStampQueued, lines));
            KM_MSTAMP(const uint32_t reserved_at = wall());
            returned[0] = kMessagesEnd;
            invalidate_l1_cache();  // a fence: the store lands before the answer can
            noc_fast_atomic_increment<noc_mode, true>(
                noc_index,
                write_at_cmd_buf,
                writer.core_noc(
                    tile,
                    arguments.control + KM_CONTROL_TAILS + KM_TAILS_LINE +
                        16 * destination
                ),
                NOC_UNICAST_WRITE_VC,
                lines,
                31,
                false,
                false,
                returned_address
            );
            atomic_return_reset(noc_index, write_at_cmd_buf);
            if (!noc_timeout(writer, [] {
                return ncrisc_noc_nonposted_atomics_flushed(noc_index);
            })) {
                where = kWhereMessagesAtomic;
                return false;
            }
            // On the card the answer can stay away although its count moved.
            if (!noc_timeout(writer, [&] {
                invalidate_l1_cache();
                return returned[0] != kMessagesEnd;
            })) {
                where = kWhereMessagesLost;
                lost_to = destination;
                return false;
            }
            KM_MSTAMP(messages_stamp(stamps, kStampReserve, wall() - reserved_at));
            const uint32_t first_position = returned[0];
            const bool x280 = destination >= KM_X280_RANK_CORE(0);
            auto queue_noc = [&](uint32_t at) -> uint64_t {
                return (
                    x280
                        ? get_noc_addr(
                            messages_arguments.x280_bank & 0xFFFF,
                            messages_arguments.x280_bank >> 16,
                            messages_arguments.x280_queue +
                                ((destination - KM_X280_RANK_CORE(0)) *
                                     messages_arguments.cap +
                                 at) *
                                    message_bytes
                        )
                        : queue_addresses.get_noc_addr(
                            messages_page(destination, at, messages_arguments.cap),
                            at % kMessagesPageMessages * message_bytes
                        )
                );
            };
            const uint32_t mask = messages_arguments.cap - 1;
            const MessageMarks marks(first_position, shift, lines);
            slots.join();
            if (body_bytes != 0) {
                noc_async_write(
                    body,
                    body_addresses.get_noc_addr(messages_body_page(
                        destination, first_position, messages_arguments.cap
                    )),
                    messages_body_lines(body_bytes)
                );
            }
            for (uint32_t line = 0; line < lines; line++) {
                *message_mark_half(line_at(line)) = line == 0 ? 0 : marks(line);
            }
            invalidate_l1_cache();  // a fence: the NoC reads the stored words
            for (uint32_t line = 0; line < lines;) {  // neighbours in one write
                const uint32_t at = (first_position + line) & mask;
                uint32_t most = kMessagesPageMessages - at % kMessagesPageMessages;
                most = most < lines - line ? most : lines - line;
                uint32_t chunk = 1;
                while (chunk < most && places[line + chunk] == places[line] + chunk) {
                    chunk++;
                }
                noc_async_write(line_at(line), queue_noc(at), chunk * message_bytes);
                line += chunk;
            }
            slots.commit(
                line_at(0),
                queue_noc(first_position & mask),
                marks(0),
                x280 ? 0 : messages_bell(writer, destination),
                lines,
                body_bytes != 0,
                handed
            );
            return true;
        };
        // The other card's lines that wait here, a group of them at most, each to its
        // rank as a line of this core's; false: given up.
        auto hand_on = [&] {
            if constexpr (Away::kCrosses) {
                for (uint32_t turn = 0; turn < kSlotsGroupLines && slots.open();) {
                    const uint32_t left = away.waiting();
                    if (left == 0) {
                        break;
                    }
                    const uint32_t base = away.block(), next = away.next();
                    auto receiver = [&](uint32_t line) {
                        const uint32_t word = l1(base + line * message_bytes)[0];
                        return (word & kMessagesOutDestination) - offset;
                    };
                    const uint32_t destination = receiver(next);
                    const uint32_t room = slots.room(destination);
                    uint32_t most = left < kSlotsGroupLines ? left : kSlotsGroupLines;
                    most = room != 0 && room < most ? room : most;
                    uint8_t places[kSlotsGroupLines] = {static_cast<uint8_t>(next)};
                    uint32_t lines = 1;
                    while (lines < most && receiver(next + lines) == destination) {
                        places[lines] = next + lines;
                        lines++;
                    }
                    if (room != 0) {
                        slots.lines(writer, destination, base, places, lines, 0, lines);
                    } else if (!queue_lines(
                        destination, base, places, lines, 0, 0, lines
                    )) {
                        return false;
                    }
                    away.hand(lines);
                    turn += lines;
                }
            }
            return true;
        };
        // A direct line from the outgoing page `source` into its receiver's slot: the
        // line with mark 0, then after its barrier its first 16 bytes with the mark.
        const DirectArea direct{messages_arguments.direct};
        auto direct_write = [&](uint32_t source, uint32_t word, uint32_t& left) {
            const uint32_t entry = word & kMessagesOutEntry;
            const uint32_t out = direct.at(kDirectOut)[entry];
            const uint64_t slot = (
                writer.core_noc(
                    message_ranks.flat_of(out & kDirectRank) - offset,
                    messages_arguments.direct + ((out >> kDirectFarShift) << 4)
                )
            );
            volatile tt_l1_ptr uint32_t* written = direct.at(kDirectWritten, entry);
            const uint32_t body_word = (
                messages_arguments.body_bytes != 0 ? l1(source)[kMessagesBodyWord] : 0
            );
            const uint32_t body_bytes = body_word & kMessagesOutBodyBytes;
            left = body_bytes != 0;
            if (messages_arguments.body_bytes != 0) {
                l1(source)[kMessagesBodyWord] = body_bytes;
            }
            *message_handler_half(source) = (word >> kMessagesOutHandlerShift) & 0xFF;
#if defined(KM_DELIVER)
            const uint32_t to = message_ranks.flat_of(out & kDirectRank);
            if (to - message_ranks.low() >= message_ranks.ranks_here()) {
                if (direct_far_line(
                    writer,
                    to,
                    messages_arguments.direct + ((out >> kDirectFarShift) << 4),
                    source,
                    message_bytes,
                    body_word,
                    messages_mark(*written, 0)
                ) != kGaveNone) {
                    where = kWhereFar;
                    return false;
                }
                *written = *written + 1;
                return true;
            }
#endif
            if (body_bytes != 0) {  // the body, then the line
                noc_async_write(
                    (body_word >> kMessagesOutBodyShift) << 6,
                    slot + message_bytes,
                    messages_body_lines(body_bytes)
                );
            }
            *message_mark_half(source) = 0;
            invalidate_l1_cache();  // a fence: the NoC reads the stored words
            noc_async_write(source, slot, message_bytes);
            if (!noc_timeout(writer, [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            })) {
                where = kWhereMessagesFlush;
                return false;
            }
            *message_mark_half(source) = messages_mark(*written, 0);
            invalidate_l1_cache();
            noc_async_write(source, slot, 16);
            if (!noc_timeout(writer, [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            })) {
                where = kWhereMessagesFlush;
                return false;
            }
            *written = *written + 1;
            return true;
        };

        bool ended = false;
        const uint64_t limit = (
            arguments.idle_limit == 0
                ? ~0ull
                : static_cast<uint64_t>(arguments.idle_limit) << 10
        );
        uint64_t quiet_from = wall64();
        OutLines waiting(
            (get_read_ptr(kCbMessagesOut) - out_base) / message_bytes, out_pages
        );
        // Whether an outgoing line's rank is on another island.
        auto leaves = [&](uint32_t word) {
            return (
                island_ranks != 0 && (word & kMessagesOutDirect) == 0 &&
                (word & kMessagesOutDestination) - island_first >= island_ranks
            );
        };
        [[maybe_unused]] uint64_t held_from = 0;  // a line waits for a block since
        uint32_t quiet_taken = 0;
        uint32_t turns = 0;  // lines to take before the next look at what has landed
        for (uint32_t loop = 0; where == 0 && !ended; loop++) {
            invalidate_l1_cache();
            if (turns == 0 || waiting.empty() || !slots.open()) {
                turns = 0;
                if (writer.stop()) {
                    where = kWhereMessagesStopped;
                    break;
                }
                settle();
                if (!slots.open()) {  // the oldest group lands first
                    if (wall64() - moved > wait) {
                        where = kWhereMessagesFlush;
                    }
                    continue;
                }
                const uint16_t there = (
                    *get_cb_tiles_received_ptr(kCbMessagesOut) -
                    *get_cb_tiles_acked_ptr(kCbMessagesOut)
                );
                while (slots.pages() + waiting.count() < there) {
                    const uint32_t word = l1(out_page(waiting.end()))[0];
                    const uint32_t core = (word & kMessagesOutDestination) - offset;
                    const bool crosses = Away::kCrosses && leaves(word);
                    const bool linked = (
                        (word & kMessagesOutDirect) == 0 && core < KM_CORES_MAX
                    );
                    waiting.add(
                        crosses
                            ? OutLines::kAcross
                            : (linked ? core : OutLines::kAcross + 1)
                    );
                }
                turns = kSlotsGroupLines;
                if constexpr (Away::kCrosses) {
                    if (away.late(taken, out_pages)) {
                        away.leave();
                    }
                }
            }
            if (!hand_on()) {
                break;
            }
            if (!slots.open()) {
                continue;  // those lines took the last group: the oldest lands first
            }
            while (waiting.skip()) {  // it went with an earlier one's queue lines
                slots.page();
                taken++;
            }
            if (waiting.empty()) {
                KM_MSTAMP(if (empty_from == 0) { empty_from = wall() | 1; });
                slots.close();  // nothing more to wait for
                if constexpr (Away::kCrosses) {
                    away.leave();
                }
                const uint32_t next_flag = (
                    slots.empty() && ncrisc_noc_nonposted_writes_flushed(noc_index)
                        ? taken | kMessagesWaiting
                        : taken
                );
                if (next_flag != flag) {
                    flag = next_flag;
                    writer_flags[1] = next_flag;
                }
                if (quiet_taken != taken) {
                    quiet_taken = taken;
                    quiet_from = wall64();
                }
                if ((loop & 15) == 15) {
                    if (wall64() - moved > wait) {
                        where = kWhereMessagesFlush;
                    } else if (wall64() - quiet_from > limit) {
                        where = kWhereMessagesOutbox;
                    }
                }
                continue;
            }
            turns--;
            KM_MSTAMP(if (empty_from != 0) {
                messages_stamp(stamps, kStampOutEmpty, wall() - empty_from);
                empty_from = 0;
            });
            const uint32_t place = waiting.first();
            const uint32_t source = out_page(place);
            const uint32_t outgoing = l1(source)[0];
            if (outgoing == kMessagesEnd) {
                ended = settle_all();
                if (ended) {
                    cb_pop_front(kCbMessagesOut, 1);
                }
                break;
            }
            uint32_t most = kMessagesPacket;
            if constexpr (Away::kCrosses) {
                if (leaves(outgoing)) {
                    const uint32_t room = away.room();
                    most = room < most ? room : most;
                    if (room == 0) {  // both blocks are on their way: what comes from
                        turns = 0;    // there is handed on meanwhile
                        slots.close();
                        if (held_from == 0) {
                            held_from = wall64();
                        } else if (wall64() - held_from > wait) {
                            where = kWhereLinkCredit;
                        }
                        continue;
                    }
                    held_from = 0;
                }
            }
            uint8_t places[kMessagesPacket] = {static_cast<uint8_t>(place)};
            uint32_t behind = waiting.take();  // the next line for the same rank
            taken++;
            flag = taken;
            writer_flags[1] = taken;
            if (outgoing & kMessagesOutDirect) {
                uint32_t left = 0;
                slots.leave();
                if (!direct_write(source, outgoing, left)) {
                    break;
                }
                slots.page(left);
                continue;
            }
            if constexpr (Away::kCrosses) {
                if (leaves(outgoing)) {  // with every line for that card behind it
                    uint32_t lines = 1;
                    while (behind != kMessagesOutNone && lines < most) {
                        places[lines++] = behind;
                        behind = waiting.take_ahead(behind);
                    }
                    away.put(writer, slots, out_base, places, lines, taken);
                    continue;
                }
            }
            uint32_t body = 0, body_bytes = 0;
            if (messages_arguments.body_bytes != 0) {  // the line keeps the bytes only
                const uint32_t body_word = l1(source)[kMessagesBodyWord];
                body = (body_word >> kMessagesOutBodyShift) << 6;
                body_bytes = body_word & kMessagesOutBodyBytes;
                l1(source)[kMessagesBodyWord] = body_bytes;
            }
            // the rank's core of the card (an X280 rank's: its local core); a rank on
            // another island is kMessagesAway above its flat rank, for its link
            const uint32_t flat = outgoing & kMessagesOutDestination;
#if defined(KM_DELIVER)  // an X280 rank: island 0's, delivered from the others
            const bool x280 = flat >= KM_X280_FLAT(0);
            uint32_t destination = (
                x280 ? KM_X280_RANK_CORE(flat - KM_X280_FLAT(0)) : flat - offset
            );
            if (
                island_ranks != 0 &&
                (x280 ? island_here != 0 : flat - island_first >= island_ranks)
            ) {
                destination = kMessagesAway | flat;
            }
#else
            const bool x280 = (
                messages_arguments.x280 != 0 &&
                flat - island_first >= KM_X280_RANK_CORE(0)
            );
            uint32_t destination = x280 ? flat - island_first : flat - offset;
            if (island_ranks != 0 && flat - island_first >= island_ranks && !x280) {
                destination = kMessagesAway | flat;
            }
#endif
            if constexpr (!Away::kCrosses) {
                if ((destination & kMessagesAway) != 0) {
                    lost_to = destination;  // the rank, so its island
                    if (!away.takes(destination)) {
                        where = kWhereMessagesBadDest;  // no link here
                        break;
                    }
                    slots.leave();
                    where = (
                        away.put(
                            writer,
                            command,
                            destination,
                            source,
                            message_bytes,
                            1,
                            body,
                            body_bytes
                        )
                    );
                    if (where != 0) {
                        break;
                    }
                    slots.page(body_bytes != 0);
                    continue;
                }
            }
            // Every waiting line for the same rank goes with it into its free slots, or
            // without one into its queue; a body's line alone, by a stage or the queue.
            const uint32_t stage = (
                KM_MBODIES() && body_bytes != 0 && !x280
                    ? slots.free_stage()
                    : kSlotsStages
            );
            const uint32_t room = (
                !x280 && (body_bytes == 0 || stage != kSlotsStages)
                    ? slots.room(destination)
                    : 0
            );
            most = room != 0 && room < kMessagesPacket ? room : kMessagesPacket;
            uint32_t lines = 1;
            while (
                messages_arguments.body_bytes == 0 && behind != kMessagesOutNone &&
                lines < most
            ) {
                places[lines++] = behind;
                behind = waiting.take_ahead(behind);
            }
            if (room != 0) {
                if (KM_MBODIES() && body_bytes != 0) {
                    slots.put_body(
                        writer,
                        stage,
                        messages_arguments.body_bytes,
                        body,
                        messages_body_lines(body_bytes)
                    );
                    l1(source)[kMessagesBodyWord] =
                        (body_bytes | stage << kMessagesOutBodyShift);
                    invalidate_l1_cache();  // a fence: the NoC reads the stored word
                }
                slots.lines(
                    writer, destination, out_base, places, lines, body_bytes != 0
                );
                continue;
            }
            if (!queue_lines(destination, out_base, places, lines, body, body_bytes)) {
                break;
            }
        }
        slots.leave();
        slots.keep();
        if constexpr (Away::kCrosses) {
            away.keep();
        }
        if (where != 0) {
            messages_gave_up(arguments.control, where, taken, run, lost_to);
            writer.gave_up(kStWriter, kGaveStop, kWhereData, slot(command), run);
            return false;
        }
        return ended;
    }

}  // namespace km

#else
namespace km {

    // A message's body in L1: its address (64-byte aligned) and bytes; 0 bytes: none.
    struct Body {
        uint32_t address = 0;
        uint32_t bytes = 0;

        volatile tt_l1_ptr uint32_t* words() const {
            return l1(address);
        }

        explicit operator bool() const {
            return bytes != 0;
        }
    };

    // Words 1 to kEnd - 1 of a message in L1 into `to`, up to eight loads and then
    // their stores: a store right after its load waits for L1 at every word.
    template <
        uint32_t kEnd,
        uint32_t kFirst = 1,
        uint32_t kWords = (kEnd - kFirst < 8 ? kEnd - kFirst : 8)>
    inline __attribute__((always_inline)) void take_words(
        uint32_t* to, const volatile tt_l1_ptr uint32_t* from
    ) {
        uint32_t held[kWords];
#pragma GCC unroll 8
        for (uint32_t word = 0; word < kWords; word++) {
            held[word] = from[kFirst + word];
        }
#pragma GCC unroll 8
        for (uint32_t word = 0; word < kWords; word++) {
            to[kFirst + word] = held[word];
        }
        if constexpr (kFirst + kWords < kEnd) {
            take_words<kEnd, kFirst + kWords>(to, from);
        }
    }

    // A packet of messages in L1 (the input buffer's page), valid until done().
    struct Packet {
        uint32_t count;
        uint32_t header;  // its byte address (kMessagesHeader)
        uint32_t message_bytes;
        uint32_t* current = nullptr;  // Messages: the handler of the message taken last
#if defined(KM_MESSAGE_PARTS)
        // A handler's group: its messages' places in the packet (the header's order).
        const volatile tt_l1_ptr uint8_t* order = nullptr;
#endif
        uint32_t bodies = 0;  // byte address of message 0's body; a page of body_bytes
        uint32_t body_bytes = 0;
#if defined(KM_MESSAGES_FETCH)
        uint32_t pages = 0;  // slot 0 of a fetch's packet; 0: its messages came by queue
#endif

        explicit operator bool() const {
            return count != 0;
        }

        // The message at place `index` of the packet, whatever its handler.
        const volatile tt_l1_ptr uint32_t* line(uint32_t index) const {
            return l1(l1(header + kMessagesAddresses)[index]);
        }

        // Message `index`; its handler becomes the one forward() and send() keep.
        const volatile tt_l1_ptr uint32_t* operator[](uint32_t index) const {
#if defined(KM_MESSAGE_PARTS)
            index = order != nullptr ? order[index] : index;
#endif
            const volatile tt_l1_ptr uint32_t* message = line(index);
            if (current != nullptr) {
                *current = messages_handler(message[0]);
            }
            return message;
        }

        // The body of message `index` (empty without one), in L1 until done().
        Body body(uint32_t index) const {
#if defined(KM_MESSAGE_PARTS)
            index = order != nullptr ? order[index] : index;
#endif
            if (body_bytes == 0) {
                return {};
            }
            return {bodies + index * body_bytes, line(index)[kMessagesBodyWord]};
        }

#if defined(KM_MESSAGES_FETCH)
        // The pages message `index` was fetched with (empty: it came another way), in
        // L1 until done(). A slot's bytes, whatever the request's.
        Body page(uint32_t index) const {
#if defined(KM_MESSAGE_PARTS)
            index = order != nullptr ? order[index] : index;
#endif
            if (pages == 0) {
                return {};
            }
            const uint32_t slot = line(index)[0] & kMessagesMarkMask;
            return {pages + slot * KM_MESSAGES_FETCH_BYTES, KM_MESSAGES_FETCH_BYTES};
        }
#endif
    };

    // Compute's side of a dynamic run. The body runs on all three threads alike; pack
    // writes the outgoing messages, unpack takes and frees the packets.
    class Messages {
    public:
        template <typename ComputeType>
        Messages(const ComputeType& compute, const km_command_t& command) :
            control_(get_arg_val<uint32_t>(kCArgControl)),
            idle_(get_arg_val<uint32_t>(kCArgIdle)),
            wait_(get_arg_val<uint32_t>(kCArgWait)),
            run_(command.sequence),
            ranks_(
                islands_at(get_arg_val<uint32_t>(kCArgControl)),
                command,
                compute.arg(kMessagesCArgCounters)
            ),
            count_(ranks_.count()),
            x280_(compute.arg(kMessagesCArgX280)),
            rank_(ranks_.rank_of(compute.me())),
            message_bytes_(compute.arg(kMessagesCArgMessage) & 0xFFFF),
            body_bytes_(compute.arg(kMessagesCArgMessage) >> kMessagesCArgBodyShift),
            quota_(compute.arg(kMessagesCArgMaxLive) / share(count_ + x280_)),
            handler_(km::handler(command)),
#if defined(KM_MESSAGE_PARTS)
            command_(command),
#endif
            direct_{rank_ >= count_ ? 0 : compute.arg(kMessagesCArgDirect)},
            seeded_(rank_ >= count_) {
#if defined(KM_MESSAGES_FETCH)
            PACK(({
                fetch_begin(kFetchAsked);
                fetch_begin(kFetchNow);
            }));
            UNPACK((fetch_begin(kFetchFreed)));
#endif
            UNPACK(({
                volatile tt_l1_ptr uint32_t* messages = (
                    l1(control_ + KM_CONTROL_MESSAGES)
                );
                messages[KM_MESSAGES_CONSUMED / 4] = 0;
                messages[KM_MESSAGES_QUOTA / 4] = quota_;
                messages[(KM_MESSAGES_FLAGS + kMessagesFlagCompute) / 4 + 1] = 0;
                messages[(KM_MESSAGES_FLAGS + kMessagesFlagCompute) / 4] = run_;
            }));
        }

        // True until seeded(): the run's own sends go here, once per run and core.
        bool seeding() const {
            return !seeded_;
        }

        void seeded() {
            seeded_ = true;
        }

        // The run's cores (the group without its counter tiles), and this core's.
        uint32_t count() const {
            return count_;
        }

        // The run's X280 ranks: ranks count() to count() + x280() - 1.
        uint32_t x280() const {
            return x280_;
        }

        uint32_t rank() const {
            return rank_;
        }

        // A counter tile: no message comes here; next() returns only the run's end.
        bool counter() const {
            return rank_ >= count_;
        }

        uint32_t quota() const {
            return quota_;
        }

        // Ranks sharing max_live: the RUN's (one dynamic run uses the queues at a
        // time); at least 1.
        static uint32_t share(uint32_t ranks) {
            return ranks != 0 ? ranks : 1u;
        }

        // The handler of the message taken last from a packet; the RUN command's
        // before.
        uint32_t handler() const {
            return handler_;
        }

#if defined(KM_MESSAGE_PARTS)
        // The run's RUN command (its argument words are the program's).
        const km_command_t& command() const {
            return command_;
        }

        // The program's compute argument `index` (after the runtime's dynamic ones).
        uint32_t arg(uint32_t index) const {
            return get_arg_val<uint32_t>(kComputeArgs + kMessagesCArgs + index);
        }
#endif

        // The next packet; empty when the run ended, the stop flag was set or a wait
        // gave up. Unpack waits and tells math and pack.
        Packet next() {
            seeded_ = true;
            uint32_t packet_count = 0, address = 0;
            PACK((ckernel::mailbox_write(
                ckernel::ThreadId::UnpackThreadId,
                pushed_ | (failed_ ? kMessagesWaiting : 0)
            )));
            UNPACK(({
                const uint32_t pack_word = (
                    ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)
                );
                volatile tt_l1_ptr uint32_t* messages = (
                    l1(control_ + KM_CONTROL_MESSAGES)
                );
                volatile tt_l1_ptr uint32_t* compute_flags = (
                    messages + (KM_MESSAGES_FLAGS + kMessagesFlagCompute) / 4
                );
                if (!(pack_word & kMessagesWaiting) && !failed_) {
                    pushed_ = pack_word;
                    compute_flags[1] = pushed_ | kMessagesWaiting;
                    volatile tt_l1_ptr uint32_t* got = (
                        get_cb_tiles_received_ptr(kCbMessagesIn)
                    );
                    const uint32_t code = poll_stop(
                        l1(control_ + KM_CONTROL_STOP),
                        [&] {
                            return (
                                static_cast<uint16_t>(
                                    ckernel::reg_read(
                                        static_cast<uint32_t>(
                                            reinterpret_cast<uintptr_t>(got)
                                        )
                                    ) -
                                    get_local_cb_interface(kCbMessagesIn).tiles_acked
                                ) >= 1
                            );
                        },
                        idle_,
                        0
                    );
                    if (code == kGaveNone) {
                        cb_wait_front(kCbMessagesIn, 1);
                        invalidate_l1_cache();
                        address = ckernel::get_tile_l1_byte_address(kCbMessagesIn, 0);
                        packet_count = l1(address)[0];
                        if (
                            packet_count == kMessagesEnd || packet_count == 0 ||
                            packet_count > kMessagesPacket
                        ) {
                            cb_pop_front(kCbMessagesIn, 1);
                            packet_count = 0;
                        } else {
                            compute_flags[1] = pushed_;
                        }
                    } else {
                        messages_gave_up(
                            control_,
                            code == kGaveStop
                                ? kWhereMessagesStopped
                                : kWhereMessagesNext,
                            0,
                            run_
                        );
                        command_gave_up(
                            control_, kStCompute, code, kWhereCToken, 0, run_
                        );
                    }
                }
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, packet_count);
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, packet_count);
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, address);
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, address);
            }));
            MATH(({
                packet_count = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                address = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
            }));
            PACK(({
                packet_count = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                address = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
            }));
            if (packet_count == 0) {
                PACK((end_marker()));
                return {0, 0, message_bytes_};
            }
            invalidate_l1_cache();  // the page and its messages were written again
            Packet packet{packet_count, address, message_bytes_, &handler_};
            if (body_bytes_ != 0) {
                packet.bodies = (
                    address + kMessagesLines + kMessagesPacket * message_bytes_
                );
                packet.body_bytes = body_bytes_;
                packet_low_ = packet.bodies;
                packet_high_ = packet.bodies + KM_MBODY_PACKET() * body_bytes_;
            }
#if defined(KM_MESSAGES_FETCH)
            packet.pages = l1(address)[kMessagesPages];
#endif
            return packet;
        }

#if defined(KM_MESSAGES_FETCH)
        // The message in hand goes on at this core, handled by `handler`, once `pages`
        // are in L1 (Packet::page). One fetch a message, in place of its forward.
        void fetch(const FetchPages& pages, const uint32_t* message, uint32_t handler) {
            PACK(({
                const uint32_t freed = l1(fetch_area() + kFetchFreed)[1];
                if (!failed_ && (!seeded_ || fetches_ - freed >= kFetchRecordCount)) {
                    fetch_gave_up(pages.first, kFetchMany);
                }
                if (!failed_) {
                    const uint32_t area = fetch_area();
                    fetch_write(
                        l1(
                            area + kFetchRecords +
                            fetches_ % kFetchRecordCount * kFetchHead
                        ),
                        pages
                    );
                    volatile tt_l1_ptr uint32_t* record = (
                        l1(area + fetch_message_at(fetches_, message_bytes_))
                    );
                    fill(record, message);
                    // word 0: its slot where a queue's message has its mark
                    record[0] = (
                        (handler & 0xFF) << kMessagesHandlerShift |
                        fetches_ % KM_MESSAGES_FETCH
                    );
                    if (body_bytes_ != 0) {
                        record[kMessagesBodyWord] = 0;  // its body stays behind
                    }
                    fetch_count(kFetchAsked, ++fetches_);
                }
            }));
        }

        // The same, keeping the handler of the message being handled.
        void fetch(const FetchPages& pages, const uint32_t* message) {
            fetch(pages, message, handler_);
        }

#if !defined(KM_MESSAGE_PARTS)  // the reader may be loading a part, waiting for compute
        // `pages` in L1 now: compute waits for them. Its slot is its own, valid until
        // the next call. 0 bytes: the run gave up.
        Body fetch_now(const FetchPages& pages) {
            uint32_t address = 0;
            now_++;
            PACK(({
                if (!failed_) {
                    fetch_write(l1(fetch_area() + kFetchNowRead), pages);
                }
                fetch_count(kFetchNow, now_);
            }));
            UNPACK(({
                const volatile tt_l1_ptr uint32_t* taken = (
                    l1(fetch_area() + kFetchTaken)
                );
                const uint32_t code = poll_stop(
                    l1(control_ + KM_CONTROL_STOP),
                    [&] {
                        return taken[0] == run_ && taken[1] == now_;
                    },
                    idle_,
                    0
                );
                if (code == kGaveNone) {
                    address = (
                        fetch_area() + fetch_pages_at(message_bytes_) +
                        KM_MESSAGES_FETCH * KM_MESSAGES_FETCH_BYTES
                    );
                } else {
                    messages_gave_up(
                        control_,
                        code == kGaveStop ? kWhereMessagesStopped : kWhereMessagesFetch,
                        pages.first,
                        run_,
                        kFetchLate
                    );
                    command_gave_up(control_, kStCompute, code, kWhereCToken, 0, run_);
                }
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, address);
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, address);
            }));
            MATH((address = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
            PACK((address = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
            invalidate_l1_cache();  // the slot was written again
            failed_ = failed_ || address == 0;
            return {address, address == 0 ? 0u : uint32_t{KM_MESSAGES_FETCH_BYTES}};
        }
#endif
#endif

        // The message (message_bytes / 4 words, word 0 the runtime's) goes on at rank
        // `destination` of the group, keeping the handler of the message being handled.
        void forward(uint32_t destination, const uint32_t* message) {
            forward(destination, message, handler_);
        }

        // The same, handled by `handler` there (one of the program's dynamic handlers).
        void forward(uint32_t destination, const uint32_t* message, uint32_t handler) {
            if (!reaches(destination)) {
                return;
            }
            PACK(({
                if (!failed_) {
                    push_out(header(destination, handler), message, 0);
                }
            }));
        }

        // Pack: the L1 words of a message to rank `destination`, written in place from
        // word 1 on and sent by commit(); nullptr once the run is given up.
        volatile tt_l1_ptr uint32_t* reserve(uint32_t destination) {
            return !failed_ && reaches(destination) ? free_line() : nullptr;
        }

        // Pack: the message of the last reserve() goes to `destination`, handled by
        // `handler` there; one that is never committed is never seen.
        void commit(uint32_t destination, uint32_t handler) {
            push_line(header(destination, handler));
        }

        // The same with `body` (L1, 64-byte aligned, at most the program's body bytes)
        // beside it. A body of the packet in hand: done() waits for it to leave.
        void forward(
            uint32_t destination,
            const uint32_t* message,
            uint32_t handler,
            const Body& body
        ) {
            if (!reaches(destination) || !body_fits(body)) {
                return;
            }
            // Another buffer: the call returns once the body has left it.
            const bool held = (
                body.address >= packet_low_ && body.address < packet_high_
            );
            // Every thread's writes to the body are in L1 before pack hands it over.
            UNPACK(({
                __sync_synchronize();
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1);
            }));
            MATH(({
                __sync_synchronize();
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1);
            }));
            PACK(({
                (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
                if (!failed_) {
                    push_out(
                        ranks_.flat_of(destination) |
                            (handler & 0xFF) << kMessagesOutHandlerShift,
                        message,
                        body.bytes | (body.address >> 6) << kMessagesOutBodyShift
                    );
                    bodies_++;
                    if (!held) {
                        wait_bodies();
                    }
                }
                ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 1);
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, 1);
            }));
            UNPACK(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
            MATH(((void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
        }

        void forward(uint32_t destination, const uint32_t* message, const Body& body) {
            forward(destination, message, handler_, body);
        }

        // The message goes on at rank `destination` through this core's slot there, a
        // declared pair: false, and nothing sent, while the slot holds the last one.
        bool direct(uint32_t destination, const uint32_t* message) {
            return direct(destination, message, handler_);
        }

        // The same, handled by `handler` there.
        bool direct(uint32_t destination, const uint32_t* message, uint32_t handler) {
            uint32_t went = 0;
            PACK(({
                went = direct_out(destination, message, handler, 0);
                ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, went);
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, went);
            }));
            UNPACK((went = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
            MATH((went = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
            return went != 0;
        }

        // The same with `body` beside it (as forward with a body): true once the body
        // has left; false, and nothing sent, while the slot is busy.
        bool direct(
            uint32_t destination,
            const uint32_t* message,
            uint32_t handler,
            const Body& body
        ) {
            if (!body_fits(body)) {
                return false;
            }
            uint32_t went = 0;
            UNPACK(({
                __sync_synchronize();
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1);
            }));
            MATH(({
                __sync_synchronize();
                ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1);
            }));
            PACK(({
                (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
                went = (
                    direct_out(
                        destination,
                        message,
                        handler,
                        body.bytes | (body.address >> 6) << kMessagesOutBodyShift
                    )
                );
                if (went != 0) {
                    wait_body();
                }
                ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, went);
                ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, went);
            }));
            UNPACK((went = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
            MATH((went = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
            return went != 0;
        }

        bool direct(uint32_t destination, const uint32_t* message, const Body& body) {
            return direct(destination, message, handler_, body);
        }

        // The message ends here: one send returns to this core's quota.
        void consume() {
            quota_++;
        }

        // Takes `units` (at most quota()) out of this core's quota: the message in hand
        // tells the core it goes to, which consume()s as many more.
        void take(uint32_t units) {
            quota_ -= units;
        }

        // Pack: gives the run up, by a kWhereMessages* code of the program's own.
        void give_up(uint32_t where, uint32_t position, uint32_t seen) {
            failed_ = true;
            messages_gave_up(control_, where, position, run_, seen);
            command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_);
        }

        // A new message at rank `destination`; false when this core has no quota left.
        bool send(uint32_t destination, const uint32_t* message) {
            return send(destination, message, handler_);
        }

        // The same, handled by `handler` there.
        bool send(uint32_t destination, const uint32_t* message, uint32_t handler) {
            if (quota_ == 0) {
                return false;
            }
            quota_--;
            forward(destination, message, handler);
            return true;
        }

        // The same with `body` beside it (as forward with a body).
        bool send(
            uint32_t destination,
            const uint32_t* message,
            uint32_t handler,
            const Body& body
        ) {
            if (quota_ == 0) {
                return false;
            }
            quota_--;
            forward(destination, message, handler, body);
            return true;
        }

        bool send(uint32_t destination, const uint32_t* message, const Body& body) {
            return send(destination, message, handler_, body);
        }

        // A class's send (self.send in lines): with no quota left the run is given up
        // (kWhereMessagesQuota, the destination), never a message dropped unseen.
        void send_or_give_up(uint32_t destination, const uint32_t* message) {
            send_or_give_up(destination, message, handler_);
        }

        void send_or_give_up(
            uint32_t destination, const uint32_t* message, uint32_t handler
        ) {
            if (failed_ || send(destination, message, handler)) {
                return;
            }
            failed_ = true;
            PACK((messages_gave_up(control_, kWhereMessagesQuota, destination, run_)));
            PACK((
                command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_)
            ));
        }

        // The same with `body` beside it (as send with a body).
        void send_or_give_up(
            uint32_t destination,
            const uint32_t* message,
            uint32_t handler,
            const Body& body
        ) {
            if (failed_ || send(destination, message, handler, body)) {
                return;
            }
            failed_ = true;
            PACK((messages_gave_up(control_, kWhereMessagesQuota, destination, run_)));
            PACK((
                command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_)
            ));
        }

        void send_or_give_up(
            uint32_t destination, const uint32_t* message, const Body& body
        ) {
            send_or_give_up(destination, message, handler_, body);
        }

        // The packet's page is free once its bodies sent on have left; CONSUMED counts
        // its messages.
        void done(const Packet& packet) {
            MATH((ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 1)));
            PACK(({
#if defined(KM_MESSAGES_FETCH)
                __sync_synchronize();  // its requests are counted before CONSUMED is
#endif
                if (body_bytes_ != 0 && !failed_) {
                    wait_bodies();
                }
                ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 1);
            }));
            UNPACK(({
                (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
                (void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
#if defined(KM_MESSAGES_FETCH)
                if (packet.pages != 0) {  // every thread has left its slots
                    fetches_ += packet.count;
                    fetch_count(kFetchFreed, fetches_);
                }
#endif
                cb_pop_front(kCbMessagesIn, 1);
                consumed_ += packet.count;
                volatile tt_l1_ptr uint32_t* messages = (
                    l1(control_ + KM_CONTROL_MESSAGES)
                );
                messages[KM_MESSAGES_CONSUMED / 4] = consumed_;
                messages[KM_MESSAGES_QUOTA / 4] = quota_;
            }));
        }

        // Waits for the stop flag (the idle limit its timeout): a body that stalls.
        bool wait_stop() const {
            return poll_stop(
                l1(control_ + KM_CONTROL_STOP),
                [] {
                    return false;
                },
                idle_,
                0
            ) == kGaveStop;
        }

    private:
#if defined(KM_MESSAGES_FETCH)
        // This CPU's view of the fetches' area (pack's and unpack's: buffer pointers).
        static uint32_t fetch_area() {
            uint32_t area = 0;
            PACK((area = get_local_cb_interface(kCbMessagesFetch).fifo_wr_ptr));
            UNPACK((area = get_local_cb_interface(kCbMessagesFetch).fifo_rd_ptr));
            return area << cb_addr_shift;
        }

        // A line of this CPU's in the area: its count 0, then the run it counts for.
        void fetch_begin(uint32_t line) const {
            volatile tt_l1_ptr uint32_t* words = l1(fetch_area() + line);
            words[1] = 0;
            __sync_synchronize();
            words[0] = run_;
        }

        // The line's count, after every store before it.
        static void fetch_count(uint32_t line, uint32_t count) {
            __sync_synchronize();
            l1(fetch_area() + line)[1] = count;
            __sync_synchronize();
        }

        static void fetch_write(
            volatile tt_l1_ptr uint32_t* request, const FetchPages& pages
        ) {
            request[0] = pages.tensor;
            request[1] = pages.bytes;
            request[2] = pages.first;
            request[3] = pages.count;
        }

        // Pack: the run given up for a fetch the program may not make.
        void fetch_gave_up(uint32_t page, uint32_t why) {
            failed_ = true;
            messages_gave_up(control_, kWhereMessagesFetch, page, run_, why);
            command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_);
        }
#endif

        // Pack: a direct line to `destination` with `body` (bytes, address / 64 above;
        // 0: none) when its slot is free. 1: it went; 0: busy, or the run given up.
        uint32_t direct_out(
            uint32_t destination,
            const uint32_t* message,
            uint32_t handler,
            uint32_t body
        ) {
            const uint32_t entry = (
                destination < count_ ? direct_.find(destination) : kDirectNone
            );
            if (failed_) {
                return 0;
            }
            if (entry == kDirectNone) {
                failed_ = true;
                messages_gave_up(control_, kWhereMessagesDirect, destination, run_);
                command_gave_up(
                    control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_
                );
                return 0;
            }
            volatile tt_l1_ptr uint32_t* sends = direct_.at(kDirectSent, entry);
            if (direct_.at(kDirectCredit, 4 * entry)[0] != *sends) {
                return 0;
            }
            push_out(
                kMessagesOutDirect | entry |
                    (handler & 0xFF) << kMessagesOutHandlerShift,
                message,
                body
            );
            if (failed_) {
                return 0;
            }
            *sends = *sends + 1;
            return 1;
        }

        // False, and the run given up (reason body), when `body` cannot be sent.
        bool body_fits(const Body& body) {
            if (
                body.bytes != 0 && body.bytes <= body_bytes_ &&
                body.address % 64 == 0 &&
                (body.address >> 6) >> (32 - kMessagesOutBodyShift) == 0
            ) {
                return true;
            }
            failed_ = true;
            PACK((messages_gave_up(control_, kWhereMessagesBody, body.bytes, run_)));
            PACK((
                command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_)
            ));
            return false;
        }

        // False, and the run given up, when rank `destination` is no core of the group
        // and no X280 rank.
        bool reaches(uint32_t destination) {
            if (destination < count_ + x280_) {
                return true;
            }
            failed_ = true;
            PACK(
                (messages_gave_up(control_, kWhereMessagesBadDest, destination, run_))
            );
            PACK((
                command_gave_up(control_, kStCompute, kGaveStop, kWhereCOutput, 0, run_)
            ));
            return false;
        }

        // Pack: a message's words into L1, eight loads and eight stores at a time; the
        // caller writes word 0 after. A message is whole lines of 16 words.
        void fill(volatile tt_l1_ptr uint32_t* to, const uint32_t* message) const {
            const uint32_t* end = message + message_bytes_ / 4;
            for (; message != end; message += 8, to += 8) {
                const uint32_t a = message[0], b = message[1], c = message[2];
                const uint32_t d = message[3], e = message[4], f = message[5];
                const uint32_t g = message[6], h = message[7];
                to[0] = a;
                to[1] = b;
                to[2] = c;
                to[3] = d;
                to[4] = e;
                to[5] = f;
                to[6] = g;
                to[7] = h;
            }
        }

        // Pack: one outgoing message, word 0 the destination core and the handler; in a
        // program with bodies word 1 is `body` (bytes, address / 64 above; 0: none).
        void push_out(uint32_t destination, const uint32_t* message, uint32_t body) {
            volatile tt_l1_ptr uint32_t* outgoing = free_line();
            if (outgoing == nullptr) {
                return;
            }
            fill(outgoing, message);
            if (body_bytes_ != 0) {
                outgoing[kMessagesBodyWord] = body;
            }
            push_line(destination);
        }

        // Pack: word 0 of a message to rank `destination`: its core and the handler.
        uint32_t header(uint32_t destination, uint32_t handler) const {
            return (
                (
                    destination < count_ ? ranks_.flat_of(destination)
#if defined(KM_DELIVER)  // island 0's X280 ranks, from every island
                                         : KM_X280_FLAT(destination - count_)
#else
                                         : islands_at(control_).first() +
                            KM_X280_RANK_CORE(destination - count_)
#endif
                ) |
                (handler & 0xFF) << kMessagesOutHandlerShift
            );
        }

        // Pack: the page the next message is written in.
        volatile tt_l1_ptr uint32_t* line() const {
            return (
                l1(get_local_cb_interface(kCbMessagesOut).fifo_wr_ptr << cb_addr_shift)
            );
        }

        // Pack: that page once it is free; nullptr when the run was given up.
        volatile tt_l1_ptr uint32_t* free_line() {
            return page_free() ? line() : nullptr;
        }

        // Pack: that page, written from word 1 on, to the writer with its word 0.
        void push_line(uint32_t header) {
            line()[0] = header;
            __sync_synchronize();  // the message is in L1 before the push
            cb_push_back(kCbMessagesOut, 1);
            pushed_++;
        }

        // Pack: one more body pushed, and the wait until every one has been written.
        void wait_body() {
            bodies_++;
            wait_bodies();
        }

        // Pack: waits until the writer has written every body pushed so far.
        void wait_bodies() {
            volatile tt_l1_ptr uint32_t* writer_flags = (
                l1(
                    control_ + KM_CONTROL_MESSAGES + KM_MESSAGES_FLAGS + kMessagesFlagWriter
                )
            );
            const uint32_t code = poll_stop(
                l1(control_ + KM_CONTROL_STOP),
                [&] {
                    return (
                        writer_flags[0] == run_ &&
                        static_cast<int32_t>(
                            writer_flags[kMessagesFlagBodies] - bodies_
                        ) >= 0
                    );
                },
                wait_,
                0
            );
            if (code != kGaveNone) {
                failed_ = true;
                messages_gave_up(control_, kWhereMessagesBody, bodies_, run_);
                command_gave_up(control_, kStCompute, code, kWhereCOutput, 0, run_);
            }
        }

        // Pack: the writer leaves its loop on this message.
        void end_marker() {
            if (!page_free()) {
                return;
            }
            line()[0] = kMessagesEnd;
            __sync_synchronize();  // the message is in L1 before the push
            cb_push_back(kCbMessagesOut, 1);
        }

        // Pack: whether an outgoing page is free.
        static bool page_is_free() {
            const uint16_t used = (
                static_cast<uint16_t>(
                    get_local_cb_interface(kCbMessagesOut).tiles_received -
                    ckernel::reg_read(
                        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
                            get_cb_tiles_acked_ptr(kCbMessagesOut)
                        ))
                    )
                )
            );
            return get_local_cb_interface(kCbMessagesOut).fifo_num_pages - used >= 1;
        }

        // Pack: a free outgoing page. The wait is a call, so that a send has none of
        // its cost, nor its code, while pages are free.
        bool page_free() {
            if (!page_is_free() && !page_waited()) {
                return false;
            }
            cb_reserve_back(kCbMessagesOut, 1);
            return true;
        }

        // The wait for one (with a timeout, observes the stop flag).
        __attribute__((noinline)) bool page_waited() {
            const uint32_t code = poll_stop(
                l1(control_ + KM_CONTROL_STOP),
                [] {
                    return page_is_free();
                },
                wait_,
                0
            );
            if (code != kGaveNone) {
                failed_ = true;
                messages_gave_up(control_, kWhereMessagesOutPage, pushed_, run_);
                command_gave_up(control_, kStCompute, code, kWhereCOutput, 0, run_);
                return false;
            }
            return true;
        }

        uint32_t control_;
        uint32_t idle_;
        uint32_t wait_;
        uint32_t run_;
        MessageRanks ranks_;
        uint32_t count_;
        uint32_t x280_;
        uint32_t rank_;
        uint32_t message_bytes_;
        uint32_t body_bytes_;
        uint32_t quota_;
        uint32_t handler_;
#if defined(KM_MESSAGE_PARTS)
        const km_command_t& command_;
#endif
        DirectArea direct_;
        bool seeded_;
        uint32_t pushed_ = 0;
        uint32_t consumed_ = 0;
        uint32_t bodies_ = 0;                        // pack: bodies pushed in this run
        uint32_t packet_low_ = 0, packet_high_ = 0;  // the packet in hand's bodies
#if defined(KM_MESSAGES_FETCH)
        uint32_t fetches_ = 0;  // pack: requests written; unpack: requests freed
        uint32_t now_ = 0;      // the waiting form's requests
#endif
        bool failed_ = false;
    };

#if defined(KM_MESSAGE_PARTS)
    // What the runtime's compute hands a handler's part: km_message(messages, packet).
    struct MessageCall {
        Messages* messages;
        Packet* packet;
    };
#endif

}  // namespace km
#endif
