// Messages between two cards: a rank's writer gathers its lines for the other card in
// blocks; its partner there, the rank at the same place, hands them on to their ranks.
#pragma once

#include <stdint.h>

#include "../core/km_core.hpp"
#include "../links/km_links_a_core.hpp"
#include "km_messages.hpp"

// The program's own reader and writer arguments before BlocksArgs (the same count on
// both; 0: BlocksArgs right after MessagesArgs).
#if !defined(KM_LINK_ARGS_AFTER)
#define KM_LINK_ARGS_AFTER 0
#endif

namespace km {

    // A block: whole lines of one rank, in one packet of a link.
    constexpr uint32_t kBlockBytes = 2048;
    constexpr uint32_t kBlockSlots = 2;  // blocks a rank has on their way, at most

    // A rank's area, after its slots (km_slots.hpp): byte offsets in it, the same on
    // both cards. Its counts run on over the load's runs.
    constexpr uint32_t kBlocksArrived = 0;  // word s: the lines landed in slot s
    constexpr uint32_t kBlocksCredit = 16;  // a byte: blocks of ours handed on there
    constexpr uint32_t kBlocksCounts = 32;  // blocks sent, and blocks handed on
    constexpr uint32_t kBlocksWords = 64;   // what a small write leaves from
    constexpr uint32_t kBlocksIn = 1088;    // the partner's blocks, a slot each
    constexpr uint32_t kBlocksRankBytes = kBlocksIn + kBlockSlots * kBlockBytes;
    static_assert(kBlocksWords + 16 * kSlotsWords == kBlocksIn, "words, then blocks");

    // A link CPU's region on its link core: byte offsets, `r` a rank's place among the
    // link's. The host writes the far places; everything else starts as zero.
    constexpr uint32_t kLinkReady = 0x000;     // word r: a byte a slot, a block's lines
    constexpr uint32_t kLinkTaken = 0x200;     // byte r: blocks rank r handed on
    constexpr uint32_t kLinkFarTaken = 0x280;  // the same of the ranks across
    constexpr uint32_t kLinkGiven = 0x300;     // of those, what rank r was told
    constexpr uint32_t kLinkShown = 0x380;     // of kLinkTaken, what went across
    constexpr uint32_t kLinkTables = 0x400;    // two copies of it, to send from
    constexpr uint32_t kLinkReport = 0x500;    // {run | quiet, in, out, version}
    constexpr uint32_t kLinkFarReport = 0x510;
    constexpr uint32_t kLinkGave = 0x520;  // first give-up: where, position, run, word
    constexpr uint32_t kLinkOther = 0x530;  // CPU 0 of core 0: another link's, its where
    constexpr uint32_t kLinkStarted = 0x538;    // there, byte l: link l's run, mod 256
    constexpr uint32_t kLinkServed = 0x540;     // the last RUN served (its sequence)
    constexpr uint32_t kLinkFound = 0x550;      // counter tile 0's ready line, as read
    constexpr uint32_t kLinkReportOut = 0x560;  // the report as it leaves
    constexpr uint32_t kLinkPeer = 0x570;       // the far link core, x | y << 16
    constexpr uint32_t kLinkFar = 0x580;        // word r: the place of rank r's partner
    constexpr uint32_t kLinkWords = 0x780;      // what a small write leaves from
    constexpr uint32_t kLinkLines = 0xB80;      // ranks' lines as read, a batch of them
    constexpr uint32_t kLinkBatch = 16;
    constexpr uint32_t kLinkLineBytes = KM_MESSAGES_GAVE - KM_MESSAGES_SENT;
    constexpr uint32_t kLinkHeaders = 0x1280;  // a slot of rank r each, then two more
    constexpr uint32_t kLinkHeaderBytes = 64;
    constexpr uint32_t kLinkRanksMost = 128;
    constexpr uint32_t kLinkQuietBit = 1u << 31;  // of a report's word 0
    static_assert(kLinkFar + 4 * kLinkRanksMost == kLinkWords, "a word a rank");
    static_assert(
        kLinkLines + kLinkBatch * kLinkLineBytes <= kLinkHeaders, "the lines' room"
    );

    // Where the blocks of a region of `ranks` ranks begin, and its bytes.
    inline uint32_t link_blocks(uint32_t ranks) {
        return kLinkHeaders + (kBlockSlots * ranks + 2) * kLinkHeaderBytes;
    }

    inline uint32_t link_region_bytes(uint32_t ranks) {
        return link_blocks(ranks) + kBlockSlots * ranks * kBlockBytes;
    }

    // Reader and writer program arguments after MessagesArgs and the program's own
    // KM_LINK_ARGS_AFTER. Link l is CPU l % 2 of link core l / 2 (kLinksACore).
    struct BlocksArgs {
        uint32_t core;    // link core 0 in the core table
        uint32_t region;  // L1 address there of its first CPU's region
        uint32_t stride;  // the next CPU's: region + stride
        uint32_t links;   // rank i's is link i % links, its place there i / links
    };

    constexpr uint32_t kBlocksArgs = sizeof(BlocksArgs) / 4;

    // The message ranks link `link` of `links` serves, of `ranks` on this card.
    inline uint32_t link_ranks(uint32_t ranks, uint32_t link, uint32_t links) {
        return (ranks + links - 1 - link) / links;
    }

}  // namespace km

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    template <typename CoreType>
    inline BlocksArgs blocks_args(const CoreType& core) {
        BlocksArgs blocks_arguments;
        uint32_t* words = &blocks_arguments.core;
        for (uint32_t index = 0; index < kBlocksArgs; index++) {
            words[index] = core.arg(kMessagesArgs + KM_LINK_ARGS_AFTER + index);
        }
        return blocks_arguments;
    }

    // The address of a rank's area, on this card and on the other.
    inline uint32_t blocks_area(const MessagesArgs& arguments) {
        return (SlotsArea(arguments.slots, arguments.message_bytes, 0, 1).stages());
    }

    // A writer's side: the open block, lying in this rank's slot on its link core, and
    // the partner's blocks, whose lines this writer hands on.
    class Blocks {
    public:
        static const bool kCrosses = true;

        template <typename WriterType>
        Blocks(const WriterType& writer, const km_command_t& command) :
            link_(blocks_args(writer)),
            message_bytes_(messages_args(writer).message_bytes),
            lines_(kBlockBytes / message_bytes_),
            area_(blocks_area(messages_args(writer))),
            small_(area_ + kBlocksWords, writer.args().control + KM_CONTROL_STOP) {
            const Islands view = islands_at(writer.args().control);
            const MessageRanks ranks(view, command, messages_args(writer).counters);
            const uint32_t rank = view.offset() + writer.args().me - ranks.low();
            const uint32_t link = rank % link_.links;
            place_ = rank / link_.links;
            core_ = link_.core + link / kLinksACore;
            region_ = link_.region + link % kLinksACore * link_.stride;
            blocks_ = (
                region_ + link_blocks(link_ranks(ranks.ranks_here(), link, link_.links))
            );
            sent_ = told_ = l1(area_ + kBlocksCounts)[0];
            handed_ = freed_ = l1(area_ + kBlocksCounts)[1];
        }

        // The lines the open block still takes; 0: both slots are on their way.
        uint32_t room() const {
            if (fill_ == 0 && static_cast<uint8_t>(sent_ - credit()) >= kBlockSlots) {
                return 0;
            }
            return lines_ - fill_;
        }

        // The pages `places` from `base` on (room() of them at most) into the open
        // block, as writes of the slots' open group; `taken`: the pages before them.
        template <typename CoreType>
        void put(
            const CoreType& core,
            SlotsOut& slots,
            uint32_t base,
            const uint8_t* places,
            uint32_t count,
            uint32_t taken
        ) {
            if (fill_ == 0) {
                opened_ = taken;
            }
            slots.join();
            for (uint32_t line = 0; line < count;) {  // neighbours in one write
                uint32_t chunk = 1;
                while (
                    line + chunk < count && places[line + chunk] == places[line] + chunk
                ) {
                    chunk++;
                }
                noc_async_write(
                    base + places[line] * message_bytes_,
                    core.core_noc(
                        core_,
                        blocks_ +
                            (place_ * kBlockSlots + sent_ % kBlockSlots) * kBlockBytes +
                            fill_ * message_bytes_
                    ),
                    chunk * message_bytes_
                );
                fill_ += chunk;
                line += chunk;
            }
            put_ += count;
            slots.crossed(count);
            if (fill_ == lines_) {
                leave();
            }
        }

        // The open block takes no more: it goes once its lines are on the link core.
        void leave() {
            if (fill_ != 0) {
                out_[sent_ % kBlockSlots] = {put_, fill_};
                sent_++;
                fill_ = 0;
            }
        }

        // Whether the open block has waited for more while `taken` - its first turn's
        // pages went by: as many as compute can have written before it.
        bool late(uint32_t taken, uint32_t pages) const {
            return fill_ != 0 && taken - opened_ >= pages;
        }

        // What has landed of the slots' groups: lines put here, and lines handed on.
        void landed(uint32_t put, uint32_t handed) {
            put_landed_ += put;
            lines_landed_ += handed;
        }

        // The blocks whose lines have all landed: told to the link core, and those
        // handed on given back.
        template <typename CoreType>
        void settle(const CoreType& core, SlotsOut& slots) {
            while (
                told_ != sent_ && reached(put_landed_, out_[told_ % kBlockSlots].end)
            ) {
                const uint32_t slot = told_++ % kBlockSlots;
                const uint32_t to = region_ + kLinkReady + 4 * place_ + slot;
                slots.leave();
                small_.byte(core.core_noc(core_, to), to, out_[slot].lines);
            }
            while (
                freed_ != handed_ &&
                reached(lines_landed_, in_end_[freed_ % kBlockSlots])
            ) {
                freed_++;
                const uint32_t to = region_ + kLinkTaken + place_;
                slots.leave();
                small_.byte(core.core_noc(core_, to), to, freed_);
            }
        }

        // The lines of the partner's oldest block not handed on; 0: none has landed.
        // Its count is an atomic's, which no write counter shows: looked at every time.
        uint32_t waiting() {
            if (in_lines_ == 0) {
                volatile tt_l1_ptr uint32_t*
                    landed = (l1(area_ + kBlocksArrived) + handed_ % kBlockSlots);
                in_lines_ = *landed;
                if (in_lines_ != 0) {
                    *landed = 0;  // the slot's next block comes after its credit
                    in_next_ = 0;
                }
            }
            return in_lines_ - in_next_;
        }

        // That block's address; its first line not handed on; `count` more are.
        uint32_t block() const {
            return area_ + kBlocksIn + handed_ % kBlockSlots * kBlockBytes;
        }

        uint32_t next() const {
            return in_next_;
        }

        void hand(uint32_t count) {
            in_next_ += count;
            lines_handed_ += count;
            if (in_next_ == in_lines_) {
                in_end_[handed_ % kBlockSlots] = lines_handed_;
                handed_++;
                in_lines_ = in_next_ = 0;
            }
        }

        // The run's end: every block has left and is handed on.
        void keep() const {
            l1(area_ + kBlocksCounts)[0] = sent_;
            l1(area_ + kBlocksCounts)[1] = handed_;
            invalidate_l1_cache();
        }

    private:
        struct Left {
            uint32_t end, lines;  // the lines put here up to its last, and its own
        };

        static bool reached(uint32_t count, uint32_t end) {
            return static_cast<int32_t>(count - end) >= 0;
        }

        uint8_t credit() const {
            return (
                *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                    l1(area_ + kBlocksCredit)
                )
            );
        }

        const BlocksArgs link_;
        const uint32_t message_bytes_, lines_, area_;
        SmallWrites small_;
        uint32_t place_, core_, region_, blocks_;
        uint32_t sent_, told_, fill_ = 0, opened_ = 0;
        uint32_t put_ = 0, put_landed_ = 0;
        Left out_[kBlockSlots] = {};
        uint32_t handed_, freed_, in_lines_ = 0, in_next_ = 0;
        uint32_t lines_handed_ = 0, lines_landed_ = 0;
        uint32_t in_end_[kBlockSlots] = {};
    };

}  // namespace km
#endif
