// An ordered run (KM_ORDERED): what a core knows of the commands the others have left.
// A core has left a command when its three kernels are done and its writes have landed.
#pragma once

#include <stdint.h>

#include "km_command.hpp"
#include "km_core.hpp"

#if KM_ORDERED && !defined(COMPILE_FOR_TRISC)

namespace km {

    // Words of KM_CONTROL_BOUND's slot, of this core: the reader has looked at every
    // command up to kPlacePassed and took kPlaceTaken last; it has left kPlaceLeft.
    constexpr uint32_t kPlacePassed = 1;
    constexpr uint32_t kPlaceTaken = 2;
    constexpr uint32_t kPlaceLeft = 3;

    inline uint32_t left_word(uint32_t control, uint32_t sequence, uint32_t depth) {
        return control + KM_CONTROL_DONE + sequence % depth * 16 + kDoneAll * 4;
    }

    // The last core out of `command`: the word at every row's first core, landed.
    inline bool tell_left(const Core& core, const km_command_t& command) {
        const Args& arguments = core.args();
        const uint32_t from = (
            arguments.control + KM_CONTROL_OUT + 16 * kOutAck + kDoneAll * 4
        );
        const uint32_t step = arguments.row != 0 ? arguments.row : arguments.workers;
        const uint32_t to = (
            left_word(arguments.control, command.sequence, arguments.depth)
        );
        *l1(from) = command.sequence;
        for (uint32_t head = 0; head < arguments.workers; head += step) {
            noc_async_write(from, core.core_noc(head, to), 4);
        }
        return core.flushed(kFlushWrites, kStWriter);
    }

    // Before the first command: those that would come before it count as left.
    inline void left_begin(uint32_t control, uint32_t depth) {
        for (uint32_t back = 1; back <= depth; back++) {
            const uint32_t before = sequence_before(KM_SEQUENCE_FIRST, back);
            *l1(left_word(control, before, depth)) = before;
        }
    }

    // A mover of command `own` waits (`limit`, 0: none) until every core has left the
    // one `back` before it: its writes are done, what it read is free. False: gave up.
    __attribute__((noinline)) inline bool wait_left(
        const Core& core, uint32_t own, uint32_t back, uint32_t limit
    ) {
        const Args& arguments = core.args();
        if (back >= arguments.depth) {  // its slot has been given again since
            return true;
        }
        const uint32_t sequence = sequence_before(own, back);
        // The slot's word may be as old as the run, so it is asked for by name: this
        // command or the next one there, for none later is given before `own` ends.
        const uint32_t later = sequence_in_slot(sequence, arguments.depth);
#if defined(COMPILE_FOR_BRISC)
        constexpr uint32_t kWord = kStReader, kSlot = kOutCheckin;  // of the start-up
#else
        constexpr uint32_t kWord = kStWriter, kSlot = kOutReady;
#endif
        const uint32_t word = left_word(arguments.control, sequence, arguments.depth);
        volatile tt_l1_ptr uint32_t* mine = l1(word);  // the head's, or as last read
        const uint32_t head = (
            arguments.row != 0 ? arguments.me - arguments.me % arguments.row : 0
        );
        volatile tt_l1_ptr uint32_t* got = out_slot(arguments.control, kSlot);
        bool asked = false;
        const uint32_t code = core.poll_at(
            kWhereData,
            [&] {
                invalidate_l1_cache();
                const uint32_t known = *mine;
                if (known == sequence || known == later) {
                    return true;
                }
                if (head == arguments.me) {
                    return false;
                }
                if (asked) {
                    if (!ncrisc_noc_reads_flushed(noc_index)) {
                        return false;
                    }
                    invalidate_l1_cache();
                    const uint32_t said = got[kDoneAll];
                    // not one of another slot: the answer to a wait that ended without
                    // it lands here too, last perhaps
                    if (said == sequence || said == later) {
                        *mine = said;
                        return true;
                    }
                }
                noc_async_read(
                    core.core_noc(head, word - kDoneAll * 4),
                    reinterpret_cast<uint32_t>(got),
                    16
                );
                asked = true;
                return false;
            },
            limit
        );
        if (code != kGaveNone) {
            core.gave_up(
                kWord, code, kWhereData, core.running_slot(), core.running_sequence()
            );
            return false;
        }
        return true;
    }

    inline bool wait_left(
        const Core& core, const km_command_t& command, uint32_t back
    ) {
        return wait_left(core, command.sequence, back, core.args().wait_limit);
    }

    constexpr uint32_t kLookTurns = 1 << 14;  // some 100 us for an answer of one

    // Whether all have left it, as wait_left() learns it, but by one answer: a yes
    // holds, a no may be out of date or no answer at all, and a wait sees to the rest.
    inline bool has_left(const Core& core, const km_command_t& command, uint32_t back) {
        const Args& arguments = core.args();
        if (back >= arguments.depth) {
            return true;
        }
        const uint32_t sequence = sequence_before(command.sequence, back);
        const uint32_t later = sequence_in_slot(sequence, arguments.depth);
        const uint32_t word = left_word(arguments.control, sequence, arguments.depth);
        volatile tt_l1_ptr uint32_t* mine = l1(word);
        invalidate_l1_cache();
        if (*mine == sequence || *mine == later) {
            return true;
        }
        const uint32_t head = (
            arguments.row != 0 ? arguments.me - arguments.me % arguments.row : 0
        );
        if (head == arguments.me) {
            return false;
        }
#if defined(COMPILE_FOR_BRISC)
        constexpr uint32_t kSlot = kOutCheckin;
#else
        constexpr uint32_t kSlot = kOutReady;
#endif
        volatile tt_l1_ptr uint32_t* got = out_slot(arguments.control, kSlot);
        const uint64_t from = core.core_noc(head, word - kDoneAll * 4);
        noc_async_read(from, reinterpret_cast<uint32_t>(got), 16);
        for (uint32_t turn = 0; !ncrisc_noc_reads_flushed(noc_index); ++turn) {
            if (turn == kLookTurns) {
                return false;
            }
        }
        invalidate_l1_cache();
        const uint32_t said = got[kDoneAll];
        const bool left = later == said || sequence == said;
        if (left) {
            *mine = said;
        }
        return left;
    }

}  // namespace km

#endif
