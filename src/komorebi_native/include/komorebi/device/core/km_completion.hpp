// Groups: the completion a group reports (writer side), an island's part through its
// first core. Group tests, partitions and who reports to whom are in km_command.hpp.
#pragma once

#include <stdint.h>

#include "km_command.hpp"
#include "km_core.hpp"
#include "km_ordered.hpp"

namespace km {

    // The command's acknowledgement to the dispatcher, with its result word when it
    // has KM_FLAG_RESULT.
    inline bool acknowledge(
        const Core& core, const km_command_t& command, uint32_t result
    ) {
        const Args& arguments = core.args();
        const uint32_t slot_index = slot(command);
        volatile tt_l1_ptr uint32_t* ack = out_slot(arguments.control, kOutAck);
        ack[0] = KM_ACK(command.sequence);
        // KM_FLAG_RESULT: {ack, result} as one 8-byte write.
        if (flags(command) & KM_FLAG_RESULT) {
            ack[1] = result;
            small_write<kOutAck, 8>(
                arguments.control, core.disp_noc(arguments.ack_base), slot_index
            );
        } else {
            small_write<kOutAck, 4>(
                arguments.control, core.disp_noc(arguments.ack_base), slot_index
            );
        }
#ifdef KM_TD_ACK_COUNT
        // a bench build: an add to the count the Tensix dispatcher reads
        noc_semaphore_inc(core.disp_noc(arguments.ack_base + KM_TD_ACK_COUNT_AT), 1);
        if (!core.flushed(kFlushAtomics, kStWriter)) {
            return false;
        }
#endif
        if (!core.flushed(kFlushSent, kStWriter)) {
            return false;
        }
        return true;
    }

#if KM_ORDERED
    // An ordered run: whether this core has to say that all `count` have left: each adds
    // one at the first core and is told how many came before, so none waits.
    inline bool left_last(
        const Core& core, uint64_t counter, uint32_t count, bool& last
    ) {
        constexpr uint32_t kNone = 0xFFFFFFFFu;
        const uint32_t control = core.args().control;
        volatile tt_l1_ptr uint32_t* before = out_slot(control, kOutHello);
        before[0] = kNone;
        invalidate_l1_cache();  // the store lands before the answer can
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index,
            write_at_cmd_buf,
            counter,
            NOC_UNICAST_WRITE_VC,
            1,
            31,
            false,
            false,
            control + KM_CONTROL_OUT + 16 * kOutHello
        );
        atomic_return_reset(noc_index, write_at_cmd_buf);
        if (!core.flushed(kFlushAtomics, kStWriter)) {
            return false;
        }
        const uint32_t from = wall();
        while (before[0] == kNone && wall() - from < 1024) {
            invalidate_l1_cache();
        }
        if (before[0] != kNone) {
            last = before[0] == count - 1;
            return true;
        }
        // The add has landed and its answer is lost (hazards.md): the count itself. All
        // are in: the last may not know it either, and to say it twice does no harm.
        noc_async_read(counter, control + KM_CONTROL_OUT + 16 * kOutHello, 16);
        if (!core.flushed(kFlushReads, kStWriter)) {
            return false;
        }
        last = before[0] == count;
        add_sat(core.control(KM_CONTROL_RESERVED), 1);
        return true;
    }
#endif

    // Writer, outputs landed: timed wait for `want` reports in DONE[slot], clears it,
    // then the parent's DONE[slot] or, first core, the ack; none if given up.
    inline bool complete(
        const Core& core, const km_command_t& command, uint32_t result = 0
    ) {
#if KM_WRITER_COLD >= 3 && defined(COMPILE_FOR_NCRISC) && !defined(KM_OVERLAY_PART)
        return (
            cold_call(kColdComplete, const_cast<Core*>(&core), &command, result, 0) != 0
        );
#endif
        const Args& arguments = core.args();
        const Islands view = islands_at(arguments.control);
        if (!in_group(
            command, name_in(view, arguments.me, command)
        )) {  // the reader never hands one to a core outside the group
            return false;
        }
        const uint32_t slot_index = slot(command);
        const uint32_t counter = KM_CONTROL_DONE + slot_index * 16;
        // the island's part completes through the first of its cores in the group
        const Part part = local_part(view, command);
#if KM_ORDERED
        invalidate_l1_cache();
        if (core.stop() || core.given_up(command)) {
            return false;
        }
        const uint64_t left = core.core_noc(part.first, arguments.control + counter);
        core.control(KM_CONTROL_BOUND)[kPlaceLeft] = command.sequence;
        bool last = false;
        if (!left_last(core, left, part.count, last)) {
            return false;
        }
        if (
            last && (!tell_left(core, command) || !acknowledge(core, command, result))
        ) {
            return false;
        }
#else
        const Report report = (
            report_in(part.first, part.count, arguments.me, arguments.row)
        );
        if (report.want != 0) {
            volatile tt_l1_ptr uint32_t* done = core.control(counter);
            const uint32_t code = core.poll_at(
                kWhereComplete,
                [&] {
                    return *done == report.want;
                },
                arguments.wait_limit
            );
            if (code != kGaveNone) {
                core.gave_up(
                    kStWriter, code, kWhereComplete, slot_index, command.sequence
                );
                return false;
            }
            *done = 0;
        }
        invalidate_l1_cache();
        if (core.stop()) {  // this tile gave up, or the grid stops: acknowledge nothing
            core.gave_up(
                kStWriter, kGaveStop, kWhereComplete, slot_index, command.sequence
            );
            return false;
        }
        if (core.given_up(command)) {
            return false;
        }
        if (arguments.me != part.first) {
            noc_semaphore_inc(
                core.core_noc(report.parent, arguments.control + counter), 1
            );
            if (!core.flushed(kFlushAtomics, kStWriter)) {  // writes do not cover these
                return false;
            }
        } else {
            if (!acknowledge(core, command, result)) {
                return false;
            }
        }
#endif
        core.state()[kStReported + slot_index] = command.sequence;
        return true;
    }

}  // namespace km
