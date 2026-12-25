// An all-reduce of the ports' reduce: its sum cast back to every rank of the group in
// one command, by multicasts on an island, to other islands' leaders by km::write_l1.
#pragma once

#include <stdint.h>

#include "../links/km_far.hpp"
#include "../core/km_group.hpp"
#include "km_port.hpp"

namespace km {

    // Whether this rank casts the sum and keeps it at its buffer's front: the group's
    // rank 0, and across islands each other island's first rank of the group.
    inline bool all_reduce_keeps(const Group& group) {
        const Group part = group.local();
        return group.rank == 0 || (part.size != group.size && part.rank == 0);
    }

}  // namespace km

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    // Reader: the reduce's arrivals, then (a rank other than the group's 0) the sum
    // cast back, its pages handed to compute in slot 0. False: gave up.
    inline bool all_reduce_arrive(
        const Reader& reader,
        const km_command_t& command,
        const Arrival& arrival,
        const Group& group,
        uint32_t form
    ) {
        if (!reduce_arrive(reader, command, arrival, group, form)) {
            return false;
        }
        return (
            group.rank == 0 || arrive(reader, command, arrival, KM_PORT_ALL_REDUCE, 1)
        );
    }

    // The writer's NoC writes and atomics flushed (bounded); a give-up names the port.
    // False: gave up.
    __attribute__((noinline)) inline bool cast_flushed(
        const Writer& writer, const km_command_t& command
    ) {
        const uint32_t code = writer.poll_at(
            kWhereEmit,
            [] {
                return (
                    ncrisc_noc_nonposted_writes_flushed(noc_index) &&
                    ncrisc_noc_nonposted_atomics_flushed(noc_index)
                );
            },
            writer.args().wait_limit
        );
        if (code != kGaveNone) {
            writer.gave_up(
                kStWriter,
                code,
                kWhereEmit,
                slot(command) | KM_PORT_ALL_REDUCE << 8,
                command.sequence
            );
            return false;
        }
        return true;
    }

    // One multicast of `bytes` from L1 `source` to L1 `target` on the cores of NoC
    // rectangle x0 .. x1, y0 .. y1 (`cores` of them); one core: a plain write.
    inline void cast_rectangle(
        uint32_t source,
        uint32_t target,
        uint32_t bytes,
        uint32_t x0,
        uint32_t y0,
        uint32_t x1,
        uint32_t y1,
        uint32_t cores
    ) {
        if (cores == 1) {
            noc_async_write(source, get_noc_addr(x0, y0, target), bytes);
            return;
        }
        // NoC 1 runs from the far corner
        const bool far = noc_index != 0;
        noc_async_write_multicast(
            source,
            get_noc_multicast_addr(
                far ? x1 : x0, far ? y1 : y0, far ? x0 : x1, far ? y0 : y1, target
            ),
            bytes,
            cores
        );
    }

    // `bytes` from `source` to `target` on flat ranks first + k * stride, k < ranks: a
    // multicast a rectangle of whole NoC rows, each acknowledged. False: gave up.
    inline bool cast_ranks(
        const Writer& writer,
        const km_command_t& command,
        uint32_t first,
        uint32_t stride,
        uint32_t ranks,
        uint32_t source,
        uint32_t target,
        uint32_t bytes
    ) {
        const volatile tt_l1_ptr uint32_t* table = writer.control(KM_CONTROL_CORES);
        const auto place = [&](uint32_t k) {
            return (
                core_entry(
                    table,
                    writer.core_of(first + k * stride),
                    writer.args().control,
                    writer.role()
                )
            );
        };

        // the rectangles so far, one a panel of the grid: columns x0 .. x1, rows y0..y1
        struct {
            uint32_t x0, x1, y0, y1, cores;
        } open[2] = {};

        const auto send = [&](auto& rect) {
            const uint32_t cores = rect.cores;
            rect.cores = 0;
            if (cores == 0) {
                return true;
            }
            cast_rectangle(
                source, target, bytes, rect.x0, rect.y0, rect.x1, rect.y1, cores
            );
            return cast_flushed(writer, command);
        };
        // the run being read: its row y, columns x0 .. x1
        uint32_t k = 0;
        while (k < ranks) {
            const uint32_t at = place(k);
            const uint32_t x0 = at & 0xFFFFu, y = at >> 16;
            uint32_t x1 = x0;
            k++;
            while (k < ranks) {
                const uint32_t next = place(k);
                if (next >> 16 != y || (next & 0xFFFFu) != x1 + 1) {
                    break;
                }
                x1++, k++;
            }
            // a run under a rectangle with its columns grows it by a row
            bool grown = false;
            for (auto& rect : open) {
                if (
                    !grown && rect.cores != 0 && x0 == rect.x0 && x1 == rect.x1 &&
                    y == rect.y1 + 1
                ) {
                    rect.y1 = y, rect.cores += x1 - x0 + 1;
                    grown = true;
                }
            }
            if (grown) {
                continue;
            }
            // else it takes the place of the one that ended first
            auto& rect = open[open[1].y1 < open[0].y1 || open[1].cores == 0];
            if (!send(rect)) {
                return false;
            }
            rect = {x0, x1, y, y, x1 - x0 + 1};
        }
        return send(open[0]) && send(open[1]);
    }

    // Whether `part` may be cast to: every rank of a whole card. A caster inside its
    // rectangle goes round the grid, through what other cores cast (hazards.md).
    inline bool casts_alone(const Writer& writer, const Group& part) {
        const Islands view = islands_at(writer.args().control);
        if (part.stride != 1 || part.size != view.ranks()) {
            return false;
        }
#if defined(KM_ONE_ISLAND)
        return true;
#else
        return (view.go() & KM_ISLAND_GO_ON) != 0;  // 0 on a split card
#endif
    }

    // `bytes` from `source` to `target` on every rank of `part` but its first, all
    // acknowledged: by cast_ranks when `alone`, else a write a rank. False: gave up.
    inline bool give_ranks(
        const Writer& writer,
        const km_command_t& command,
        const Group& part,
        bool alone,
        uint32_t source,
        uint32_t target,
        uint32_t bytes
    ) {
        const uint32_t first = core_of(part, 1);
        if (alone) {
            return (
                cast_ranks(
                    writer,
                    command,
                    first,
                    part.stride,
                    part.size - 1,
                    source,
                    target,
                    bytes
                )
            );
        }
        for (uint32_t k = 0; k + 1 < part.size; k++) {
            noc_async_write(
                source,
                writer.core_noc(writer.core_of(first + k * part.stride), target),
                bytes
            );
        }
        return cast_flushed(writer, command);
    }

    // Writer: rank 0 (and each other island's leader) casts the sum (front of `cb`,
    // kept) into its island's ranks' slot 0, 1 at port KM_PORT_ALL_REDUCE; others emit.
    inline bool all_reduce_emit(
        const Writer& writer,
        const km_command_t& command,
        const Arrival& arrival,
        const Group& group,
        uint32_t form,
        uint32_t cb,
        uint32_t pages
    ) {
        if (!all_reduce_keeps(group)) {
            return reduce_emit(writer, command, arrival, group, form, cb, pages);
        }
        const uint32_t bytes = pages * get_local_cb_interface(cb).fifo_page_size;
        const uint32_t room = (
            arrival.per * get_local_cb_interface(arrival.cb).fifo_page_size
        );
        const Group part = group.local();
        if (bytes > room) {
            writer.gave_up(
                kStWriter,
                kGaveBadItem,
                kWhereEmit,
                slot(command) | KM_PORT_ALL_REDUCE << 8,
                command.sequence
            );
            return false;
        }
        // another island's leader: its part sent on, then the sum rank 0 wrote to it
        if (
            group.rank != 0 &&
            !reduce_emit(writer, command, arrival, group, form, cb, pages)
        ) {
            return false;
        }
        if (!writer.wait_front(cb, pages, kBehindPort)) {
            return false;
        }
        if (group.rank == 0 && part.size != group.size) {  // each other island's leader
            const Group leads = group.leaders();
            for (uint32_t j = 1; j < leads.size; j++) {
                if (!write_l1(
                    writer,
                    command,
                    group.leader(j),
                    slot_addr(arrival, 0),
                    reinterpret_cast<const void*>(get_read_ptr(cb)),
                    bytes,
                    KM_PORT_ALL_REDUCE
                )) {
                    return false;
                }
            }
        }
        if (part.size < 2) {
            return true;
        }
        const bool alone = casts_alone(writer, part);
        if (!give_ranks(
            writer,
            command,
            part,
            alone,
            get_read_ptr(cb),
            slot_addr(arrival, 0),
            bytes
        )) {
            return false;
        }
        // the count after the pages, sent as they were: 1 from a word at the same
        // 16-byte offset (KM_PORT_RIGHT's count, free); each port was cleared before
        const uint32_t count = (
            writer.args().control + KM_CONTROL_PORT +
            KM_PORT_ALL_REDUCE * KM_PORT_STRIDE + 4 * KM_PORT_COUNT
        );
        const uint32_t one = (
            writer.args().control + KM_CONTROL_PORT + KM_PORT_RIGHT * KM_PORT_STRIDE +
            4 * KM_PORT_COUNT
        );
        *l1(one) = 1;
        return give_ranks(writer, command, part, alone, one, count, 4);
    }

}  // namespace km

#else
namespace km {

    // Compute, its part packed: a rank but the group's 0 takes the sum cast back, use()
    // reads it from slot 0 (page i: i), released after. False: stopping.
    template <typename Use>
    inline bool all_reduce_take(
        const Compute& compute, const Arrival& arrival, const Group& group, Use use
    ) {
        if (group.rank == 0) {
            return true;
        }
        if (!take(compute, arrival)) {
            return false;
        }
        use();
        untake(arrival);
        return true;
    }

}  // namespace km
#endif
