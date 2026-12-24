// The movers of pinned threads: tiles read into a ring, a value written into a slot of
// another core's L1 and its flag after it, the wait for a flag.
#pragma once

#include "km_movement.hpp"

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    constexpr uint32_t kFlagBytes = 16;  // a flag's, as the NoC aligns a write

    // Buffer `cb`'s first byte, the same on every core of the program.
    inline uint32_t pinned_base(uint32_t cb) {
        const LocalCBInterface& ring = get_local_cb_interface(cb);
        return ring.fifo_limit - ring.fifo_size;
    }

    // `rows` runs of `columns` pages, `pitch` pages apart, as the next item of `cb`
    // (`item` pages, those past the runs left as they are). False: gave up.
    template <typename Mover, typename Tensor>
    inline bool pinned_read(
        const Mover& mover,
        const km_command_t& command,
        const Tensor& tensor,
        uint32_t cb,
        uint32_t item,
        const volatile tt_l1_ptr uint32_t* read
    ) {
        if (!mover.reserve(cb, item)) {
            return false;
        }
        const uint32_t first = read[1], columns = read[2], rows = read[3];
        const uint32_t bytes = columns * get_local_cb_interface(cb).fifo_page_size;
        uint32_t to = get_write_ptr(cb);
        for (uint32_t row = 0; row < rows; row++, to += bytes) {
            if (!read_pages(
                mover, command, tensor, first + row * read[4], columns, to
            )) {
                return false;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb, item);
        return true;
    }

    // Until flag `flag` of `flags` carries the run's mark, then a page of `came` for
    // compute. False: gave up (at `port`, the flag in its slot).
    template <typename Mover>
    inline bool pinned_arrived(
        const Mover& mover,
        const km_command_t& command,
        uint32_t flags,
        uint32_t came,
        uint32_t flag,
        uint32_t mark
    ) {
        volatile tt_l1_ptr uint32_t* word = l1(pinned_base(flags) + flag * kFlagBytes);
        const uint32_t code = mover.poll_at(
            kWherePort,
            [&] {
                invalidate_l1_cache();
                return *word == mark;
            },
            mover.args().wait_limit
        );
        if (code != kGaveNone) {
            mover.gave_up(
                kStReader, code, kWherePort, slot(command) | flag << 8, command.sequence
            );
            return false;
        }
        if (!mover.reserve(came, 1)) {
            return false;
        }
        cb_push_back(came, 1);
        return true;
    }

    // The next value of `out` (`item` pages, `send[3]` of them tiles) into slots
    // `send[2]` .. of buffer `values` on rank `send[1]`, then flag `send[4]` there.
    template <typename Mover>
    inline bool pinned_send(
        const Mover& mover,
        const km_command_t& command,
        uint32_t values,
        uint32_t flags,
        uint32_t out,
        const volatile tt_l1_ptr uint32_t* send
    ) {
        const auto landed = [&] {
            const uint32_t code = mover.poll_at(
                kWhereEmit,
                [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                },
                mover.args().wait_limit
            );
            if (code != kGaveNone) {
                mover.gave_up(
                    kStWriter, code, kWhereEmit, slot(command), command.sequence
                );
            }
            return code == kGaveNone;
        };
        const uint32_t core = mover.core_of(send[1]);
        const uint32_t tile = get_local_cb_interface(values).fifo_page_size;
        noc_async_write(
            get_read_ptr(out),
            mover.core_noc(core, pinned_base(values) + send[2] * tile),
            send[3] * tile
        );
        if (!landed()) {  // the value first, then the word that says so
            return false;
        }
        noc_async_write(
            pinned_base(flags),  // flag 0 is this core's own: the mark it sends
            mover.core_noc(core, pinned_base(flags) + send[4] * kFlagBytes),
            kFlagBytes
        );
        return landed();
    }

}  // namespace km
#endif
