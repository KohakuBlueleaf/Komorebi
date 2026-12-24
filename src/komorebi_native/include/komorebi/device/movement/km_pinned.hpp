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

    // Mover A's reads into its rings, `kRings` {buffer, pages an item} each: items are
    // asked for together while their rings have room, then landed with one barrier.
    template <uint32_t kCount>
    class PinnedReads {
    public:
        explicit PinnedReads(const uint32_t (&rings)[kCount][2]) : rings_(rings) {
        }

        // The next item of ring `ring`: read[3] runs of read[2] pages of `tensor` from
        // read[1], read[4] apart; pages past the runs stay as they are. False: gave up.
        template <typename Mover, typename Tensor>
        bool ask(
            const Mover& mover,
            const km_command_t& command,
            const Tensor& tensor,
            uint32_t ring,
            const volatile tt_l1_ptr uint32_t* read
        ) {
            const uint32_t cb = rings_[ring][0], item = rings_[ring][1];
            const LocalCBInterface& buffer = get_local_cb_interface(cb);
            const uint32_t page = buffer.fifo_page_size;
            const uint32_t end = buffer.fifo_wr_ptr + (asked_[ring] + 1) * item * page;
            if (
                asked_[ring] == kTogether || end > buffer.fifo_limit ||
                !cb_pages_reservable_at_back(cb, (asked_[ring] + 1) * item)
            ) {
                land();
            }
            if (asked_[ring] == 0 && !mover.reserve(cb, item)) {
                return false;
            }
            uint32_t to = buffer.fifo_wr_ptr + asked_[ring] * item * page;
            for (uint32_t row = 0; row < read[3]; row++, to += read[2] * page) {
                if (!read_pages(
                    mover, command, tensor, read[1] + row * read[4], read[2], to
                )) {
                    return false;
                }
            }
            asked_[ring]++;
            return true;
        }

        // Every item asked for is in L1 and compute's.
        void land() {
            noc_async_read_barrier();
            for (uint32_t ring = 0; ring < kCount; ring++) {
                if (asked_[ring] != 0) {
                    cb_push_back(rings_[ring][0], asked_[ring] * rings_[ring][1]);
                    asked_[ring] = 0;
                }
            }
        }

    private:
        static constexpr uint32_t kTogether = 2;  // of a ring's 4: compute has the rest

        const uint32_t (&rings_)[kCount][2];
        uint32_t asked_[kCount] = {};
    };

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

    // Where mover B finds a value: slot `slot` - 1 of `values`, or `out`'s front (0).
    inline uint32_t pinned_from(uint32_t values, uint32_t out, uint32_t slot) {
        return (
            slot == 0
                ? get_read_ptr(out)
                : pinned_base(values) +
                    (slot - 1) * get_local_cb_interface(values).fifo_page_size
        );
    }

    // `send[3]` tiles at `from` into slots `send[2]` .. of buffer `values` on rank
    // `send[1]`, then flag `send[4]` there.
    template <typename Mover>
    inline bool pinned_send(
        const Mover& mover,
        const km_command_t& command,
        uint32_t values,
        uint32_t flags,
        uint32_t from,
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
            from,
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
