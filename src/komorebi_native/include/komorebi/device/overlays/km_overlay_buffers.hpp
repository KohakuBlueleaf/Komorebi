// The buffers a load of a program sets up on a core. Needs tt-metal's buffer interface.
#pragma once

#include "km_overlay_records.hpp"

namespace km {

    constexpr uint32_t kCoreBuffers = (
        NUM_CIRCULAR_BUFFERS < kSwitchBuffers ? NUM_CIRCULAR_BUFFERS : kSwitchBuffers
    );

    // Buffers of a core, a bit an index.
    struct Buffers {
        uint32_t low, high;  // below 32, from 32 on

        bool has(uint32_t cb) const {
            return ((cb < 32 ? low >> cb : high >> (cb - 32)) & 1u) != 0;
        }
    };

    // This CPU's own view of the buffers `mask`, `words` of each from index 0 on.
    template <bool read, bool write, bool tile_pointer>
    inline void set_up_buffers(uint32_t tt_l1_ptr* words, Buffers mask) {
        setup_local_cb_read_write_interfaces<read, write, tile_pointer>(
            words, 0, mask.low
        );
        if constexpr (kCoreBuffers > 32) {
            setup_local_cb_read_write_interfaces<read, write, tile_pointer, false>(
                words, 32, mask.high
            );
        }
    }

}  // namespace km
