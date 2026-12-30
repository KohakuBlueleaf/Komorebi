// Bit counts the device code can call on every chip.
#pragma once

#include <stdint.h>

namespace km {

    // The set bits of `x`. On Wormhole (no count instruction) the builtin is a call to
    // libgcc's __popcountsi2, which an overlay's part cannot reach.
    constexpr uint32_t popcount(uint32_t x) {
#if defined(ARCH_WORMHOLE)
        uint32_t count = 0;
        for (; x != 0; x &= x - 1u) {
            count++;
        }
        return count;
#else
        return static_cast<uint32_t>(__builtin_popcount(x));
#endif
    }

    // The bits `x` takes without its leading zeros: 0 for 0.
    constexpr uint32_t bit_length(uint32_t x) {
#if defined(ARCH_WORMHOLE)
        uint32_t count = 0;
        for (; x != 0; x >>= 1) {
            count++;
        }
        return count;
#else
        return x == 0 ? 0 : 32 - static_cast<uint32_t>(__builtin_clz(x));
#endif
    }

    // The place of the lowest set bit of `x`, which is not 0.
    constexpr uint32_t lowest_bit(uint32_t x) {
#if defined(ARCH_WORMHOLE)
        uint32_t place = 0;
        for (; (x & 1u) == 0; x >>= 1) {
            place++;
        }
        return place;
#else
        return static_cast<uint32_t>(__builtin_ctz(x));
#endif
    }

}  // namespace km
