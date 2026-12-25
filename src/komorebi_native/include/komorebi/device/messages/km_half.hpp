// bfloat16 values as the threads' lines make them, on a core and on the host.
#pragma once

#include <stdint.h>

#include "km_threads.hpp"

KM_FLOATS_BEGIN

namespace km {

    // A float to bfloat16's bits, half to even.
    inline uint32_t half_of(float value) {
        uint32_t bits;
        __builtin_memcpy(&bits, &value, 4);
        return (bits + 0x7FFF + (bits >> 16 & 1)) >> 16;
    }

    // A value of a bfloat16 matrix, its 16 bits.
    struct Half {
        uint16_t bits;
    };

    inline Half half(float value) {
        return {static_cast<uint16_t>(half_of(value))};
    }

    // A word's: 0 and 1 at once, for a CPU makes a float of a word slowly.
    inline Half half(uint32_t word) {
        return word < 2 ? Half{static_cast<uint16_t>(word * 0x3F80u)}
                        : half(float(word));
    }

}  // namespace km

KM_FLOATS_END
