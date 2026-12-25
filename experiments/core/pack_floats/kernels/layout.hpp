// The input and output words of the pack floats experiment. Must match floats.py.
#pragma once

#include <stdint.h>

namespace layout {

    constexpr uint32_t kCbIn = 0, kCbOut = 16;

    // Input: kCount of each of three operands. Output: the nonce, then kCount words of
    // each operation.
    constexpr uint32_t kCount = 8192, kOperands = 3, kOperations = 20;
    constexpr uint32_t kHead = 16;

}  // namespace layout
