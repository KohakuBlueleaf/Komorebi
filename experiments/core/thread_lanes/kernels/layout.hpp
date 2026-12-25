// The input and output words of the thread lanes experiment. Must match lanes.py.
#pragma once

#include <stdint.h>

namespace layout {

    constexpr uint32_t kCbIn = 0, kCbOut = 16;
    constexpr uint32_t kLanes = 32, kPackets = 32, kRays = kLanes * kPackets;

    // Input: the cells, then the walking and the scattering rays, each a message of
    // examples/35_threads/path.py's thread.
    constexpr uint32_t kCells = 4096, kCellWords = 8, kFrameWords = 32;
    constexpr uint32_t kWalkers = kCells * kCellWords;
    constexpr uint32_t kHitters = kWalkers + kRays * kFrameWords;
    constexpr uint32_t kInWords = kHitters + kRays * kFrameWords;

    // A message's words.
    constexpr uint32_t kRandom = 2, kOrigin = 3, kWay = 6, kCarried = 9, kLight = 12;
    constexpr uint32_t kCell = 16, kFar = 17;

    // Output: the nonce, then a block a way of running: 4 times a packet a segment,
    // then the rays' results.
    constexpr uint32_t kWays = 5, kTimes = 4;
    constexpr uint32_t kStepWords = 2, kScatterWords = 13;
    constexpr uint32_t kScatterTimes = kPackets * kTimes;
    constexpr uint32_t kStepOut = 2 * kScatterTimes;
    constexpr uint32_t kScatterOut = kStepOut + kRays * kStepWords;
    constexpr uint32_t kWayWords = kScatterOut + kRays * kScatterWords;
    constexpr uint32_t kFirstWay = 16;
    constexpr uint32_t kOutWords = kFirstWay + kWays * kWayWords;

}  // namespace layout
