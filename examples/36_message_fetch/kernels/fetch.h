// The message fetch example: its three dynamic handlers, the words of a message, the
// per-core results, and how a thread chooses its next page of the table.
#pragma once

#include <stdint.h>

constexpr uint32_t kHandlerWalk = 1;  // a thread lands at a rank: it asks for its page
constexpr uint32_t kHandlerRead = 2;  // the page is here: read it, choose the next one
constexpr uint32_t kHandlerReport = 3;  // at the thread's origin: count the result

// Message words (64 bytes); word 0 is the runtime's (mark and handler).
constexpr uint32_t kMessageWords = 16;
constexpr uint32_t kMsgOrigin = 1;  // the rank that seeded the thread
constexpr uint32_t kMsgState = 2;   // it names the thread's next page and word
constexpr uint32_t kMsgSteps = 3;   // pages left to read
constexpr uint32_t kMsgSum = 4;     // sum of the words read (mod 2**32)

// RUN command of kHandlerWalk: a0 threads a rank, a1 pages each reads, a2 the table, a3
// its pages, a4 a page's bytes, a5 pages before a move (0: none), a6 the waiting form.

// Per-core results, 16 words at the address of the program's compute argument 0.
constexpr uint32_t kResReads = 0;     // pages read
constexpr uint32_t kResReports = 1;   // threads that ended here
constexpr uint32_t kResSum = 2;       // sum of their sums (mod 2**32)
constexpr uint32_t kResState = 3;     // sum of their last states (mod 2**32)
constexpr uint32_t kResWrong = 4;     // pages that are not the one asked for, whole
constexpr uint32_t kResRejected = 5;  // seeds that found no quota
constexpr uint32_t kResRun = 6;       // the run's sequence: the results are this run's
constexpr uint32_t kResWords = 16;

// A 32-bit mixer: a thread's first state, and the next one from the word it read.
inline uint32_t mix(uint32_t value) {
    value ^= value >> 16;
    value *= 0x7FEB352Du;
    value ^= value >> 15;
    value *= 0x846CA68Bu;
    value ^= value >> 16;
    return value;
}
