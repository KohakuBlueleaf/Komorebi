// Page reads probe: its handler, its buffer and the transaction ids it uses.
#pragma once

#include <stdint.h>

// a0 reads, a1 reads in flight, a2 the tensor, a3 its pages, a4 the bytes of one.
constexpr uint32_t kHandlerRead = 1;
constexpr uint32_t kCbPages = 0;  // a slot a read in flight
constexpr uint32_t kIds = 14;     // 1 to 14: the most reads in flight
