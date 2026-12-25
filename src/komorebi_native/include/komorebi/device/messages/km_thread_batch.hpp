// The questions threads ask a batch method: a packet's questions as the rows of a
// field's tiles, each row worked out from its question's words. Compute's.
#pragma once

#include "km_batch.hpp"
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

    // Row `row` of the `columns` bfloat16 tiles at `tiles`: the floats, then zeros.
    template <uint32_t N>
    inline void floats_to_row(
        uint32_t tiles, uint32_t row, uint32_t columns, const Values<float, N>& values
    ) {
        for (uint32_t column = 0, at = 0; column < 32 * columns; column += 16) {
            volatile tt_l1_ptr uint32_t* to = l1(tiles + tile_row_at(row, column, 2));
            for (uint32_t word = 0; word < 8; word++, at += 2) {
                const uint32_t low = at < N ? half_of(values[at]) : 0;
                const uint32_t high = at + 1 < N ? half_of(values[at + 1]) : 0;
                to[word] = low | high << 16;
            }
        }
    }

    // The same of values that are bfloat16 already.
    template <uint32_t N>
    inline void floats_to_row(
        uint32_t tiles, uint32_t row, uint32_t columns, const Values<Half, N>& values
    ) {
        const Word* from = reinterpret_cast<const Word*>(&values);
        for (uint32_t column = 0, at = 0; column < 32 * columns; column += 16) {
            volatile tt_l1_ptr uint32_t* to = l1(tiles + tile_row_at(row, column, 2));
            for (uint32_t word = 0; word < 8; word++, at += 2) {
                to[word] = at < N ? from[at / 2] : 0;
            }
        }
    }

    // `columns` tiles of buffer `cb` filled by `fill(tiles, row)`, row below `rows`, a
    // third on each compute CPU. A fault on any of them gives the run up on pack.
    template <typename ComputeType, typename Fill>
    inline void question_rows(
        const ComputeType& compute,
        Messages& messages,
        bool ok,
        uint32_t cb,
        uint32_t columns,
        uint32_t rows,
        Fill fill
    ) {
        uint32_t mine;
        const uint32_t tiles = rows_open(compute, ok, cb, columns, mine);
        auto body = [&] {
            for (uint32_t row = mine; tiles != 0 && row < rows; row += 3) {
                fill(tiles, row);
            }
        };
        const bool failed = !faultless(body);
        const uint32_t site = failed ? thread_fault.site + 1 : 0;
        const uint32_t seen = failed ? thread_fault.seen : 0;
        const auto tell = [&](uint32_t from_site, uint32_t from_seen) {
            if (from_site != 0) {
                messages.give_up(kWhereMessagesFault, from_site - 1, from_seen);
            }
        };
        UNPACK((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, site)));
        UNPACK((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, seen)));
        MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, site)));
        MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, seen)));
        PACK(({
            tell(site, seen);
            uint32_t from = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
            tell(from, ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId));
            from = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
            tell(from, ckernel::mailbox_read(ckernel::ThreadId::MathThreadId));
        }));
        rows_close(cb, columns, tiles);
    }

}  // namespace km

KM_FLOATS_END
