// A packet's messages as the rows of a field's tiles, and a field's rows back into
// messages: compute's, by pointer (a class's `for batch in self.arrive(batch=32)`).
#pragma once

#include <stdint.h>

#include "../core/km_core.hpp"

namespace km {

    // Byte offset of value (row, column) in a row of 32 x 32 tiles of `bytes` a value.
    inline uint32_t tile_row_at(uint32_t row, uint32_t column, uint32_t bytes) {
        const uint32_t face = column / 32 * 4 + row / 16 * 2 + column / 16 % 2;
        return (face * 256 + row % 16 * 16 + column % 16) * bytes;
    }

    // Row `row` of the `columns` tiles at `tiles`: `count` values (whole words), then
    // zeros.
    inline void row_to_tiles(
        uint32_t tiles,
        uint32_t row,
        uint32_t columns,
        const volatile tt_l1_ptr uint32_t* values,
        uint32_t count,
        uint32_t bytes
    ) {
        const uint32_t given = count * bytes / 4, run = 16 * bytes / 4;
        for (uint32_t column = 0, at = 0; column < 32 * columns; column += 16) {
            volatile tt_l1_ptr uint32_t* to = (
                l1(tiles + tile_row_at(row, column, bytes))
            );
            for (uint32_t word = 0; word < run; word++, at++) {
                to[word] = at < given ? values[at] : 0;
            }
        }
    }

    // `count` values (whole words) of row `row` from column `first` into `to`.
    template <typename Words>
    inline void tiles_to_row(
        uint32_t tiles,
        uint32_t row,
        uint32_t first,
        uint32_t count,
        uint32_t bytes,
        Words to
    ) {
        for (uint32_t at = 0; at < count;) {  // a face's row at a time
            const uint32_t left = 16 - (first + at) % 16;
            const uint32_t words = (left < count - at ? left : count - at) * bytes / 4;
            const volatile tt_l1_ptr uint32_t* from = (
                l1(tiles + tile_row_at(row, first + at, bytes))
            );
            uint32_t word = 0;
            for (; word + 4 <= words; word += 4, to += 4) {  // four loads under way
                const uint32_t a = from[word], b = from[word + 1];
                const uint32_t c = from[word + 2], d = from[word + 3];
                to[0] = a;
                to[1] = b;
                to[2] = c;
                to[3] = d;
            }
            for (; word < words; word++, to++) {
                *to = from[word];
            }
            at += words * 4 / bytes;
        }
    }

    // Value `index` of `words` as a float32's bits (bfloat16: its high half).
    template <typename Words>
    inline uint32_t value_bits(Words words, uint32_t index, uint32_t bytes) {
        return (
            bytes == 4
                ? words[index]
                : (index % 2 == 0 ? words[index / 2] << 16
                                    : words[index / 2] & 0xFFFF0000u)
        );
    }

    // Value (row, column) of the tiles at `tiles` as a float32's bits.
    inline uint32_t tile_bits(
        uint32_t tiles, uint32_t row, uint32_t column, uint32_t bytes
    ) {
        const uint32_t at = tiles + tile_row_at(row, column, bytes);
        return value_bits(l1(at & ~3u), at % 4 / 2, bytes);
    }

#if defined(COMPILE_FOR_TRISC)
    // The L1 address of `columns` free tiles of buffer `cb`, on every compute CPU (0:
    // the wait gave up), and `mine` the first of its rows, each third one, to fill.
    template <typename ComputeType>
    inline uint32_t rows_open(
        const ComputeType& compute,
        bool ok,
        uint32_t cb,
        uint32_t columns,
        uint32_t& mine
    ) {
        uint32_t tiles = 0;
        mine = 0;
        PACK(({
            if (ok && compute.reserve_back(cb, columns)) {
                tiles = get_local_cb_interface(cb).fifo_wr_ptr << cb_addr_shift;
            }
            ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, tiles);
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tiles);
            mine = 2;
        }));
        UNPACK((tiles = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId)));
        MATH(({
            tiles = ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
            mine = 1;
        }));
        return tiles;
    }

    // Every compute CPU's rows are filled: pack pushes the tiles.
    inline void rows_close(uint32_t cb, uint32_t columns, uint32_t tiles) {
        __sync_synchronize();  // the rows are in L1 before pack hears of them
        UNPACK((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
        MATH((ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, 1)));
        PACK(({
            (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
            (void)ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
            if (tiles != 0) {
                cb_push_back(cb, columns);
            }
        }));
    }

    // A row of `columns` tiles of buffer `cb` filled, row i from `values(i)`, i below
    // `rows`: a third of the rows on each compute CPU.
    template <typename ComputeType, typename Values>
    inline void fill_rows(
        const ComputeType& compute,
        bool ok,
        uint32_t cb,
        uint32_t columns,
        uint32_t rows,
        uint32_t count,
        uint32_t bytes,
        Values values
    ) {
        uint32_t mine;
        const uint32_t tiles = rows_open(compute, ok, cb, columns, mine);
        for (uint32_t row = mine; tiles != 0 && row < rows; row += 3) {
            row_to_tiles(tiles, row, columns, values(row), count, bytes);
        }
        rows_close(cb, columns, tiles);
    }

    // The L1 address of the `pages` tiles at buffer `cb`'s front, on every compute CPU,
    // once pack has pushed them; 0, and `ok` false, when the wait gave up.
    template <typename ComputeType>
    inline uint32_t field_tiles(
        const ComputeType& compute, bool& ok, uint32_t cb, uint32_t pages
    ) {
        ok = ok && compute.wait_front(cb, pages);
        uint32_t tiles = 0;
        UNPACK(({
            tiles = ok ? get_local_cb_interface(cb).fifo_rd_ptr << cb_addr_shift : 0;
            ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, tiles);
            ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, tiles);
        }));
        MATH((tiles = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        PACK((tiles = ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        invalidate_l1_cache();  // the packer wrote them
        return tiles;
    }
#endif

}  // namespace km
