// The two segments for 32 rays in the 32 lanes of the vector unit: pack copies their
// words from the messages to Dst, pushes the lanes' instructions, copies the results.
#pragma once

#include <stdint.h>

#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_dest.h"
#include "ckernel_ops.h"
#include "layout.hpp"
#include "sfpi.h"

namespace unit {

    using namespace ckernel;
    using namespace sfpi;

    constexpr uint32_t kDstWindow = 0xFFBD8000;
    constexpr uint32_t kLanes = layout::kLanes;

    // Slots of Dst, 32 lanes each: the walk's,
    constexpr int kOrigin = 0, kWay = 3, kCell = 6, kFar = 7, kSphere = 8;
    // and beside them the scattering's; kSphere has 8 of them.
    constexpr int kRandom = 16, kCarried = 17, kLight = 20, kBall = 23, kSize = 26;
    constexpr int kLeft = 27, kWord = 28;

    // Dst in 32-bit words, no address step, every lane on.
    inline void setup() {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(
            ADDR_MOD_7
        );
        TTI_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, 0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        configure_dest_access<ThreadId::PackThreadId>(DataFormat::Float32, true);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPNOP;
        tensix_sync();
    }

    // The window's word of a slot's lane 0; the next lane is 2 further.
    inline uint32_t* window(int slot) {
        return reinterpret_cast<uint32_t*>(kDstWindow) + 64 * (slot >> 1) + (slot & 1);
    }

    // 32 words `from_step` bytes apart to 32 `to_step` apart, by pack's vector
    // registers; in assembly: with enable_trisc2_rvv the compiler fails on lane code.
    inline void copy(
        uint32_t* to, uint32_t to_step, const uint32_t* from, uint32_t from_step
    ) {
        asm volatile(
            ".option push\n"
            ".option arch, +zve32f\n"
            "vsetvli x0, %4, e32, m8, ta, ma\n"
            "vlse32.v v8, (%2), %3\n"
            "vsse32.v v8, (%0), %1\n"
            ".option pop"
            :
            : "r"(to), "r"(to_step), "r"(from), "r"(from_step), "r"(kLanes)
            : "memory"
        );
    }

    // Word `word` of 32 messages to a slot, and back.
    inline void take(int slot, const uint32_t* frames, uint32_t word) {
        copy(window(slot), 8, frames + word, 4 * layout::kFrameWords);
    }

    inline void give(int slot, uint32_t* frames, uint32_t word) {
        copy(frames + word, 4 * layout::kFrameWords, window(slot), 8);
    }

    // Words 0 to count - 1 of each ray's cell to the slots from kSphere on.
    inline void take_cells(const float* cells, const uint32_t* frames, uint32_t count) {
        asm volatile(
            ".option push\n"
            ".option arch, +zve32f\n"
            "vsetvli x0, %2, e32, m8, ta, ma\n"
            "vlse32.v v8, (%0), %1\n"
            "vsll.vi v8, v8, 5\n"
            ".option pop"
            :
            : "r"(frames + layout::kCell), "r"(4 * layout::kFrameWords), "r"(kLanes)
            : "memory"
        );
        for (uint32_t word = 0; word < count; word++) {
            asm volatile(
                ".option push\n"
                ".option arch, +zve32f\n"
                "vluxei32.v v16, (%0), v8\n"
                "vsse32.v v16, (%1), %2\n"
                ".option pop"
                :
                : "r"(cells + word), "r"(window(kSphere + word)), "r"(8)
                : "memory"
            );
        }
    }

    // Until the window has every store: a load of the last word, used.
    inline void settled(int slot) {
        asm volatile("" ::: "memory");
        const uint32_t last = const_cast<volatile uint32_t*>(window(slot))[62];
        asm volatile("and x0, x0, %0" : : "r"(last) : "memory");
    }

    // body(k) for k = 0, 1, 2, each a constant: the lanes' immediates must be.
    template <typename Body>
    sfpi_inline void three(Body body) {
        body(std::integral_constant<int, 0>());
        body(std::integral_constant<int, 1>());
        body(std::integral_constant<int, 2>());
    }

    sfpi_inline vInt word(int slot) {
        return dst_reg[slot].mode<sfpi::DataLayout::I32>();
    }

    sfpi_inline vFloat number(int slot) {
        return as<vFloat>(word(slot));
    }

    sfpi_inline void keep(int slot, vInt value) {
        dst_reg[slot].mode<sfpi::DataLayout::I32>() = value;
    }

    sfpi_inline void keep(int slot, vFloat value) {
        keep(slot, as<vInt>(value));
    }

    sfpi_inline vFloat inverse(vFloat x) {
        vFloat y = approx_recip(x);
        y = y * (1.0f - x * y) + y;
        return y * (1.0f - x * y) + y;
    }

    sfpi_inline vFloat inverse_root(vFloat x) {
        vFloat y = as<vFloat>(vInt(0x5F3759DF) - as<vInt>(as<vUInt>(x) >> 1));
        const vFloat half = x * 0.5f;
#pragma GCC unroll 3
        for (int turn = 0; turn < 3; turn++) {
            const vFloat square = y * y;
            y = y * (1.5f - half * square);
        }
        return y;
    }

    // Both tests and the next cell of 32 rays: slots kFar and kCell.
    [[gnu::noinline]] void walk_lanes() {
        {
            const vFloat x = number(kOrigin) - number(kSphere);
            const vFloat y = number(kOrigin + 1) - number(kSphere + 1);
            const vFloat z = number(kOrigin + 2) - number(kSphere + 2);
            vFloat half = x * number(kWay);
            half = y * number(kWay + 1) + half;
            half = z * number(kWay + 2) + half;
            vFloat square = x * x;
            square = y * y + square;
            square = z * z + square;
            const vFloat radius = number(kSphere + 3);
            vFloat inside = half * half - square;
            inside = radius * radius + inside;
            vFloat far = 1e30f;
            v_if(radius != 0.0f && inside > 0.0f) {
                const vFloat there = -half - inside * inverse_root(inside);
                v_if(there > 0.001f) {
                    far = there;
                }
                v_endif;
            }
            v_endif;
            keep(kFar, far);
        }
        vFloat nearest = 1e30f;
        vInt after = 4096;
        three([&](auto axis) {
            const vFloat way = number(kWay + axis);
            vInt at = as<vInt>(as<vUInt>(word(kCell)) >> 4 * axis) & 15;
            v_if(way > 0.0f) {
                at = at + 1;
            }
            v_endif;
            const vFloat wall = convert<vFloat>(as<vSMag>(at), RoundMode::Nearest);
            const vFloat there = (wall - number(axis)) * inverse(way);
            v_if(way != 0.0f && there < nearest) {
                nearest = there;
                // Wall 0 below, 16 above: the grid's edge. The cell beside it else.
                vInt beside = word(kCell) - (1 << 4 * axis);
                v_if(way > 0.0f) {
                    beside = word(kCell) + (1 << 4 * axis);
                }
                v_endif;
                v_if((at & 15) == 0) {
                    beside = 4096;
                }
                v_endif;
                after = beside;
            }
            v_endif;
        });
        v_if(number(kFar) < 1e30f) {
            after = word(kCell);
        }
        v_endif;
        keep(kCell, after);
    }

    // x * factor mod 2^32 from products of 23 bits.
    sfpi_inline vInt times(vInt x, uint32_t factor) {
        const vUInt a = as<vUInt>(x);
        const vUInt b = vUInt(factor);
        vInt high = as<vInt>(fractional_mul(a, b, FractionalHalf::High));
        high = high + as<vInt>(fractional_mul(a >> 23, b));
        high = high + as<vInt>(fractional_mul(a, vUInt(factor >> 23)));
        return (high << 23) + as<vInt>(fractional_mul(a, b));
    }

    sfpi_inline vInt right(vInt x, unsigned by) {
        return as<vInt>(as<vUInt>(x) >> by);
    }

    sfpi_inline vInt step(vInt x) {
        x = x ^ (x << 13);
        x = x ^ right(x, 17);
        return x ^ (x << 5);
    }

    [[gnu::noinline]] void shade_lanes() {
        const vFloat glow = number(kSphere + 7), far = number(kFar);
        three([&](auto k) {
            const vFloat carried = number(kCarried + k);
            keep(kLight + k, carried * glow + number(kLight + k));
            keep(kCarried + k, carried * number(kSphere + 4 + k));
            keep(kOrigin + k, far * number(kWay + k) + number(kOrigin + k));
        });
    }

    [[gnu::noinline]] void mix_lanes() {
        vInt x = word(kRandom);
        x = x ^ right(x, 16);
        x = times(x, 0x7FEB352Du);
        x = x ^ right(x, 15);
        x = times(x, 0x846CA68Bu);
        x = x ^ right(x, 16);
        keep(kRandom, x);
        keep(kWord, x);
        keep(kLeft, vInt(1));
    }

    // One more point for the lanes that have none in the unit sphere yet.
    [[gnu::noinline]] void try_lanes() {
        v_if(word(kLeft) != 0) {
            vInt random = word(kWord);
            vFloat size = 0.0f;
            three([&](auto k) {
                random = step(random);
                const vFloat whole = (
                    convert<vFloat>(as<vSMag>(right(random, 8)), RoundMode::Nearest)
                );
                const vFloat at = whole * (2.0f / 16777216.0f) - 1.0f;
                keep(kBall + k, at);
                size = at * at + size;
            });
            keep(kWord, random);
            keep(kSize, size);
            v_if(size <= 1.0f && size >= 0.0001f) {
                keep(kLeft, vInt(0));
            }
            v_endif;
        }
        v_endif;
    }

    // Whether a lane still has no point: the flag that some lane is on.
    inline bool any_left() {
        TTI_SFPLOAD(0, 4, ADDR_MOD_7, 2 * kLeft);
        TTI_SFPSETCC(0, 0, 0, 2);  // not 0
        TTI_SFPNOP;
        tensix_sync();
        uint32_t status;
        asm volatile("csrr %0, 0xBC0" : "=r"(status));
        TTI_SFPENCC(3, 0, 0, 10);
        return (status >> 11 & 1) != 0;
    }

    [[gnu::noinline]] void way_lanes() {
        {
            const vFloat by = inverse_root(number(kSize));
            const vFloat over = inverse(number(kSphere + 3)) * 1.0001f;
            three([&](auto k) {
                vFloat normal = number(kOrigin + k) - number(kSphere + k);
                normal = normal * over;
                keep(kBall + k, number(kBall + k) * by + normal);
            });
        }
        const vFloat x = number(kBall), y = number(kBall + 1), z = number(kBall + 2);
        vFloat square = x * x;
        square = y * y + square;
        square = z * z + square;
        const vFloat by = inverse_root(square);
        keep(kWay, x * by);
        keep(kWay + 1, y * by);
        keep(kWay + 2, z * by);
    }

    // `clock()` after the load, the lanes' work and the store to at[0 .. 2].
    template <typename Clock>
    inline void walk(const float* cells, uint32_t* frames, uint32_t* at, Clock clock) {
        for (uint32_t k = 0; k < 6; k++) {
            take(kOrigin + k, frames, layout::kOrigin + k);  // and the way's 3
        }
        take(kCell, frames, layout::kCell);
        take_cells(cells, frames, 4);
        settled(kSphere + 3);
        at[0] = clock();
        walk_lanes();
        tensix_sync();
        at[1] = clock();
        give(kFar, frames, layout::kFar);
        give(kCell, frames, layout::kCell);
        at[2] = clock();
    }

    // The same; returns the tries the last lane took.
    template <typename Clock>
    inline uint32_t scatter(
        const float* cells, uint32_t* frames, uint32_t* at, Clock clock
    ) {
        take(kRandom, frames, layout::kRandom);
        for (uint32_t k = 0; k < 6; k++) {
            take(kOrigin + k, frames, layout::kOrigin + k);
            take(kCarried + k, frames, layout::kCarried + k);  // and the light's 3
        }
        take(kFar, frames, layout::kFar);
        take_cells(cells, frames, 8);
        settled(kSphere + 7);
        at[0] = clock();
        shade_lanes();
        mix_lanes();
        uint32_t tries = 0;
        do {
            try_lanes();
            tries++;
        } while (any_left() && tries < 64);
        way_lanes();
        tensix_sync();
        at[1] = clock();
        give(kRandom, frames, layout::kRandom);
        for (uint32_t k = 0; k < 6; k++) {
            give(kOrigin + k, frames, layout::kOrigin + k);
            give(kCarried + k, frames, layout::kCarried + k);
        }
        at[2] = clock();
        return tries;
    }

}  // namespace unit
