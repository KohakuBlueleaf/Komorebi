// The cell step in pack's own vector registers (RISC-V vector extension, 4 floats
// each), 8 rays at a time: loaded from the messages, worked on, stored back.
#pragma once

#include <riscv_vector.h>
#include <stdint.h>

#include "layout.hpp"

namespace registers {

    constexpr uint32_t kTogether = 8;  // rays, a pair of registers a value
    using Floats = vfloat32m2_t;
    using Words = vuint32m2_t;
    using Mask = vbool16_t;

    inline Floats floats(Words x) {
        return __riscv_vreinterpret_v_u32m2_f32m2(x);
    }

    inline Words words(Floats x) {
        return __riscv_vreinterpret_v_f32m2_u32m2(x);
    }

    // 1 / x: x of any sign, not 0.
    inline Floats inverse(Floats x, size_t n) {
        const Words sign = __riscv_vand_vx_u32m2(words(x), 0x80000000u, n);
        const Words size = __riscv_vand_vx_u32m2(words(x), 0x7FFFFFFFu, n);
        Floats y = (
            floats(
                __riscv_vor_vv_u32m2(__riscv_vrsub_vx_u32m2(size, 0x7EF311C7u, n), sign, n)
            )
        );
#pragma GCC unroll 3
        for (uint32_t turn = 0; turn < 3; turn++) {
            Floats left = __riscv_vfmv_v_f_f32m2(2.0f, n);
            left = __riscv_vfnmsac_vv_f32m2(left, x, y, n);
            y = __riscv_vfmul_vv_f32m2(y, left, n);
        }
        return y;
    }

    inline Floats root(Floats x, size_t n) {
        Floats y = (
            floats(__riscv_vrsub_vx_u32m2(
                __riscv_vsrl_vx_u32m2(words(x), 1, n), 0x5F3759DFu, n
            ))
        );
        const Floats half = __riscv_vfmul_vf_f32m2(x, 0.5f, n);
#pragma GCC unroll 3
        for (uint32_t turn = 0; turn < 3; turn++) {
            const Floats square = __riscv_vfmul_vv_f32m2(y, y, n);
            Floats left = __riscv_vfmv_v_f_f32m2(1.5f, n);
            left = __riscv_vfnmsac_vv_f32m2(left, half, square, n);
            y = __riscv_vfmul_vv_f32m2(y, left, n);
        }
        return __riscv_vfmul_vv_f32m2(x, y, n);
    }

    [[gnu::noinline]] void walk(const float* cells, uint32_t* frames) {
        constexpr ptrdiff_t kStride = 4 * layout::kFrameWords;
        const size_t n = __riscv_vsetvl_e32m2(kTogether);
        for (uint32_t first = 0; first < layout::kLanes; first += kTogether) {
            uint32_t* frame = frames + first * layout::kFrameWords;
            const float* values = reinterpret_cast<const float*>(frame);
            const Words cell = (
                __riscv_vlse32_v_u32m2(frame + layout::kCell, kStride, n)
            );
            const Words place = __riscv_vsll_vx_u32m2(cell, 5, n);
            Floats half = __riscv_vfmv_v_f_f32m2(0.0f, n);
            Floats square = half;
#pragma GCC unroll 3
            for (uint32_t k = 0; k < 3; k++) {
                const Floats off = (
                    __riscv_vfsub_vv_f32m2(
                        __riscv_vlse32_v_f32m2(values + layout::kOrigin + k, kStride, n),
                        __riscv_vluxei32_v_f32m2(cells + k, place, n),
                        n
                    )
                );
                const Floats way = (
                    __riscv_vlse32_v_f32m2(values + layout::kWay + k, kStride, n)
                );
                half = __riscv_vfmacc_vv_f32m2(half, off, way, n);
                square = __riscv_vfmacc_vv_f32m2(square, off, off, n);
            }
            const Floats radius = __riscv_vluxei32_v_f32m2(cells + 3, place, n);
            Floats inside = __riscv_vfmul_vv_f32m2(half, half, n);
            inside = __riscv_vfsub_vv_f32m2(inside, square, n);
            inside = __riscv_vfmacc_vv_f32m2(inside, radius, radius, n);
            Mask met = (
                __riscv_vmand_mm_b16(
                    __riscv_vmfgt_vf_f32m2_b16(radius, 0.0f, n),
                    __riscv_vmfgt_vf_f32m2_b16(inside, 0.0f, n),
                    n
                )
            );
            Floats far = (
                __riscv_vfneg_v_f32m2(
                    __riscv_vfadd_vv_f32m2(half, root(inside, n), n), n
                )
            );
            met = (
                __riscv_vmand_mm_b16(met, __riscv_vmfgt_vf_f32m2_b16(far, 0.001f, n), n)
            );
            far = (
                __riscv_vmerge_vvm_f32m2(__riscv_vfmv_v_f_f32m2(1e30f, n), far, met, n)
            );
            __riscv_vsse32_v_f32m2(
                reinterpret_cast<float*>(frame) + layout::kFar, kStride, far, n
            );

            Floats nearest = __riscv_vfmv_v_f_f32m2(1e30f, n);
            Words after = __riscv_vmv_v_x_u32m2(4096, n);
#pragma GCC unroll 3
            for (uint32_t k = 0; k < 3; k++) {
                const Floats way = (
                    __riscv_vlse32_v_f32m2(values + layout::kWay + k, kStride, n)
                );
                const Floats origin = (
                    __riscv_vlse32_v_f32m2(values + layout::kOrigin + k, kStride, n)
                );
                const Words at = (
                    __riscv_vand_vx_u32m2(__riscv_vsrl_vx_u32m2(cell, 4 * k, n), 15, n)
                );
                const Mask up = __riscv_vmfgt_vf_f32m2_b16(way, 0.0f, n);
                const Words wall = __riscv_vadd_vx_u32m2_mu(up, at, at, 1, n);
                const Floats there = (
                    __riscv_vfmul_vv_f32m2(
                        __riscv_vfsub_vv_f32m2(
                            __riscv_vfcvt_f_xu_v_f32m2(wall, n), origin, n
                        ),
                        inverse(way, n),
                        n
                    )
                );
                const Mask nearer = (
                    __riscv_vmand_mm_b16(
                        __riscv_vmfne_vf_f32m2_b16(way, 0.0f, n),
                        __riscv_vmflt_vv_f32m2_b16(there, nearest, n),
                        n
                    )
                );
                nearest = __riscv_vmerge_vvm_f32m2(nearest, there, nearer, n);
                // The cell beside it; past the grid's last or first cell none.
                Words beside = __riscv_vsub_vx_u32m2(cell, 1u << 4 * k, n);
                beside = __riscv_vadd_vx_u32m2_mu(up, beside, cell, 1u << 4 * k, n);
                Words edge = __riscv_vmv_v_x_u32m2(0, n);
                edge = __riscv_vmerge_vxm_u32m2(edge, 15, up, n);
                beside = (
                    __riscv_vmerge_vxm_u32m2(
                        beside, 4096, __riscv_vmseq_vv_u32m2_b16(at, edge, n), n
                    )
                );
                after = __riscv_vmerge_vvm_u32m2(after, beside, nearer, n);
            }
            after = __riscv_vmerge_vvm_u32m2(after, cell, met, n);
            __riscv_vsse32_v_u32m2(frame + layout::kCell, kStride, after, n);
        }
    }

}  // namespace registers
