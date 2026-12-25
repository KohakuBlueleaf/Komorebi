// Runs both segments of path.py's thread for the packets of rays, each way of running
// that this build has, on the pack thread; times and results to the output page.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "layout.hpp"
#ifdef TRISC_PACK
#include "scalar.hpp"
#if defined(__riscv_vector)
#include "registers.hpp"
#else
#include "unit.hpp"
#endif

namespace {

    using namespace layout;

    inline uint32_t wall() {
        asm volatile("" ::: "memory");
        const uint32_t now = *reinterpret_cast<volatile uint32_t*>(0xFFB121F0);
        asm volatile("" ::: "memory");
        return now;
    }

    // Every packet through `body(frames, times)`, then the rays' `words` to `out`.
    template <typename Body>
    void packets(uint32_t* frames, volatile uint32_t* times, Body body) {
        for (uint32_t packet = 0; packet < kPackets; packet++) {
            uint32_t at[4] = {};
            const uint32_t began = wall();
            body(frames + packet * kLanes * kFrameWords, at);
            at[3] = at[3] != 0 ? at[3] : wall();
            for (uint32_t k = 0; k < 3; k++) {
                times[packet * kTimes + k] = at[k] != 0 ? at[k] - began : 0;
            }
            times[packet * kTimes + 3] = at[3];
        }
    }

    // A way of running: both segments over copies of the rays kept in `work`.
    template <typename Walk, typename Scatter>
    void run(
        const uint32_t* in,
        uint32_t* work,
        volatile uint32_t* out,
        Walk walk,
        Scatter scatter
    ) {
        const uint32_t words = kRays * kFrameWords;
        for (uint32_t word = 0; word < words; word++) {
            work[word] = in[kWalkers + word];
        }
        packets(work, out, walk);
        for (uint32_t ray = 0; ray < kRays; ray++) {
            out[kStepOut + 2 * ray] = work[ray * kFrameWords + kFar];
            out[kStepOut + 2 * ray + 1] = work[ray * kFrameWords + kCell];
        }
        for (uint32_t word = 0; word < words; word++) {
            work[word] = in[kHitters + word];
        }
        packets(work, out + kScatterTimes, scatter);
        for (uint32_t ray = 0; ray < kRays; ray++) {
            for (uint32_t word = 0; word < kScatterWords; word++) {
                out[
                    kScatterOut + ray * kScatterWords + word
                ] = (work[ray * kFrameWords + kRandom + word]);
            }
        }
    }

    // A segment a ray at a time: only its whole time.
    template <void (*Segment)(const float*, uint32_t*)>
    void whole(const float* cells, uint32_t* frames, uint32_t* at) {
        const uint32_t began = wall();
        Segment(cells, frames);
        at[3] = wall() - began;
    }

}  // namespace
#endif

void kernel_main() {
    const uint32_t nonce = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(layout::kCbIn, layout::kCbOut);
    cb_wait_front(layout::kCbIn, 1);
    const uint32_t in_address = get_tile_address(layout::kCbIn, 0);
    const uint32_t out_address = get_tile_address(layout::kCbOut, 0);
#ifdef TRISC_PACK
    const uint32_t* in = reinterpret_cast<const uint32_t*>(in_address);
    const float* cells = reinterpret_cast<const float*>(in_address);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_address);
    uint32_t* work = reinterpret_cast<uint32_t*>(out_address) + kOutWords;
    volatile uint32_t* ways = out + kFirstWay;
    const auto each = [&](uint32_t way, auto walk, auto scatter) {
        run(in, work, ways + way * kWayWords, walk, scatter);
    };
    const auto alone = [&](uint32_t way, auto math) {
        using Math = decltype(math);
        each(
            way,
            [&](uint32_t* frames, uint32_t* at) {
                whole<scalar::walk<Math>>(cells, frames, at);
            },
            [&](uint32_t* frames, uint32_t* at) {
                whole<scalar::scatter<Math>>(cells, frames, at);
            }
        );
    };
#if defined(__riscv_vector)
    float x = 2.75f;
    asm volatile("" : "+r"(x));
    out[1] = static_cast<uint32_t>(static_cast<int32_t>(x));
    alone(1, scalar::Library());
    alone(2, scalar::Newton());
    alone(5, scalar::Exact());
    each(
        3,
        [&](uint32_t* frames, uint32_t* at) {
            whole<registers::walk>(cells, frames, at);
        },
        [&](uint32_t*, uint32_t* at) {
            at[3] = 1;
        }
    );
#else
    alone(0, scalar::Library());
    unit::setup();
    each(
        4,
        [&](uint32_t* frames, uint32_t* at) {
            unit::walk(cells, frames, at, wall);
            at[3] = 1;
        },
        [&](uint32_t* frames, uint32_t* at) {
            at[3] = unit::scatter(cells, frames, at, wall);
        }
    );
    tensix_sync();
#endif
    asm volatile("fence" ::: "memory");
    out[0] = nonce;
    asm volatile("fence" ::: "memory");
    (void)out[0];
    cb_reserve_back(layout::kCbOut, 1);
    cb_push_back(layout::kCbOut, 1);
#else
    (void)in_address;
    (void)out_address;
    (void)nonce;
#endif
}
