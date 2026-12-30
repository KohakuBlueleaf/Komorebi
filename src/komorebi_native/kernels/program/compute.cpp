// The runtime's compute of a run of programs: the hardware start-up (a load's, in a
// run whose groups switch), then for each command the part of its program, its call.
#include <stdint.h>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "komorebi/device/overlays/km_overlay.hpp"
#include "komorebi/device/km_worker.hpp"

#if !defined(KM_PROGRAM_SWITCH) && \
    (!defined(KM_PROGRAM_CB_IN) || !defined(KM_PROGRAM_CB_OUT))
#error "the host names the start-up buffers (KM_PROGRAM_CB_IN and KM_PROGRAM_CB_OUT)"
#endif

namespace km {
    // the kept fields this CPU holds a fill of, a bit a buffer index (fields_held_word)
    uint32_t fields_held __attribute__((used, externally_visible)) = 0;
}  // namespace km

void kernel_main() {
    km::Compute compute;
#if defined(KM_PROGRAM_SWITCH)
    uint32_t started = km::kSwitchNone;  // the program whose load ran the start-up
#endif
#if !defined(KM_PROGRAM_SWITCH)
    compute_kernel_hw_startup(KM_PROGRAM_CB_IN, KM_PROGRAM_CB_OUT);
#endif
    compute.run([&](const km_command_t& command) {
        if (km::handler(command) == KM_HANDLER_LOAD) {
            // a load: parked until the reader set up, then this core's own view; the
            // program's part runs the hardware start-up on its formats when called
            const uint32_t control = compute.control();
            const uint32_t follower = 1 + km::kOverlayPartHere - km::kOverlayPartUnpack;
            if (!km::program_follow(
                control, follower, command.sequence, compute.wait_limit()
            )) {
                return;
            }
            const km::Buffers mask = km::program_mask(control);
            UNPACK((km::set_up_buffers<true, false, false>(
                km::program_buffers(control), mask
            )));
            PACK((km::set_up_buffers<false, true, true>(
                km::program_buffers(control), mask
            )));
            compute.forget(~0u);  // a clear looks at this program's buffers alone
            km::fields_held &= ~mask.low;  // the buffers set up anew hold no fill
        } else if (km::handler(command) - 1u >= KM_HANDLER_USER_MAX) {
            return;  // NOP: no program's
        }
#if defined(KM_PROGRAM_SWITCH)
        else if (started != km::program(command)) {
            // the hardware was not started for this program: no unpack, math or pack
            UNPACK((km::command_gave_up(
                compute.control(),
                km::kStCompute,
                km::kGaveOverlay,
                km::kWhereProgramStart,
                0,
                command.sequence
            )));
            return;
        }
#endif
        km::Overlay program(compute, km::program_overlay(km::program(command)));
        if (!program.load()) {
            return;  // the give-up path
        }
        program.call(command);
#if defined(KM_PROGRAM_SWITCH)
        if (km::handler(command) == KM_HANDLER_LOAD) {
            started = km::program(command);
        }
#endif
    });
}
