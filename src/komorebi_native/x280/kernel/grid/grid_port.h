/* Grid port: the panel windows onto every core's control block, the command store and
 * the stop flag. The kernel only writes to the grid; it never reads it. */
#pragma once

#include "../kernel.h"

/* The broadcast channel a kernel's multicast does not take (NOC_MULTICAST_WRITE_VC is
 * class 2, buddy 0), so no line holds what a kernel's path reservation asks for. */
#define GRID_VC_CLASS 2u
#define GRID_VC_BUDDY 1u

/* Programs one posted window per panel aimed at the control block `control` of every
 * core in the panel's rectangle. Returns KMD_ERROR_NONE or KMD_ERROR_WINDOW. */
static inline uint32_t grid_open(kmd_t* dispatcher, uint32_t control) {
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        const volatile uint32_t* rectangle = dispatcher->args->rect[panel];
        const uint32_t x_start = rectangle[0];
        const uint32_t y_start = rectangle[1];
        const uint32_t x_end = rectangle[2];
        const uint32_t y_end = rectangle[3];
        const int multicast = !(x_start == x_end && y_start == y_end);
        noc_tlb_2m_t programmed;
        volatile void* window = (
            noc_configure_tlb_2m_mcast(
                KMD_WIN_PANEL0 + panel,
                x_start,
                y_start,
                x_end,
                y_end,
                0,
                NOC_ORDER_POSTED,
                multicast,
                0u,
                &programmed
            )
        );
        if (window == 0) {
            return KMD_ERROR_WINDOW;
        }
        dispatcher->opened |= 1u << panel;
        if (multicast) {
            programmed.static_vc = 1u;
            programmed.static_vc_class = GRID_VC_CLASS;
            programmed.static_vc_buddy = GRID_VC_BUDDY;
            (void)noc_configure_tlb_2m_ext(KMD_WIN_PANEL0 + panel, &programmed, 0);
        }
        if (noc_verify_tlb_2m(KMD_WIN_PANEL0 + panel, &programmed) != 0) {
            return KMD_ERROR_WINDOW;
        }
        dispatcher->control[panel] = (volatile uint8_t*)window + control;
    }
    return KMD_ERROR_NONE;
}

/* Stores the command `line` into mailbox slot `slot` of every core: one 64-byte vector
 * store per panel, then a fence so the stores leave now. */
KMD_HOT void grid_store_command(
    kmd_t* dispatcher, uint32_t slot, const uint64_t* line
) {
    const uint32_t offset = KM_CONTROL_RING + slot * (uint32_t)sizeof(km_command_t);
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        kmd_store_line(dispatcher->control[panel] + offset, line);
    }
    x280_fence_ow();
}

/* The number of a line that no core sees: the next one, or in an ordered run, whose
 * cores miss none of theirs, one of a count of its own. */
static inline uint32_t sequence_apart(kmd_t* dispatcher) {
    uint32_t* last = dispatcher->ordered ? &dispatcher->apart : &dispatcher->sequence;
    *last += *last + 1u == 0u ? 2u : 1u;
    return *last;
}

/* A command given up in an ordered run, its cores out of it: every core's word that all
 * have left it (km_ordered.hpp), which its own cores did not tell. */
KMD_COLD __attribute__((noinline)) void grid_tell_left(
    kmd_t* dispatcher, uint32_t slot, uint32_t sequence
) {
    x280_fence_ow();
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        *(volatile uint32_t*)(
            dispatcher->control[panel] + KM_CONTROL_DONE + 16u * slot + 12u
        ) = sequence;
    }
    x280_fence_ow();
}

/* An ordered run: the count of the cores that have left the command in `slot`, zero for
 * the next one there (km_completion.hpp), before its line. */
static inline void grid_store_left(kmd_t* dispatcher, uint32_t slot) {
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        *(volatile uint32_t*)(
            dispatcher->control[panel] + KM_CONTROL_DONE + 16u * slot
        ) = 0u;
    }
    x280_fence_ow();
}

/* Stores the ring bound into every core's control block through each panel, the lines'
 * path: a line stored after it lands after it (README.md, the ring bound). */
static inline void grid_store_bound(kmd_t* dispatcher, uint32_t bound, uint64_t now) {
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        *(volatile uint32_t*)(dispatcher->control[panel] + KM_CONTROL_BOUND) = bound;
    }
    x280_fence_ow();
    dispatcher->bound = bound;
    dispatcher->bound_mtime = now;
    dispatcher->bound_writes++;
    dispatcher->bound_high = (
        bound > dispatcher->bound_high ? bound : dispatcher->bound_high
    );
}

/* Stores a nonzero stop flag into every core's control block through each panel that
 * opened: every wait on the grid gives up. */
static inline void grid_stop(kmd_t* dispatcher) {
    for (uint32_t panel = 0; panel < dispatcher->panels; panel++) {
        if (dispatcher->control[panel] != 0) {
            *(volatile uint32_t*)(dispatcher->control[panel] + KM_CONTROL_STOP) = 1u;
        }
    }
    x280_fence_ow();
}

/* Clears the panel windows that were programmed. */
static inline void grid_close(kmd_t* dispatcher) {
    x280_fence_ow();
    for (uint32_t panel = 0; panel < 2; panel++) {
        if (dispatcher->opened & (1u << panel)) {
            noc_clear_tlb_2m(KMD_WIN_PANEL0 + panel);
            dispatcher->opened &= ~(1u << panel);
        }
    }
}
