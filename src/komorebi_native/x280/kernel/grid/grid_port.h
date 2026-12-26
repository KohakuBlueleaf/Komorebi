/* Grid port: the panel windows onto every core's control block, the command store and
 * the stop flag. The kernel only writes to the grid; it never reads it. */
#pragma once

#include "../kernel.h"

/* The broadcast channel a kernel's multicast does not take (NOC_MULTICAST_WRITE_VC is
 * class 2, buddy 0), so no line holds what a kernel's path reservation asks for. */
#define GRID_VC_CLASS 2u
#define GRID_VC_BUDDY 1u
/* A window aimed at one core: the channel of a kernel's plain writes. */
#define GRID_CORE_VC_CLASS 0u
#define GRID_CORE_VC_BUDDY 1u

/* The grid's windows: one a panel, or on a split card one a core of the island, whose
 * dispatchers' broadcasts would go round the same columns (hazards.md). */
static inline uint32_t grid_windows(const volatile kmd_args_t* arguments) {
    return arguments->panels != 0 ? (uint32_t)arguments->panels : arguments->rect[0][1];
}

static inline uint32_t grid_window(const kmd_t* dispatcher, uint32_t number) {
    return (dispatcher->args->panels != 0 ? KMD_WIN_PANEL0 : KMD_WIN_CORES) + number;
}

/* The control blocks window `number` writes to. */
static inline volatile uint8_t* grid_control(const kmd_t* dispatcher, uint32_t number) {
    return dispatcher->control + number * NOC_2M_WINDOW_STRIDE;
}

/* Programs the posted windows aimed at the control block `control` of the grid's cores.
 * Returns KMD_ERROR_NONE or KMD_ERROR_WINDOW. */
static inline uint32_t grid_open(kmd_t* dispatcher, uint32_t control) {
    const volatile kmd_args_t* arguments = dispatcher->args;
    volatile const uint32_t* cores = (
        (volatile const uint32_t*)(dispatcher->lim + KMD_LIM_COORDS)
    );
    dispatcher->opened |= 1u;
    const uint32_t windows = grid_windows(arguments);
    for (uint32_t w = 0; w < windows; w++) {
        uint32_t corners[4];
        if (arguments->panels != 0) {
            for (uint32_t i = 0; i < 4; i++) {
                corners[i] = arguments->rect[w][i];
            }
        } else {
            const uint32_t core = cores[arguments->rect[0][0] + w];
            if (core == 0) {
                return KMD_ERROR_WINDOW;
            }
            corners[0] = corners[2] = core & 0xFFFFu;
            corners[1] = corners[3] = core >> 16;
        }
        const int multicast = corners[0] != corners[2] || corners[1] != corners[3];
        const uint32_t slot = grid_window(dispatcher, w);
        noc_tlb_2m_t programmed;
        volatile void* window = (
            noc_configure_tlb_2m_mcast(
                slot,
                corners[0],
                corners[1],
                corners[2],
                corners[3],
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
        programmed.static_vc = 1u; /* a bound and the line after it stay in order */
        programmed.static_vc_class = multicast ? GRID_VC_CLASS : GRID_CORE_VC_CLASS;
        programmed.static_vc_buddy = multicast ? GRID_VC_BUDDY : GRID_CORE_VC_BUDDY;
        (void)noc_configure_tlb_2m_ext(slot, &programmed, 0);
        if (noc_verify_tlb_2m(slot, &programmed) != 0) {
            return KMD_ERROR_WINDOW;
        }
        if (w == 0) {
            dispatcher->control = (volatile uint8_t*)window + control;
        }
        dispatcher->windows = w + 1;
    }
    return KMD_ERROR_NONE;
}

/* Stores the command `line` into mailbox slot `slot` of every core: one 64-byte vector
 * store a window, then a fence so the stores leave now. */
KMD_HOT void grid_store_command(
    kmd_t* dispatcher, uint32_t slot, const uint64_t* line
) {
    const uint32_t offset = KM_CONTROL_RING + slot * (uint32_t)sizeof(km_command_t);
    for (uint32_t w = 0; w < dispatcher->windows; w++) {
        kmd_store_line(grid_control(dispatcher, w) + offset, line);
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
    for (uint32_t w = 0; w < dispatcher->windows; w++) {
        *(volatile uint32_t*)(
            grid_control(dispatcher, w) + KM_CONTROL_DONE + 16u * slot + 12u
        ) = sequence;
    }
    x280_fence_ow();
}

/* An ordered run: the count of the cores that have left the command in `slot`, zero for
 * the next one there (km_completion.hpp), before its line. */
static inline void grid_store_left(kmd_t* dispatcher, uint32_t slot) {
    for (uint32_t w = 0; w < dispatcher->windows; w++) {
        *(volatile uint32_t*)(
            grid_control(dispatcher, w) + KM_CONTROL_DONE + 16u * slot
        ) = 0u;
    }
    x280_fence_ow();
}

/* Stores the ring bound into every core's control block through each window, the lines'
 * path: a line stored after it lands after it (README.md, the ring bound). */
static inline void grid_store_bound(kmd_t* dispatcher, uint32_t bound, uint64_t now) {
    for (uint32_t w = 0; w < dispatcher->windows; w++) {
        *(volatile uint32_t*)(grid_control(dispatcher, w) + KM_CONTROL_BOUND) = bound;
    }
    x280_fence_ow();
    dispatcher->bound = bound;
    dispatcher->bound_mtime = now;
    dispatcher->bound_writes++;
    dispatcher->bound_high = (
        bound > dispatcher->bound_high ? bound : dispatcher->bound_high
    );
}

/* Stores a nonzero stop flag into every core's control block through each window that
 * opened: every wait on the grid gives up. */
static inline void grid_stop(kmd_t* dispatcher) {
    for (uint32_t w = 0; w < dispatcher->windows; w++) {
        *(volatile uint32_t*)(grid_control(dispatcher, w) + KM_CONTROL_STOP) = 1u;
    }
    x280_fence_ow();
}

/* Clears the grid's windows. */
static inline void grid_close(kmd_t* dispatcher) {
    x280_fence_ow();
    if (dispatcher->opened & 1u) {
        const uint32_t windows = grid_windows(dispatcher->args);
        for (uint32_t w = 0; w < windows; w++) {
            noc_clear_tlb_2m(grid_window(dispatcher, w));
        }
        dispatcher->opened &= ~1u;
    }
}
