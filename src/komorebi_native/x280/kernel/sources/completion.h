/* Completion table: the busy mailbox slots, their sequence, request and deadline, and
 * the acknowledgement words the groups' leaders push into LIM, one per slot. */
#pragma once

#include "../grid/grid_port.h"
#include "../kernel.h"
#include "ring.h"

/* The slot's ack line as one 64-bit word: the ack word, then the result word. */
static inline volatile const uint64_t* slot_ack(
    const kmd_t* dispatcher, uint32_t slot
) {
    return (
        (volatile const uint64_t*)(
            dispatcher->lim + KMD_LIM_ACKS + slot * KM_ACK_STRIDE
        )
    );
}

/* The lowest free slot, or KM_RING_SLOTS if every slot in use is busy. */
static inline uint32_t slot_free(const kmd_t* dispatcher) {
    if (dispatcher->ordered) { /* the one slot the cores look for the next command in */
        const uint32_t next = dispatcher->sequence + 1u;
        const uint32_t slot = (next == 0u ? 1u : next) % dispatcher->depth;
        return dispatcher->busy & (1ull << slot) ? KM_RING_SLOTS : slot;
    }
    for (uint32_t slot = 0; slot < dispatcher->depth; slot++) {
        if (!(dispatcher->busy & (1ull << slot))) {
            return slot;
        }
    }
    return KM_RING_SLOTS;
}

#ifdef KMD_TRACE
/* Test builds: entry {kind | slot << 8 | source << 16, request, group, mtime} into the
 * trace part from its second line on; the first entry that does not fit, the header. */
static inline void trace(
    kmd_t* dispatcher, uint32_t kind, uint32_t slot, uint32_t request
) {
    if (
        64u + 16u * (dispatcher->traced + 1u) > KMD_TRACE_PART(dispatcher->upload_bytes)
    ) {
        if (dispatcher->untraced++ == 0u && dispatcher->upload_bytes >= 64u) {
            const uint32_t header[4] = {KMD_TRACE_MARK, dispatcher->traced, 1u, 0u};
            kmd_store_chunk((volatile uint8_t*)dispatcher->upload, header);
        }
        return;
    }
    const uint32_t entry[4] = {
        kind | slot << 8 | (uint32_t)dispatcher->slot_source[slot] << 16,
        request,
        dispatcher->slot_group[slot],
        (uint32_t)x280_mtime()
    };
    kmd_store_chunk(
        (volatile uint8_t*)dispatcher->upload + 64u + 16u * dispatcher->traced, entry
    );
    dispatcher->traced++;
}
#else
#define trace(dispatcher, kind, slot, request) ((void)0)
#endif

/* Marks `slot` busy with command `sequence` (`handler`) of `request` of `source` for
 * `group`, submitted at `now` (trace entry `how`); `result`: it has KM_FLAG_RESULT. */
static inline void slot_take(
    kmd_t* dispatcher,
    uint32_t slot,
    uint32_t sequence,
    uint32_t request,
    uint32_t source,
    uint32_t handler,
    uint32_t group,
    uint64_t now,
    uint64_t ticks,
    uint32_t result,
    uint32_t how
) {
    dispatcher->slot_sequence[slot] = sequence;
    dispatcher->slot_request[slot] = request;
    dispatcher->slot_group[slot] = group;
    dispatcher->slot_source[slot] = (uint8_t)source;
    dispatcher->slot_handler[slot] = (uint8_t)handler;
    dispatcher->slot_lost[slot] = 0;
    dispatcher->ring[source].busy_count++;
    dispatcher->slot_submitted[slot] = now;
    dispatcher->slot_deadline[slot] = now + ticks;
    dispatcher->busy |= 1ull << slot;
    dispatcher->result_busy |= result ? 1ull << slot : 0u;
    if (++dispatcher->busy_count > dispatcher->max_busy) {
        dispatcher->max_busy = dispatcher->busy_count;
    }
    trace(dispatcher, how, slot, request);
    (void)how;
}

/* Whether cores [first, first + count) are not all in the grid; written without a sum,
 * so no value of either wraps into the grid. */
static inline int group_outside(
    const kmd_t* dispatcher, uint32_t first, uint32_t count
) {
    return count == 0 || first > dispatcher->cores || count > dispatcher->cores - first;
}

/* A flat group as this island's part in its cores from its base, first | count << 16
 * (0: none; no islands: itself). Link cores k on: after its ranks, never cut. */
static inline uint32_t island_part(const kmd_t* dispatcher, uint32_t group) {
    if (dispatcher->island_count == 0) {
        return group;
    }
    const uint32_t first = group & 0xFFFFu, end = first + (group >> 16);
    if (KM_GROUP_IS_LINK(first)) {
        const uint32_t core = (
            dispatcher->island_base + dispatcher->island_count + first -
            KM_GROUP_LINK_BASE
        );
        return core | (group >> 16) << 16;
    }
    const uint32_t low = dispatcher->island_first;
    const uint32_t high = low + dispatcher->island_count;
    const uint32_t start = first > low ? first : low, stop = end < high ? end : high;
    return (
        stop > start
            ? (start - low + dispatcher->island_base) | (stop - start) << 16
            : 0u
    );
}

/* Bits [low, high) of a 64-bit word, for low <= high <= 64. */
static inline uint64_t bits_between(uint32_t low, uint32_t high) {
    const uint64_t below_high = high >= 64u ? ~0ull : (1ull << high) - 1u;
    return below_high & ~(low >= 64u ? ~0ull : (1ull << low) - 1u);
}

/* Cores [first, first + count) as two 64-bit words; the group lies inside the grid. */
static inline void group_bits(uint32_t first, uint32_t count, uint64_t bits[2]) {
    const uint32_t end = first + count;
    bits[0] = bits_between(first < 64u ? first : 64u, end < 64u ? end : 64u);
    bits[1] = bits_between(first > 64u ? first - 64u : 0u, end > 64u ? end - 64u : 0u);
}

/* Whether every core of [first, first + count) holds program field `program`. */
static inline int program_held(
    const kmd_t* dispatcher, uint32_t program, uint32_t first, uint32_t count
) {
    if (program >= KMD_PROGRAMS_MAX) {
        return 0;
    }
    uint64_t bits[2];
    group_bits(first, count, bits);
    const uint64_t* holds = dispatcher->holds[program];
    return ((bits[0] & ~holds[0]) | (bits[1] & ~holds[1])) == 0;
}

/* A load: cores [first, first + count) hold program field `program` and no other. */
KMD_COLD void program_move(
    kmd_t* dispatcher, uint32_t program, uint32_t first, uint32_t count
) {
    uint64_t bits[2];
    group_bits(first, count, bits);
    for (uint32_t other = 0; other < KMD_PROGRAMS_MAX; other++) {
        dispatcher->holds[other][0] &= ~bits[0];
        dispatcher->holds[other][1] &= ~bits[1];
    }
    dispatcher->holds[program][0] |= bits[0];
    dispatcher->holds[program][1] |= bits[1];
}

/* The end (last core + 1) of a busy slot's group (below the bound) sharing a core with
 * [first, first + count), the furthest if several; 0 if none. Groups: in the grid. */
KMD_COLD uint32_t
slots_overlap(const kmd_t* dispatcher, uint32_t first, uint32_t count) {
    uint32_t end = 0;
    for (uint32_t slot = 0; slot < dispatcher->bound; slot++) {
        const uint32_t busy_group = dispatcher->slot_group[slot];
        const uint32_t busy_first = busy_group & 0xFFFFu;
        const uint32_t busy_end = busy_first + (busy_group >> 16);
        if (
            (dispatcher->busy & (1ull << slot)) && busy_first < first + count &&
            first < busy_end && busy_end > end
        ) {
            end = busy_end;
        }
    }
    return end;
}

/* Group allocator: the lowest first core of this island's ranks (all cores: no islands)
 * such that [first, first + count) overlaps no busy slot's group, or KMD_NO_FIRST. */
static inline uint32_t group_alloc(const kmd_t* dispatcher, uint32_t count) {
    const uint32_t island = dispatcher->island_count != 0;
    const uint32_t low = island ? dispatcher->island_base : 0;
    const uint32_t high = island ? low + dispatcher->island_count : dispatcher->cores;
    uint32_t first = low;
    while (first <= high && count <= high - first) {
        const uint32_t end = slots_overlap(dispatcher, first, count);
        if (end == 0) {
            return first;
        }
        first = end;
    }
    return KMD_NO_FIRST;
}

/* The wake owed to each source rejected busy: a slot freed or the queue has room. */
static inline void sources_wake(kmd_t* dispatcher) {
    for (uint32_t source = 0; source < KMD_SOURCES; source++) {
        if (dispatcher->waits & (1u << source)) {
            dispatcher->ring[source].owed--;
            ring_push(&dispatcher->ring[source], 0, KMD_EVENT_WAKE, 0);
        }
    }
    dispatcher->waits = 0;
}

/* KMD_EVENT_LINK on the host ring: KMD_LINK_* `what` of link core `k`, naming host
 * command `request` (0: none); none without room. */
static inline void link_event(
    kmd_t* dispatcher, uint32_t request, uint32_t k, uint32_t what, uint32_t ticks
) {
    kmd_ring_t* ring = &dispatcher->ring[KMD_SRC_HOST];
    if (ring->events == 0 || !ring_room(ring)) {
        return;
    }
    ring_push(ring, request, KMD_EVENT_LINK | (k | what << 8) << 8, ticks);
}

/* link.h: a freed slot of the link's (a crossing's local part, a LINK command). */
KMD_COLD int link_freed(
    kmd_t* dispatcher, uint32_t slot, uint32_t status, uint32_t ticks, uint64_t now
);
static inline void link_gave(kmd_t* dispatcher, uint32_t source);

/* The ring bound lowered a step when no busy slot is within two steps under it and it
 * has held KMD_BOUND_HOLD_TICKS. No slot at or above it is busy (bound_raise). */
static inline void bound_lower(kmd_t* dispatcher, uint64_t now) {
    const uint32_t bound = dispatcher->bound;
    if (KMD_EXPECT(
        bound >= 2u * KMD_BOUND_STEP &&
            now - dispatcher->bound_mtime >= KMD_BOUND_HOLD_TICKS &&
            (dispatcher->busy >> (bound - 2u * KMD_BOUND_STEP)) == 0,
        0
    )) {
        grid_store_bound(dispatcher, bound - KMD_BOUND_STEP, now);
    }
}

/* The ring bound raised over `slot`, the highest busy slot with it, before its line is
 * stored: rounded up to KMD_BOUND_STEP, at most the depth. */
KMD_COLD void bound_raise(kmd_t* dispatcher, uint32_t slot, uint64_t now) {
    const uint32_t bound = (slot + KMD_BOUND_STEP) / KMD_BOUND_STEP * KMD_BOUND_STEP;
    grid_store_bound(
        dispatcher, bound < dispatcher->depth ? bound : dispatcher->depth, now
    );
}

/* inspect.h: a given-up slot freed, its TIMEOUT (and link) events sent. */
KMD_COLD void inspect_give_up(kmd_t* dispatcher, uint32_t slot, uint64_t now);

/* Sweeps busy slots' ack lines below the bound; one showing its sequence is freed:
 * KM_EVENT_DONE {auxiliary first core | sequence low 16 << 8, ticks time/result}. */
KMD_HOT void slots_sweep(kmd_t* dispatcher) {
    x280_fence_ir();
    uint64_t now = 0;
    for (uint32_t slot = 0; slot < dispatcher->bound; slot++) {
        if (!(dispatcher->busy & (1ull << slot))) {
            continue;
        }
        const uint64_t line = *slot_ack(dispatcher, slot);
        if ((uint32_t)line != KM_ACK(dispatcher->slot_sequence[slot])) {
            continue;
        }
        if (now == 0) {
            now = x280_mtime();
        }
        if (dispatcher->slot_lost[slot] != 0) { /* its cores left on the abort */
            inspect_give_up(dispatcher, slot, now);
            continue;
        }
        uint32_t ticks = (uint32_t)(now - dispatcher->slot_submitted[slot]);
        const uint64_t result = dispatcher->result_busy & (1ull << slot);
        if (result) {
            dispatcher->result_busy &= ~(1ull << slot);
            dispatcher->last_result = ticks = (uint32_t)(line >> 32);
            dispatcher->results++;
        }
        dispatcher->busy &= ~(1ull << slot);
        dispatcher->busy_count--;
        trace(dispatcher, KMD_TRACE_FREE, slot, dispatcher->slot_request[slot]);
        kmd_ring_t* ring = &dispatcher->ring[dispatcher->slot_source[slot]];
        ring->busy_count--;
        if (dispatcher->messages.end ==
            slot + 1u) { /* a dynamic run's end command: no event */
            dispatcher->messages.end = 0;
        } else if (
            !(dispatcher->link_slots & (1ull << slot)) ||
            !link_freed(dispatcher, slot, KM_EVENT_DONE, ticks, now)
        ) {
            const uint32_t auxiliary = (
                (dispatcher->slot_group[slot] & KM_EVENT_AUXILIARY_LOW) |
                (dispatcher->slot_sequence[slot] & KM_EVENT_SEQUENCE_MASK)
                    << KM_EVENT_SEQUENCE_SHIFT
            );
            ring_push(
                ring,
                dispatcher->slot_request[slot],
                KM_EVENT_DONE | auxiliary << 8,
                ticks
            );
        }
        dispatcher->last_event_mtime = now;
        if (dispatcher->waits) {
            sources_wake(dispatcher);
        }
    }
    if (now != 0) { /* a slot freed */
        bound_lower(dispatcher, now);
    }
}

/* An ordered run's oldest busy slot; its deadline counts from when it became that. The
 * others may wait on the cores for it: none is late before its turn. */
static inline uint32_t oldest_slot(kmd_t* dispatcher, uint64_t now) {
    uint32_t oldest = KM_RING_SLOTS;
    for (uint32_t slot = 0; slot < dispatcher->bound; slot++) {
        if (
            (dispatcher->busy & (1ull << slot)) &&
            (
                oldest == KM_RING_SLOTS ||
                (int32_t)(
                    dispatcher->slot_sequence[slot] - dispatcher->slot_sequence[oldest]
                ) < 0
            )
        ) {
            oldest = slot;
        }
    }
    if (
        oldest != KM_RING_SLOTS &&
        dispatcher->slot_sequence[oldest] != dispatcher->oldest
    ) {
        dispatcher->oldest = dispatcher->slot_sequence[oldest];
        dispatcher->oldest_mtime = now;
    }
    return oldest;
}

/* The busy slot (below the ring bound) whose deadline passed first, if any passed at
 * `now`; else KM_RING_SLOTS. A timeout names the command that ran out first. */
static inline uint32_t slots_late(kmd_t* dispatcher, uint64_t now) {
    const uint32_t ordered = dispatcher->ordered;
    const uint32_t oldest = ordered ? oldest_slot(dispatcher, now) : KM_RING_SLOTS;
    uint32_t late = KM_RING_SLOTS;
    for (uint32_t slot = 0; slot < dispatcher->bound; slot++) {
        uint64_t deadline = dispatcher->slot_deadline[slot];
        if (!(dispatcher->busy & (1ull << slot)) || now <= deadline) {
            continue;
        }
        /* deadline 0: at once, for it did not leave; lost: a link core hung */
        if (ordered && deadline != 0 && dispatcher->slot_lost[slot] == 0) {
            const uint64_t whole = deadline - dispatcher->slot_submitted[slot];
            if (slot != oldest || now <= dispatcher->oldest_mtime + whole) {
                continue;
            }
        }
        if (late == KM_RING_SLOTS || deadline < dispatcher->slot_deadline[late]) {
            late = slot;
        }
    }
    return late;
}

/* Submits `line` into free `slot` for command `request` of `source` (trace entry
 * `how`): the next sequence (not 0, not the slot's last) and the landing words. */
KMD_HOT void command_submit(
    kmd_t* dispatcher,
    uint64_t* line,
    uint32_t slot,
    uint32_t request,
    uint32_t source,
    uint64_t now,
    uint64_t ticks,
    uint32_t how
) {
    const uint32_t header = (uint32_t)(line[0] >> 32);
    uint32_t sequence = ++dispatcher->sequence;
    while (
        sequence == 0 ||
        (!dispatcher->ordered && sequence == dispatcher->slot_sequence[slot])
    ) {
        sequence = ++dispatcher->sequence;
    }
    line[0] = sequence | ((uint64_t)((header & 0xFF00FFFFu) | (slot << 16)) << 32);
    for (uint32_t landing = 2; landing < 8; landing += 2) {
        line[landing] = (line[landing] & ~(uint64_t)0xFFFFFFFFu) | sequence;
    }
    if (KMD_EXPECT(slot >= dispatcher->bound, 0)) {
        bound_raise(dispatcher, slot, now);
    }
    if (dispatcher->ordered) {
        grid_store_left(dispatcher, slot);
    }
    grid_store_command(dispatcher, slot, line);
    dispatcher->commands++;
    /* The window (KMD_R_LAST) opens at the first command to cores, not at one the
     * dispatcher serves itself (the load's reset list, a ping, an inspect). */
    if (dispatcher->first_command_mtime == 0) {
        dispatcher->first_command_mtime = now;
    }
    const uint32_t result = (header >> 8) & KM_FLAG_RESULT;
    slot_take(
        dispatcher,
        slot,
        sequence,
        request,
        source,
        header & 0xFFu,
        island_part(dispatcher, (uint32_t)line[1]),
        now,
        ticks,
        result,
        how
    );
}
