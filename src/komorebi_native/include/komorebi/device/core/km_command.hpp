// Commands in the ring: header and group fields, sequence order, group test, a rank's
// partition of a range, the scan for a core's next command. Free of tt-metal headers.
#pragma once

#include <stdint.h>

#include "../../abi/km_abi.h"

// The ring slots a kernel of this build can scan: the load's depth rounded up to a
// power of two (the host's define); a build without it: the whole ring.
#ifndef KM_RING_DEPTH_MAX
#define KM_RING_DEPTH_MAX KM_RING_SLOTS
#endif

// 1: a run whose cores take its commands in the order of their numbers, and end one
// without waiting for each other (load(ordered=True)).
#ifndef KM_ORDERED
#define KM_ORDERED 0
#endif

namespace km {

    static_assert(sizeof(km_command_t) == 64, "a command is one 64-byte line");
    static_assert(sizeof(km_event_t) == 16, "an event is one 16-byte chunk");

    constexpr uint32_t kCommandWords = 16;

    inline uint32_t handler(const km_command_t& command) {
        return command.hdr & 0xFFu;
    }

    inline uint32_t flags(const km_command_t& command) {
        return (command.hdr >> 8) & 0xFFu;
    }

    inline uint32_t slot(const km_command_t& command) {
        return (command.hdr >> 16) & 0xFFu;
    }

    // The command's program: 0 the run's own (first, or only) program.
    inline uint32_t program(const km_command_t& command) {
        return command.hdr >> 24;
    }

    inline uint32_t first(const km_command_t& command) {
        return command.group & 0xFFFFu;
    }

    inline uint32_t count(const km_command_t& command) {
        return command.group >> 16;
    }

    inline uint32_t make_hdr(
        uint32_t handler, uint32_t flags, uint32_t slot, uint32_t program = 0
    ) {
        return handler | flags << 8 | slot << 16 | program << 24;
    }

    inline uint32_t make_group(uint32_t first, uint32_t count) {
        return first | count << 16;
    }

    // True when `sequence` comes after `other` (signed difference: valid across wrap).
    inline bool newer(uint32_t sequence, uint32_t other) {
        return static_cast<int32_t>(sequence - other) > 0;
    }

    // True when rank `me` (an island's first rank + its local core) is in the
    // command's group.
    inline bool in_group(const km_command_t& command, uint32_t me) {
        return me - first(command) <
            count(command);  // unsigned: me < first wraps to a large value
    }

    // True when `group` and `other` (first | count << 16) share a core: the test that
    // holds a KM_FLAG_EXCLUSIVE command while an overlapping group is in flight.
    inline bool groups_overlap(uint32_t group, uint32_t other) {
        const uint32_t first = group & 0xFFFFu;
        const uint32_t count = group >> 16;
        const uint32_t other_first = other & 0xFFFFu;
        const uint32_t other_count = other >> 16;
        return (
            count != 0 && other_count != 0 && first < other_first + other_count &&
            other_first < first + count
        );
    }

    // Rank `index` of `count` takes items [start, start + len) of `items`: contiguous
    // parts covering every item once, the first items % count cores one item more.
    struct Partition {
        uint32_t start;
        uint32_t len;
    };

    inline Partition partition(uint32_t items, uint32_t index, uint32_t count) {
        const uint32_t base = items / count, extra = items % count;
        return {index * base + (index < extra ? index : extra), base + (index < extra)};
    }

    // Where core `me` reports a group [first_core, + size) of cores (`parent`; first
    // core: dispatcher), after `want` reports. One row of `row` cores: one level.
    struct Report {
        uint32_t parent;
        uint32_t want;
    };

    inline Report report_in(
        uint32_t first_core, uint32_t size, uint32_t me, uint32_t row
    ) {
        const uint32_t end = first_core + size;
        if (row == 0 || first_core / row == (end - 1) / row) {
            return {first_core, me == first_core ? size - 1 : 0};
        }
        const uint32_t row_first = me / row * row;
        const uint32_t lead = row_first > first_core ? row_first : first_core;
        if (me != lead) {
            return {lead, 0};
        }
        const uint32_t row_end = row_first + row < end ? row_first + row : end;
        const uint32_t rows = me == first_core ? (end - 1) / row - first_core / row : 0;
        return {first_core, row_end - lead - 1 + rows};
    }

    // The same for the command's whole group.
    inline Report report_to(const km_command_t& command, uint32_t me, uint32_t row) {
        return report_in(first(command), count(command), me, row);
    }

    // Copies a command word by word (from a ring slot or into the job copy).
    template <typename Source, typename Destination>
    inline void copy_command(const Source* source, Destination* destination) {
        const volatile uint32_t*
            source_words = reinterpret_cast<const volatile uint32_t*>(source);
        volatile uint32_t* destination_words = (
            reinterpret_cast<volatile uint32_t*>(destination)
        );
        for (uint32_t word = 0; word < kCommandWords; word++) {
            destination_words[word] = source_words[word];
        }
    }

    // What one pass over the ring found.
    struct Pass {
        int32_t pick;  // slot of the command to run (smallest sequence), -1: none
        uint32_t pick_sequence;  // its sequence number
        bool partial;            // a newer command was seen that has not fully landed
    };

    // The reader's own landed commands not yet taken, listed by sequence (newer()).
    struct Waiting {
        uint32_t seen[KM_RING_DEPTH_MAX];  // slot's sequence: consumed, or listed
        uint8_t order[KM_RING_DEPTH_MAX];  // listed slots from `head`, smallest first
        uint32_t head;
        uint32_t count;
    };

    static_assert((KM_RING_SLOTS & (KM_RING_SLOTS - 1)) == 0, "a power of two");
    static_assert(
        KM_RING_DEPTH_MAX >= 1 && KM_RING_DEPTH_MAX <= KM_RING_SLOTS &&
            (KM_RING_DEPTH_MAX & (KM_RING_DEPTH_MAX - 1)) == 0,
        "KM_RING_DEPTH_MAX: a power of two, 1 to KM_RING_SLOTS"
    );

    // Lists own waiting `slot` holding `sequence`, after every older one.
    inline void waiting_add(Waiting& waiting, uint32_t slot, uint32_t sequence) {
        const uint32_t mask = KM_RING_DEPTH_MAX - 1;
        uint32_t at = waiting.count++;
        for (; at > 0; at--) {
            const uint32_t before = waiting.order[(waiting.head + at - 1) & mask];
            if (!newer(waiting.seen[before], sequence)) {
                break;
            }
            waiting.order[(waiting.head + at) & mask] = static_cast<uint8_t>(before);
        }
        waiting.order[(waiting.head + at) & mask] = static_cast<uint8_t>(slot);
        waiting.seen[slot] = sequence;
    }

    // Takes `slot` off the list (none if not listed); seen[slot] goes back to `last`.
    inline void waiting_drop(Waiting& waiting, uint32_t slot, uint32_t last) {
        const uint32_t mask = KM_RING_DEPTH_MAX - 1;
        bool found = false;
        for (uint32_t at = 0; at < waiting.count; at++) {
            const uint32_t here = (waiting.head + at) & mask;
            found = found || waiting.order[here] == slot;
            if (found && at + 1 < waiting.count) {
                waiting.order[here] = waiting.order[(here + 1) & mask];
            }
        }
        waiting.count -= found ? 1 : 0;
        waiting.seen[slot] = last;
    }

    // One pass over slots [0, bound): newer commands not for `me` (or `link`) consumed,
    // own landed ones (an EXIT too) listed; the list's first (smallest) is picked.
    template <typename Word>
    inline Pass scan(
        const volatile km_command_t* ring,
        Word* last,
        Waiting& waiting,
        uint32_t bound,
        uint32_t me,
        uint32_t link = 0
    ) {
        Pass found = {-1, 0, false};
        for (uint32_t slot_index = 0; slot_index < bound; slot_index++) {
            const volatile km_command_t& line = ring[slot_index];
            const uint32_t sequence = line.sequence;
            if (sequence == waiting.seen[slot_index]) {  // not newer(): it may be old
                continue;
            }
            // Looked at afresh: a listed command there is gone (its slot was given up
            // and used again); the deciding words in place, word 0 last again.
            if (waiting.seen[slot_index] != last[slot_index]) {
                waiting_drop(waiting, slot_index, last[slot_index]);
            }
            km_command_t head;
            head.land1 = line.land1;
            head.land2 = line.land2;
            head.land3 = line.land3;
            head.hdr = line.hdr;
            head.group = line.group;
            head.sequence = line.sequence;
            if (head.sequence != sequence || !KM_LANDED(&head)) {
                found.partial = true;
                continue;
            }
            const uint32_t name = KM_GROUP_IS_LINK(first(head)) ? link : me;
            if (handler(head) != KM_HANDLER_EXIT && !in_group(head, name)) {
                last[slot_index] = sequence;
                waiting.seen[slot_index] = sequence;
                continue;
            }
            waiting_add(waiting, slot_index, sequence);
        }
        if (waiting.count != 0) {
            const uint32_t slot = waiting.order[waiting.head];
            found.pick = static_cast<int32_t>(slot);
            found.pick_sequence = waiting.seen[slot];
        }
        return found;
    }

    // The number of the command after `sequence`: 0 is never one.
    inline uint32_t sequence_after(uint32_t sequence) {
        return sequence + 1 == 0 ? 1 : sequence + 1;
    }

    // Of the one `back` (1 on) before it.
    inline uint32_t sequence_before(uint32_t sequence, uint32_t back) {
        const uint32_t before = sequence - back;
        return before == 0 || before > sequence ? before - 1 : before;
    }

    // In an ordered run: of the next command in the same slot.
    inline uint32_t sequence_in_slot(uint32_t sequence, uint32_t depth) {
        return sequence + depth == 0 ? depth : sequence + depth;
    }

    // An ordered run (load(ordered=True)): command n lies in slot n % depth, so a core
    // looks for its next one in one place. `next`: moved past commands not for `me`.
    inline Pass look(
        const volatile km_command_t* ring,
        uint32_t& next,
        uint32_t depth,
        uint32_t me,
        uint32_t link = 0
    ) {
        for (uint32_t passed = 0; passed < depth; passed++) {
            const uint32_t slot_index = next % depth;
            const volatile km_command_t& line = ring[slot_index];
            if (line.sequence != next) {
                return {-1, 0, false};
            }
            km_command_t head;
            head.land1 = line.land1;
            head.land2 = line.land2;
            head.land3 = line.land3;
            head.hdr = line.hdr;
            head.group = line.group;
            head.sequence = next;
            if (!KM_LANDED(&head)) {
                return {-1, 0, true};
            }
            const uint32_t name = KM_GROUP_IS_LINK(first(head)) ? link : me;
            if (handler(head) == KM_HANDLER_EXIT || in_group(head, name)) {
                return {static_cast<int32_t>(slot_index), next, false};
            }
            next = sequence_after(next);
        }
        return {-1, 0, false};
    }

    // The same with nothing remembered: every newer slot is looked at afresh.
    template <typename Word>
    inline Pass scan(
        const volatile km_command_t* ring,
        Word* last,
        uint32_t depth,
        uint32_t me,
        uint32_t link = 0
    ) {
        Waiting none = {};
        for (uint32_t slot_index = 0; slot_index < KM_RING_DEPTH_MAX; slot_index++) {
            none.seen[slot_index] = last[slot_index];
        }
        return scan(ring, last, none, depth, me, link);
    }

}  // namespace km
