// A kernel's read and write of a tensor's pages wherever they live: this island's
// locally, others by a line into the link service's queue. Takes a km::Tensor.
#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "../core/km_bits.hpp"
#include "km_extent.hpp"
#include "../links/km_pages.hpp"
#include "km_placement.hpp"
#include "../movement/km_port.hpp"
#include "km_transfer.hpp"

namespace km {

    constexpr uint32_t kAskNoAnswer = 0xFFFFFFFFu;  // the atomic's answer not yet in

    // The link service's queue on link core 0: reserve count, counts taken (one a page
    // CPU), lines; the asking CPU's own line and answer words (KM_OWN_*); a put or not.
    struct AskQueue {
        uint32_t tail;
        uint32_t taken;
        uint32_t lines;
        uint32_t own;
        uint32_t returned;
        uint32_t read;
        bool cursors;
    };

    // The queue for the reader's gets, and for CPU `role`'s puts: one queue, one line
    // format (functions, not objects: an overlay keeps no copy of the runtime's data)
    constexpr AskQueue ask_gets() {
        return {
            KM_PUT_TAIL,
            KM_PUT_TAKEN,
            KM_PUT_LINES,
            KM_OWN_LINE,
            KM_OWN_RETURNED,
            KM_OWN_READ,
            false
        };
    }

    constexpr AskQueue ask_puts(uint32_t role) {
        const uint32_t own = role == kRoleWriter ? KM_OWN_CPU_BYTES : 0;
        return {
            KM_PUT_TAIL,
            KM_PUT_TAKEN,
            KM_PUT_LINES,
            own + KM_OWN_LINE,
            own + KM_OWN_RETURNED,
            own + KM_OWN_READ,
            true
        };
    }

    // The get queue of CPU `role`: the writer's own block after the reader's.
    constexpr AskQueue ask_gets(uint32_t role) {
        if (role != kRoleWriter) {
            return ask_gets();
        }
        constexpr uint32_t own = KM_OWN_CPU_BYTES;
        return {
            KM_PUT_TAIL,
            KM_PUT_TAKEN,
            KM_PUT_LINES,
            own + KM_OWN_LINE,
            own + KM_OWN_RETURNED,
            own + KM_OWN_READ,
            false
        };
    }

    // A tensor as the page calls take it: its accessor's compile arguments from `Base`
    // on (the host's tensor_args()) and its reference word (`tensor.address`).
    template <uint32_t Base>
    struct Tensor {
        static constexpr auto kArgs = TensorAccessorArgs<Base>();
        using Accessor = decltype(TensorAccessor(kArgs, 0u));
        // One island (no table) or no far paths (KM_ISLAND_NEAR, here_address): every
        // page here, the word its bank address (the host refuses a tensor not whole).
#if defined(KM_TENSOR_TABLE) && !defined(KM_ISLAND_NEAR)
        static constexpr bool kLocal = false;
#else
        static constexpr bool kLocal = true;
#endif

        Accessor accessor;
        uint32_t word;

#if defined(KM_ISLAND_NEAR)
        explicit Tensor(uint32_t word) : Tensor(here_address(word), 0u) {
        }

        // At bank address `here` (the second word unused: here_address's form).
        Tensor(uint32_t here, uint32_t) :
            accessor(TensorAccessor(kArgs, here)), word(here) {
        }
#else
        explicit Tensor(uint32_t word) :
            accessor(TensorAccessor(kArgs, word)), word(word) {
        }
#endif

        static constexpr uint32_t next_compile_time_args_offset() {
            return kArgs.next_compile_time_args_offset();
        }

        uint32_t page_bytes() const {
            return accessor.get_aligned_page_size();
        }
    };

    // Whether `T` is a Tensor (the page calls' tensor) or a plain accessor; the
    // accessor of either.
    template <typename T>
    constexpr bool kIsTensor = false;
    template <uint32_t Base>
    constexpr bool kIsTensor<Tensor<Base>> = true;

    // Whether some page of `T` may be another island's: a Tensor not known local.
    template <typename T>
    constexpr bool kMayCross = false;
    template <uint32_t Base>
    constexpr bool kMayCross<Tensor<Base>> = !Tensor<Base>::kLocal;

    template <typename T>
    inline const auto& accessor_of(const T& tensor) {
        if constexpr (kIsTensor<T>) {
            return tensor.accessor;
        } else {
            return tensor;
        }
    }

    // The port a core's page calls count at: its reader's or its writer's, past the
    // ports a kernel names, so no reduce, arrive or emit counts there too.
    template <typename Kernel>
    inline uint32_t pages_port(const Kernel& core) {
        return KM_PORT_PAGES + (core.role() == kRoleWriter ? 1 : 0);
    }

    // km::put_pages' port: in the CPU's own words (KM_OWN_PUTS), apart from its page
    // port, so a read's wait never passes on a put's confirmation.
    constexpr uint32_t kPortPuts = 0x8000u;

    template <typename Kernel>
    inline uint32_t put_port(const Kernel&) {
        return kPortPuts;
    }

    // Port `port`'s words: a slot of the control block, or the CPU's put port.
    template <typename Kernel>
    inline volatile tt_l1_ptr uint32_t* port_at(const Kernel& core, uint32_t port) {
#if defined(KM_PAGE_LINKS)
        if (port == kPortPuts) {
            const uint32_t mine = islands_at(core.args().control).own_words();
            return (
                l1(
                    mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0) + KM_OWN_PUTS
                )
            );
        }
#endif
        return port_words(core, port);
    }

    // Whether `port` is a port a page call may count at (a slot, or the put port).
    inline bool port_known(uint32_t port) {
#if defined(KM_PAGE_LINKS)
        return port < KM_PORT_SLOTS || port == kPortPuts;
#else
        return port < KM_PORT_SLOTS;
#endif
    }

#if KM_GUARD && defined(KM_PAGE_LINKS)
    // A give-up that took line `number` of the link core toward island `holder` and
    // never wrote it: its queue waits for that line; named in the CPU's lost words.
    template <typename Kernel>
    inline void ask_abandoned(
        const Kernel& core, uint32_t sequence, uint32_t holder, uint32_t number
    ) {
        const uint32_t cpu = core.role() == kRoleWriter ? 1u : 0u;
        volatile tt_l1_ptr uint32_t* live = core.control(KM_CONTROL_LIVE);
        live[kLvLost + cpu] = sequence;
        live[kLvLostAt + cpu] = number;
        live[kLvLostPages] = (
            (live[kLvLostPages] & ~(0xFFFFu << 16 * cpu)) |
            (1u << 15 | (holder & 0xFFu) << 7) << 16 * cpu
        );
    }
#endif

    // One line into `queue`: pages first .. first + pages - 1 at `address` of `holder`,
    // into L1 `at` (or `dram`), at `port`, `keeper`, `form` (a batch). False: gave up.
    template <typename Kernel>
    inline bool ask_line_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const AskQueue& queue,
        uint32_t holder,
        uint32_t address,
        uint32_t bytes,
        uint32_t first,
        uint32_t pages,
        uint32_t at,
        uint32_t port,
        uint32_t dram = 0,
        uint32_t dram_first = 0,
        PutRun* run = nullptr,
        uint32_t keeper = 0,
        uint32_t form = 0
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t area = view.link_area();
        const uint32_t mine = view.own_words();
        const uint32_t named = slot | holder << 8;
        const uint32_t word = core.role() == kRoleWriter ? kStWriter : kStReader;
#if defined(KM_ISLAND_NEAR)
        core.gave_up(word, kGaveRefused, kWhereNear, named, sequence);
        return false;  // built without the far paths: no line leaves the island
#endif
#if KM_GUARD && defined(KM_PAGE_LINKS)
        uint32_t held = 0;  // 1 + the line number taken while its line is unwritten
#endif
        const auto give_up = [&](uint32_t code) {
#if KM_GUARD && defined(KM_PAGE_LINKS)
            if (held != 0) {
                ask_abandoned(core, sequence, holder, held - 1);
            }
#endif
            core.gave_up(word, code, kWhereAsk, named, sequence);
            return false;
        };
        const uint32_t hops = view.hops(holder);
#if defined(KM_LINK_NO_FAR_DRAM)
        if (queue.cursors || dram != 0) {  // its pages would cross into a far DRAM
            core.gave_up(word, kGaveRefused, kWhereFarDram, named, sequence);
            return false;
        }
#endif
#if defined(KM_FAR_PUTS)
        const bool far = queue.cursors && hops > 1 && run == nullptr;  // pages_put_far
#else
        const bool far = false;
#endif
        if (
            area == 0 || mine == 0 || hops == 0 ||
            (queue.cursors && hops != 1 && !far) || !port_known(port) || bytes == 0 ||
            bytes % 16 != 0 || bytes > view.packet() || at % 16 != 0
        ) {
            // another island (a put: a link apart, not forwarded), whole packets
#if KM_GUARD && defined(KM_PAGE_LINKS)
            return give_up(kGaveRefused);  // nothing held yet: this command alone
#else
            return give_up(kGaveBadItem);
#endif
        }
        // the link core toward the holder: the table's next link after the ranks
        const uint32_t link = view.base() + view.ranks() + view.link(holder);
        const uint32_t limit = core.args().wait_limit;
        // a put: this CPU's own line on the parity after its last, once the far island
        // confirmed the line last sent on it (its block of the core's own words)
        const uint32_t block = (
            mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0)
        );
        volatile tt_l1_ptr uint32_t* own = l1(block);
        uint32_t owner = 0, parity = 0;
        if (queue.cursors) {
            const uint32_t index = core.args().me - view.base();
            if (index >= KM_CORES_MAX) {
                return give_up(kGaveBadItem);
            }
            invalidate_l1_cache();
            parity = own[KM_OWN_PUT_SENT / 4] & 1u;
            owner = (index * 2 + (core.role() == kRoleWriter ? 1 : 0)) * 2 + parity;
            const uint32_t code = core.poll_at(
                kWhereAskConfirm,
                [&] {
                    invalidate_l1_cache();
                    return (
                        own[KM_OWN_PUT_NUMBER / 4 + parity] ==
                        KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4 + parity])
                    );
                },
                limit
            );
            if (code != kGaveNone) {
                return give_up(code);
            }
        }
        volatile tt_l1_ptr uint32_t* returned = l1(mine + queue.returned);
        returned[0] = kAskNoAnswer;
        // the queue's counts taken read while the number comes (counts only grow: an
        // earlier copy errs toward waiting), so both round trips overlap
        const uint32_t build = block + KM_OWN_BUILD;
        noc_async_read(
            core.core_noc(link, area + KM_PUT_TAKEN), build, KM_PUT_RING_READ
        );
        invalidate_l1_cache();  // a fence: the store lands before the answer can
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index,
            write_at_cmd_buf,
            core.core_noc(link, area + queue.tail),
            NOC_UNICAST_WRITE_VC,
            1,
            31,
            false,
            false,
            mine + queue.returned
        );
        atomic_return_reset(noc_index, write_at_cmd_buf);
        uint32_t code = core.poll_at(
            kWhereAskNumber,
            [&] {
                invalidate_l1_cache();
                return (
                    ncrisc_noc_nonposted_atomics_flushed(noc_index) &&
                    returned[0] != kAskNoAnswer
                );
            },
            limit
        );
        if (code != kGaveNone) {
            return give_up(code);
        }
        const uint32_t number = returned[0];
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = number + 1;
#endif
        // its place in the queue free: every page CPU took line KM_QUEUE_LINES before
#if defined(KM_OVERLAY_PART)  // a part's .bss: off the mover's small stack
        static PutRings rings;
#else
        PutRings rings;
#endif
        put_rings_clear(rings);
        code = put_rings_read(core, link, area, build, rings, number, true);
        if (code != kGaveNone) {
            return give_up(code);
        }
        const bool ring = queue.cursors && dram == 0 && rings.slots != 0 && hops == 1;
        const uint32_t to_line = (
            rings.queue + KM_QUEUE_PUTS + number % KM_QUEUE_LINES * 64
        );
        if (run != nullptr && !ring) {
            return give_up(kGaveBadItem);  // a run's bytes follow only into rings
        }
        // the line, its check folded as it is written (every word set: no memset)
        uint32_t made[16];
        made[KM_ASK_NUMBER] = 0;
        made[KM_ASK_END] = 0;
        made[KM_ASK_KEEPER] = 0;
        made[KM_ASK_TENSOR] = address;
        made[KM_ASK_PAGE] = bytes;
        made[KM_ASK_FIRST] = first;
        made[KM_ASK_PAGES] = pages;
        made[KM_ASK_CORE] = core.control(KM_CONTROL_CORES)[core.args().me];
        made[KM_ASK_TO] = at;
#if defined(KM_PAGE_LINKS)
        made[KM_ASK_COUNT] = (
            reinterpret_cast<uint32_t>(&port_at(core, port)[KM_PORT_COUNT])
        );
#else
        made[KM_ASK_COUNT] = (
            core.args().control + KM_CONTROL_PORT + port * KM_PORT_STRIDE +
            KM_PORT_COUNT * 4
        );
#endif
        made[KM_ASK_HOLDER] = holder;
        made[KM_ASK_FROM] = view.here();
        made[KM_ASK_DRAM] = dram;
        made[KM_ASK_DRAM_FIRST] = dram_first;
        made[KM_ASK_RING] = (
            (queue.cursors ? KM_ASK_OP_WRITE : KM_ASK_OP_READ) << KM_ASK_OP_SHIFT |
            (ring ? 1 : form)
        );
        made[KM_ASK_OWNER] = owner;
        if (queue.cursors && dram != 0) {
            made[KM_ASK_KEEPER] = keeper;
        }
        // the line's L1 free: a get's line before left without a wait (below)
        code = core.poll_at(
            kWhereAskSent,
            [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            },
            limit
        );
        if (code != kGaveNone) {
            return give_up(code);
        }
        line_copy(l1(mine + queue.own), made, number + 1);
        noc_async_write(mine + queue.own, core.core_noc(link, to_line), 64);
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = 0;
        if (
            dram == 0 && form == 0 && (port == pages_port(core) || port == kPortPuts)
        ) {  // settled after a give-up
            port_at(core, port)[KM_PORT_FLIGHT] += pages;
        }
#endif
        // a get's answer comes only after its line landed: no wait for it here
        code = !queue.cursors
            ? kGaveNone
            : core.poll_at(
                kWhereAskSent,
                [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                },
                limit
            );
        if (queue.cursors) {  // its line on this parity, until the far island's word
            own[KM_OWN_PUT_SENT / 4] = own[KM_OWN_PUT_SENT / 4] + 1;
            own[KM_OWN_PUT_NUMBER / 4 + parity] = KM_OWN_CONFIRM(number, holder);
        }
        if (code == kGaveNone && ring) {
#if defined(KM_OVERLAY_PART)  // a part's .bss: off the mover's small stack
            static PutRun local;
#else
            PutRun local;
#endif
            PutRun& one = run != nullptr ? *run : local;  // run: put_piece sends
            put_run_clear(one);  // not an aggregate: its block clear calls memset
            one.rings = rings;
            one.holder = holder;
            one.area = area;
            one.build = build;
            one.answer = mine + queue.returned;
            one.number = number;
            one.hops = view.hops(holder);
            one.address = address;
            one.bytes = bytes;
            one.first = first;
            one.pages = pages;
            one.owner = owner;
            if (run == nullptr) {
                code = put_ring_pieces(core, one, at, pages);
            }
        }
        return code == kGaveNone || give_up(code);
    }

    // ask_line_at for `command`.
    template <typename Kernel>
    inline bool ask_line(
        const Kernel& core,
        const km_command_t& command,
        const AskQueue& queue,
        uint32_t holder,
        uint32_t address,
        uint32_t bytes,
        uint32_t first,
        uint32_t pages,
        uint32_t at,
        uint32_t port
    ) {
        return (
            ask_line_at(
                core,
                slot(command),
                command.sequence,
                queue,
                holder,
                address,
                bytes,
                first,
                pages,
                at,
                port
            )
        );
    }

    // Waits until port `port` has counted `wanted` pages asked for or put, then clears
    // it, for command (`slot`, `sequence`); a give-up names the island. False: gave up.
    template <typename Kernel>
    inline bool ask_wait(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        uint32_t port,
        uint32_t wanted,
        uint32_t holder
    ) {
        const uint32_t word = core.role() == kRoleWriter ? kStWriter : kStReader;
#if defined(KM_ISLAND_NEAR)
        core.gave_up(word, kGaveRefused, kWhereNear, slot | holder << 8, sequence);
        return false;  // built without the far paths: nothing was asked or put
#endif
        if (!port_known(port)) {
            core.gave_up(word, kGaveBadItem, kWhereAsk, slot | holder << 8, sequence);
            return false;
        }
        volatile tt_l1_ptr uint32_t* words = port_at(core, port);
        words[KM_PORT_WANT] = wanted;
        const uint32_t code = core.poll_at(
            kWhereAskCount,
            [&] {
                return static_cast<int32_t>(words[KM_PORT_COUNT] - wanted) >= 0;
            },
            core.args().wait_limit
        );
        if (code != kGaveNone) {
            core.gave_up(word, code, kWhereAsk, slot | holder << 8, sequence);
            return false;
        }
        const bool refused = (words[KM_PORT_COUNT] & KM_PORT_REFUSED) != 0;
        words[KM_PORT_COUNT] = 0;
        words[KM_PORT_WANT] = 0;
        if (refused) {  // a holder refused a line (its checks): named, not waited out
            core.gave_up(
                word, kGaveBadItem, kWhereAskRefused, slot | holder << 8, sequence
            );
            return false;
        }
#if KM_GUARD && defined(KM_PAGE_LINKS)
        if (port == pages_port(core) || port == kPortPuts) {
            const uint32_t flight = words[KM_PORT_FLIGHT];
            words[KM_PORT_FLIGHT] = flight > wanted ? flight - wanted : 0;
        }
#endif
        return true;
    }

    // Reader: one get line (the far island pushes the pages into L1 `to`).
    inline bool ask_pages(
        const Reader& reader,
        const km_command_t& command,
        uint32_t holder,
        uint32_t address,
        uint32_t bytes,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        return (
            ask_line(
                reader,
                command,
                ask_gets(),
                holder,
                address,
                bytes,
                first,
                pages,
                to,
                pages_port(reader)
            )
        );
    }

    // Reader or writer: one put line, returned once sent (island `holder` writes pages
    // first .. at bank address `address`); L1 `from` kept until put_wait has counted.
    template <typename Kernel>
    inline bool put_pages(
        const Kernel& core,
        const km_command_t& command,
        uint32_t holder,
        uint32_t address,
        uint32_t bytes,
        uint32_t first,
        uint32_t pages,
        uint32_t from
    ) {
        return (
            ask_line(
                core,
                command,
                ask_puts(core.role()),
                holder,
                address,
                bytes,
                first,
                pages,
                from,
                put_port(core)
            )
        );
    }

    // Names a run of puts (`pages` from `first`, bank `address` of `holder`) in one
    // line; put_piece sends the bytes, put_wait(run) counts. False: gave up.
    template <typename Kernel>
    inline bool put_pages(
        const Kernel& core,
        const km_command_t& command,
        uint32_t holder,
        uint32_t address,
        uint32_t bytes,
        uint32_t first,
        uint32_t pages,
        PutRun& run
    ) {
#if defined(KM_ISLAND_NEAR)
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | holder << 8,
            command.sequence
        );
        return false;  // built without the far paths: no put leaves the island
#endif
        const Islands view = islands_at(core.args().control);
        const uint32_t area = view.link_area();
        put_run_clear(run);
        run.holder = holder;
        run.address = address;
        run.bytes = bytes;
        run.first = first;
        run.pages = pages;
        const uint32_t mine = view.own_words();
        const uint32_t hops = view.hops(holder);
#if defined(KM_FAR_PUTS)
        const bool far = hops > 1;  // a line a piece (put_piece), sent on by the lead
#else
        const bool far = false;
#endif
        if (area == 0 || mine == 0 || hops == 0 || (hops != 1 && !far)) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                kGaveBadItem,
                kWhereAsk,
                slot(command) | holder << 8,
                command.sequence
            );
            return false;
        }
        if (far) {
            return true;  // no rings: put_piece sends and waits for a line a piece
        }
        const AskQueue& queue = ask_puts(core.role());
        const uint32_t build =
            (  // its CPU's block of the own words
                mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0) +
                KM_OWN_BUILD
            );
        const uint32_t link = view.base() + view.ranks() + view.link(holder);
        const uint32_t code = put_rings_read(core, link, area, build, run.rings);
        if (code != kGaveNone) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                code,
                kWhereAsk,
                slot(command) | holder << 8,
                command.sequence
            );
            return false;
        }
        if (run.rings.slots == 0) {
            return true;  // a line a piece
        }
        PutRun* named = &run;
        return (
            ask_line_at(
                core,
                slot(command),
                command.sequence,
                queue,
                holder,
                address,
                bytes,
                first,
                pages,
                0,
                put_port(core),
                0,
                0,
                named
            )
        );
    }

    // Reader or writer: the next `count` pages of `run` (put_pages) from L1 `from`,
    // one after another; `from` free on return. False: gave up (recorded).
    template <typename Kernel>
    inline bool put_piece(
        const Kernel& core,
        const km_command_t& command,
        PutRun& run,
        uint32_t from,
        uint32_t count
    ) {
#if defined(KM_ISLAND_NEAR)
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | run.holder << 8,
            command.sequence
        );
        return false;  // built without the far paths: no put leaves the island
#endif
        if (run.rings.slots == 0) {  // no rings: its own line, waited for
            const uint32_t first = run.first + run.done;
            if (!ask_line(
                core,
                command,
                ask_puts(core.role()),
                run.holder,
                run.address,
                run.bytes,
                first,
                count,
                from,
                put_port(core)
            ) ||
                !ask_wait(
                    core,
                    slot(command),
                    command.sequence,
                    put_port(core),
                    count,
                    run.holder
                )) {
                return false;
            }
            run.done += count;
            run.waited += count;
            return true;
        }
        const uint32_t code = put_ring_pieces(core, run, from, count);
        if (code != kGaveNone) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                code,
                kWhereAsk,
                slot(command) | run.holder << 8,
                command.sequence
            );
            return false;
        }
        return true;
    }

    // Reader or writer: waits until its put port has counted the pages of `run` not
    // yet waited for (put_piece), clears it.
    template <typename Kernel>
    inline bool put_wait(const Kernel& core, const km_command_t& command, PutRun& run) {
        return (
            ask_wait(
                core,
                slot(command),
                command.sequence,
                put_port(core),
                run.pages - run.waited,
                run.holder
            )
        );
    }

    // Reader or writer: waits until its put port has counted all `pages` of this
    // CPU's puts sent since the last wait (the last to island `holder`), clears it.
    template <typename Kernel>
    inline bool put_wait(
        const Kernel& core, const km_command_t& command, uint32_t pages, uint32_t holder
    ) {
        return (
            ask_wait(
                core, slot(command), command.sequence, put_port(core), pages, holder
            )
        );
    }

    // Reader or writer: pages first .. of tensor `tensor` (its word; `args`: its
    // accessor's) into L1 `to`; another island's runs asked for. One card: a read.
    template <typename Kernel, typename Args>
    inline bool read_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Args& args,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        if (!pages_inside(core, slot, sequence, tensor, first, pages, args)) {
            return false;  // KM_GUARD
        }
        const uint32_t here = island();
        const uint32_t bytes = TensorAccessor(args, 0).get_aligned_page_size();
        const uint32_t port = pages_port(core);
        invalidate_l1_cache();  // the table may have grown since the last read
        uint32_t asked = 0, holder = here;
        for (uint32_t k = 0; k < pages;) {
#if defined(KM_TENSOR_TABLE)
            // one lookup a run: the pages its holder keeps at consecutive indices
            const PageAt at = page_at(tensor, first + k);
            const uint32_t run = page_run(tensor, first + k, pages - k, at);
            if (at.island == here) {
                const auto here_pages = TensorAccessor(args, at.address);
                for (uint32_t m = 0; m < run; m++) {
                    noc_async_read_page(at.index + m, here_pages, to + (k + m) * bytes);
                }
                k += run;
                continue;
            }
#else  // one island: the build without a table keeps its code as it was
            const PageAt at = page_at(tensor, first + k);
            if (at.island == here) {
                noc_async_read_page(
                    at.index, TensorAccessor(args, at.address), to + k * bytes
                );
                k++;
                continue;
            }
            const uint32_t run = page_run(tensor, first + k, pages - k, at);
#endif
#if !defined(KM_ASKS_BY_HOST)
            if (!ask_line_at(
                core,
                slot,
                sequence,
                ask_gets(core.role()),
                at.island,
                at.address,
                bytes,
                at.index,
                run,
                to + k * bytes,
                port
            )) {
                return false;
            }
#endif
            asked += run;
            holder = at.island;
            k += run;
        }
        // asks by the host: the host's send brings them to `to` and counts them here
        return asked == 0 || ask_wait(core, slot, sequence, port, asked, holder);
    }

    // read_pages_at for `command`.
    template <typename Kernel, typename Args>
    inline bool read_pages(
        const Kernel& core,
        const km_command_t& command,
        const Args& args,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        return (
            read_pages_at(
                core, slot(command), command.sequence, args, tensor, first, pages, to
            )
        );
    }

    // Reader or writer: pages first .. of tensor `tensor` (its word) from L1 `from`;
    // each other island's run one put line. `from` free after the caller's barrier.
    template <typename Kernel, typename Args>
    inline bool write_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Args& args,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        if (!pages_inside(core, slot, sequence, tensor, first, pages, args)) {
            return false;  // KM_GUARD
        }
        const uint32_t here = island();
        const uint32_t bytes = TensorAccessor(args, 0).get_aligned_page_size();
        if (!page_source_ok(core, from, bytes KM_LINE)) {
            return false;  // KM_GUARD
        }
        const uint32_t port = pages_port(core);
        invalidate_l1_cache();  // the table may have grown since the last read
        uint32_t put = 0, holder = here;
        for (uint32_t k = 0; k < pages;) {
#if defined(KM_TENSOR_TABLE)
            // one lookup a run: the pages its holder keeps at consecutive indices
            const PageAt at = page_at(tensor, first + k);
            const uint32_t run = page_run(tensor, first + k, pages - k, at);
            if (at.island == here) {
                const auto here_pages = TensorAccessor(args, at.address);
                for (uint32_t m = 0; m < run; m++) {
                    noc_async_write_page(
                        at.index + m, here_pages, from + (k + m) * bytes
                    );
                }
                k += run;
                continue;
            }
#else  // one island: the build without a table keeps its code as it was
            const PageAt at = page_at(tensor, first + k);
            if (at.island == here) {
                noc_async_write_page(
                    at.index, TensorAccessor(args, at.address), from + k * bytes
                );
                k++;
                continue;
            }
            const uint32_t run = page_run(tensor, first + k, pages - k, at);
#endif
            if (!ask_line_at(
                core,
                slot,
                sequence,
                ask_puts(core.role()),
                at.island,
                at.address,
                bytes,
                at.index,
                run,
                from + k * bytes,
                port
            )) {
                return false;
            }
            put += run;
            holder = at.island;
            k += run;
        }
        return put == 0 || ask_wait(core, slot, sequence, port, put, holder);
    }

    // write_pages_at for `command`.
    template <typename Kernel, typename Args>
    inline bool write_pages(
        const Kernel& core,
        const km_command_t& command,
        const Args& args,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        return (
            write_pages_at(
                core,
                slot(command),
                command.sequence,
                args,
                tensor,
                first,
                pages,
                from KM_LINE
            )
        );
    }

    // The read of a Tensor's pages: built for one island, the local reads alone;
    // else read_pages_at by its word.
    template <typename Kernel, uint32_t Base>
    inline bool read_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Tensor<Base>& tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        if constexpr (Tensor<Base>::kLocal) {
            if (!pages_inside(core, slot, sequence, tensor, first, pages)) {
                return false;  // KM_GUARD
            }
            const uint32_t bytes = tensor.page_bytes();
            for (uint32_t k = 0; k < pages; k++) {
                noc_async_read_page(first + k, tensor.accessor, to + k * bytes);
            }
            return true;
        } else {
            return (
                read_pages_at(
                    core, slot, sequence, Tensor<Base>::kArgs, tensor.word, first, pages, to
                )
            );
        }
    }

    // read_pages_at of a Tensor for `command`.
    template <typename Kernel, uint32_t Base>
    inline bool read_pages(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        return (
            read_pages_at(
                core, slot(command), command.sequence, tensor, first, pages, to
            )
        );
    }

    // A get line: `bytes` (a packet at most) at `offset` of page `index` (bank address
    // `address`, `page` bytes) of island `holder` into L1 `into`. False: gave up.
    template <typename Kernel>
    inline bool ask_bytes_line(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        uint32_t holder,
        uint32_t address,
        uint32_t page,
        uint32_t index,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t area = view.link_area();
        const uint32_t mine = view.own_words();
        const AskQueue queue = ask_gets(core.role());
        const uint32_t word = core.role() == kRoleWriter ? kStWriter : kStReader;
#if defined(KM_ISLAND_NEAR)
        core.gave_up(word, kGaveRefused, kWhereNear, slot | holder << 8, sequence);
        return false;  // built without the far paths: no line leaves the island
#endif
#if KM_GUARD && defined(KM_PAGE_LINKS)
        uint32_t held = 0;  // 1 + the line number taken while its line is unwritten
#endif
        const auto give_up = [&](uint32_t code) {
#if KM_GUARD && defined(KM_PAGE_LINKS)
            if (held != 0) {
                ask_abandoned(core, sequence, holder, held - 1);
            }
#endif
            core.gave_up(word, code, kWhereAsk, slot | holder << 8, sequence);
            return false;
        };
        if (
            area == 0 || mine == 0 || view.hops(holder) == 0 || page == 0 ||
            page % 16 != 0 || bytes > view.packet() || into % 4 != 0
        ) {
            return give_up(kGaveBadItem);  // another island's, bytes a packet holds
        }
        const uint32_t link = view.base() + view.ranks() + view.link(holder);
        const uint32_t limit = core.args().wait_limit;
        volatile tt_l1_ptr uint32_t* returned = l1(mine + queue.returned);
        returned[0] = kAskNoAnswer;
        invalidate_l1_cache();  // a fence: the store lands before the answer can
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index,
            write_at_cmd_buf,
            core.core_noc(link, area + queue.tail),
            NOC_UNICAST_WRITE_VC,
            1,
            31,
            false,
            false,
            mine + queue.returned
        );
        atomic_return_reset(noc_index, write_at_cmd_buf);
        uint32_t code = core.poll_at(
            kWhereAskNumber,
            [&] {
                invalidate_l1_cache();
                return (
                    ncrisc_noc_nonposted_atomics_flushed(noc_index) &&
                    returned[0] != kAskNoAnswer
                );
            },
            limit
        );
        if (code != kGaveNone) {
            return give_up(code);
        }
        const uint32_t number = returned[0];
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = number + 1;
#endif
        // its place in the queue free: every page CPU took line KM_QUEUE_LINES before
#if defined(KM_OVERLAY_PART)  // a part's .bss: off the mover's small stack
        static PutRings rings;
#else
        PutRings rings;
#endif
        put_rings_clear(rings);
        const uint32_t build = (
            mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0) + KM_OWN_BUILD
        );
        code = put_rings_read(core, link, area, build, rings, number);
        if (code != kGaveNone) {
            return give_up(code);
        }
        // the line, its check folded as it is written (every word set: no memset)
        uint32_t made[16];
        made[KM_ASK_NUMBER] = 0;
        made[KM_ASK_END] = 0;
        made[KM_ASK_DRAM] = 0;
        made[KM_ASK_DRAM_FIRST] = 0;
        made[KM_ASK_OWNER] = 0;
        made[KM_ASK_TENSOR] = address;
        made[KM_ASK_PAGE] = page;
        made[KM_ASK_FIRST] = index;
        made[KM_ASK_PAGES] = 1;
        made[KM_ASK_CORE] = core.control(KM_CONTROL_CORES)[core.args().me];
        made[KM_ASK_TO] = into;
        made[KM_ASK_COUNT] = (
            core.args().control + KM_CONTROL_PORT + pages_port(core) * KM_PORT_STRIDE +
            KM_PORT_COUNT * 4
        );
        made[KM_ASK_HOLDER] = holder;
        made[KM_ASK_FROM] = view.here();
        made[KM_ASK_RING] = KM_ASK_OP_READ << KM_ASK_OP_SHIFT | KM_ASK_GET_BYTES;
        made[KM_ASK_GET_SPAN] = offset | bytes << 16;
        line_copy(l1(mine + queue.own), made, number + 1);
        noc_async_write(
            mine + queue.own,
            core.core_noc(
                link, rings.queue + KM_QUEUE_PUTS + number % KM_QUEUE_LINES * 64
            ),
            64
        );
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = 0;  // written: its queue no longer waits for it
#endif
        code = core.poll_at(
            kWhereAskSent,
            [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            },
            limit
        );
        return code == kGaveNone || give_up(code);
    }

    // Whether `bytes` at `offset` of a page of `page_bytes` may land at L1 `into`: 4s
    // in the page, `into` the offset mod 64 (a DRAM read's rule). Else gives up.
    template <typename Kernel>
    inline bool bytes_fit(
        const Kernel& core,
        const km_command_t& command,
        uint32_t page_bytes,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into
    ) {
        if (
            bytes == 0 || (offset | bytes) % 4 != 0 || offset >= page_bytes ||
            bytes > page_bytes - offset || (into ^ offset) % 64 != 0
        ) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                kGaveBadTransfer,
                kWhereAsk,
                slot(command),
                command.sequence
            );
            return false;
        }
        return true;
    }

    // The bytes of one get line of a byte ask: a packet less a 64-byte line (the far
    // reads from the range's 64-byte phase), in 64s so each piece keeps that phase.
    template <typename Kernel>
    inline uint32_t bytes_piece(const Kernel& core) {
        const uint32_t packet = islands_at(core.args().control).packet();
        return packet > 128 ? (packet - 64) / 64 * 64 : 64;
    }

    // `bytes` at `offset` of page `page` of `tensor` (its word, `args`) into L1 `into`,
    // unwaited: here a NoC read, else get lines of bytes_piece, `asked` + 1 each.
    template <typename Kernel, typename Args>
    inline bool ask_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Args& args,
        uint32_t tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into,
        uint32_t& asked
    ) {
        const uint32_t page_bytes = TensorAccessor(args, 0).get_aligned_page_size();
        if (
            !bytes_fit(core, command, page_bytes, offset, bytes, into) ||
            !page_range_ok(core, tensor, page, 1, page_bytes)  // KM_GUARD
        ) {
            return false;
        }
        invalidate_l1_cache();  // the table may have grown since the last read
        const PageAt at = page_at(tensor, page);
        if (at.island == island()) {
            noc_async_read(
                TensorAccessor(args, at.address).get_noc_addr(at.index, offset),
                into,
                bytes
            );
            return true;
        }
        const uint32_t piece = bytes_piece(core);
        for (uint32_t done = 0; done < bytes; done += piece) {
            if (!ask_bytes_line(
                core,
                slot(command),
                command.sequence,
                at.island,
                at.address,
                page_bytes,
                at.index,
                offset + done,
                bytes - done < piece ? bytes - done : piece,
                into + done
            )) {
                return false;
            }
            asked++;
        }
        return true;
    }

    // ask_bytes of a Tensor: built for one island, the local read alone.
    template <typename Kernel, uint32_t Base>
    inline bool ask_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into,
        uint32_t& asked
    ) {
        if constexpr (Tensor<Base>::kLocal) {
            if (
                !bytes_fit(core, command, tensor.page_bytes(), offset, bytes, into) ||
                !pages_inside(core, slot(command), command.sequence, tensor, page, 1)
            ) {
                return false;  // the page: KM_GUARD
            }
            noc_async_read(tensor.accessor.get_noc_addr(page, offset), into, bytes);
            return true;
        } else {
            return (
                ask_bytes(
                    core,
                    command,
                    Tensor<Base>::kArgs,
                    tensor.word,
                    page,
                    offset,
                    bytes,
                    into,
                    asked
                )
            );
        }
    }

    // Waits until this CPU's ask_bytes ranges landed: its reads, and `asked` counted
    // at its page port (cleared; `asked` 0 again). False: gave up (recorded).
    template <typename Kernel>
    inline bool bytes_wait(
        const Kernel& core, const km_command_t& command, uint32_t& asked
    ) {
        const uint32_t code = core.poll_at(
            kWhereAskCount,
            [] {
                return ncrisc_noc_reads_flushed(noc_index);
            },
            core.args().wait_limit
        );
        if (code != kGaveNone) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                code,
                kWhereAsk,
                slot(command),
                command.sequence
            );
            return false;
        }
        const uint32_t wanted = asked;
        asked = 0;
        return (
            wanted == 0 ||
            ask_wait(
                core,
                slot(command),
                command.sequence,
                pages_port(core),
                wanted,
                KM_PAGES_NO_LINK
            )
        );
    }

    // Reader or writer: the `bytes` bytes at byte `offset` of page `page` of `tensor`
    // in L1 `into` on return (ask_bytes, then bytes_wait). False: gave up.
    template <typename Kernel, uint32_t Base>
    inline bool read_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into
    ) {
        uint32_t asked = 0;
        return (
            ask_bytes(core, command, tensor, page, offset, bytes, into, asked) &&
            bytes_wait(core, command, asked)
        );
    }

    // read_bytes of tensor `tensor` by its word (`args`: its accessor's).
    template <typename Kernel, typename Args>
    inline bool read_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Args& args,
        uint32_t tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into
    ) {
        uint32_t asked = 0;
        return (
            ask_bytes(core, command, args, tensor, page, offset, bytes, into, asked) &&
            bytes_wait(core, command, asked)
        );
    }

    // The write of a Tensor's pages: built for one island, the local writes alone;
    // else write_pages_at by its word.
    template <typename Kernel, uint32_t Base>
    inline bool write_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Tensor<Base>& tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        if constexpr (Tensor<Base>::kLocal) {
            if (!pages_inside(core, slot, sequence, tensor, first, pages)) {
                return false;  // KM_GUARD
            }
            const uint32_t bytes = tensor.page_bytes();
            if (!page_source_ok(core, from, bytes KM_LINE)) {
                return false;  // KM_GUARD
            }
            for (uint32_t k = 0; k < pages; k++) {
                noc_async_write_page(first + k, tensor.accessor, from + k * bytes);
            }
            return true;
        } else {
            return (
                write_pages_at(
                    core,
                    slot,
                    sequence,
                    Tensor<Base>::kArgs,
                    tensor.word,
                    first,
                    pages,
                    from KM_LINE
                )
            );
        }
    }

    // write_pages_at of a Tensor for `command`.
    template <typename Kernel, uint32_t Base>
    inline bool write_pages(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        return (
            write_pages_at(
                core, slot(command), command.sequence, tensor, first, pages, from KM_LINE
            )
        );
    }

    // This CPU's batch at L1 `batch` sent after its last was confirmed: a line and the
    // batch through the rings, or a far line past the next island. False: gave up.
    template <typename Kernel>
    inline bool put_batch_send(
        const Kernel& core, uint32_t slot, uint32_t sequence, uint32_t batch
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t area = view.link_area();
        const uint32_t mine = view.own_words();
        const AskQueue queue = ask_puts(core.role());
        volatile tt_l1_ptr uint32_t* head = l1(batch);
        const uint32_t holder = head[KM_BATCH_HOLDER];
        const uint32_t word = core.role() == kRoleWriter ? kStWriter : kStReader;
#if KM_GUARD && defined(KM_PAGE_LINKS)
        uint32_t held = 0;  // 1 + the line number taken while its line is unwritten
#endif
        const auto give_up = [&](uint32_t code) {
#if KM_GUARD && defined(KM_PAGE_LINKS)
            if (held != 0) {
                ask_abandoned(core, sequence, holder, held - 1);
            }
#endif
            core.gave_up(word, code, kWhereAsk, slot | holder << 8, sequence);
            return false;
        };
        const uint32_t me = core.args().me - view.base();
        const uint32_t hops = view.hops(holder);
#if defined(KM_ISLAND_NEAR)
        core.gave_up(word, kGaveRefused, kWhereNear, slot | holder << 8, sequence);
        return false;  // built without the far paths: no batch leaves the island
#endif
#if defined(KM_LINK_NO_FAR_DRAM)
        core.gave_up(word, kGaveRefused, kWhereFarDram, slot | holder << 8, sequence);
        return false;  // a batch's records are pages of a far tensor (its DRAM)
#endif
#if defined(KM_FAR_PUTS)
        const bool far = hops > 1;  // pages_put_far: onto its page for this island
#else
        const bool far = false;
#endif
        const auto refuse = [&](uint32_t where) {  // its cause by name
            core.gave_up(word, kGaveBadItem, where, slot | holder << 8, sequence);
            return false;
        };
        if (area == 0 || mine == 0 || hops == 0 || (hops != 1 && !far)) {
            return refuse(kWherePutRoute);
        }
        if (me >= KM_CORES_MAX) {
            return refuse(kWherePutCore);
        }
        if (KM_PUT_BATCH_BYTES > view.packet()) {
            return refuse(kWherePutPacket);
        }
        const uint32_t link = view.base() + view.ranks() + view.link(holder);
        const uint32_t limit = core.args().wait_limit;
        const uint32_t block = (
            mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0)
        );
        const uint32_t build = block + KM_OWN_BUILD;
        // the rings and the landing (read with them), before a line is reserved
#if defined(KM_OVERLAY_PART)  // a part's .bss: off the mover's small stack
        static PutRings rings;
#else
        PutRings rings;
#endif
        put_rings_clear(rings);
        uint32_t code = put_rings_read(core, link, area, build, rings);
        if (code != kGaveNone) {
            return give_up(code);
        }
        const uint32_t landing = l1(build)[(KM_PUT_LANDING - KM_PUT_TAKEN) / 4];
        if (rings.slots == 0) {
            return refuse(kWherePutRings);  // a batch follows only into rings
        }
        if (landing == 0) {
            return refuse(kWherePutLanding);
        }
        volatile tt_l1_ptr uint32_t* own = l1(block);
        code = core.poll_at(
            kWhereAskConfirm,
            [&] {
                invalidate_l1_cache();
                return (
                    own[KM_OWN_PUT_NUMBER / 4] ==
                        KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4]) &&
                    own[KM_OWN_PUT_NUMBER / 4 + 1] ==
                        KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4 + 1])
                );
            },
            limit
        );
        if (code != kGaveNone) {
            return give_up(code);
        }
        if (put_refusal(own, kGaveNone) != kGaveNone) {
            return refuse(kWherePutRefused);  // an earlier batch's bad record
        }
        if (far) {  // the lead reads the batch from here: kept until confirmed
            const bool sent = (
                ask_line_at(
                    core,
                    slot,
                    sequence,
                    queue,
                    holder,
                    landing,
                    KM_PUT_BATCH_BYTES,
                    0,
                    1,
                    batch,
                    pages_port(core),
                    0,
                    0,
                    nullptr,
                    0,
                    KM_ASK_RING_BATCH
                )
            );
            if (!sent) {
                return false;
            }
            code = core.poll_at(
                kWhereAskConfirm,
                [&] {
                    invalidate_l1_cache();
                    return (
                        own[KM_OWN_PUT_NUMBER / 4] ==
                            KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4]) &&
                        own[KM_OWN_PUT_NUMBER / 4 + 1] ==
                            KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4 + 1])
                    );
                },
                limit
            );
            head[KM_BATCH_USED] = KM_BATCH_HEAD;
            head[KM_BATCH_RECORDS] = 0;
            return code == kGaveNone || give_up(code);
        }
        const uint32_t parity = own[KM_OWN_PUT_SENT / 4] & 1u;
        const uint32_t owner = (
            (me * 2 + (core.role() == kRoleWriter ? 1 : 0)) * 2 + parity
        );
        volatile tt_l1_ptr uint32_t* returned = l1(mine + queue.returned);
        returned[0] = kAskNoAnswer;
        invalidate_l1_cache();  // a fence: the store lands before the answer can
        noc_fast_atomic_increment<noc_mode, true>(
            noc_index,
            write_at_cmd_buf,
            core.core_noc(link, area + queue.tail),
            NOC_UNICAST_WRITE_VC,
            1,
            31,
            false,
            false,
            mine + queue.returned
        );
        atomic_return_reset(noc_index, write_at_cmd_buf);
        code = core.poll_at(
            kWhereAskNumber,
            [&] {
                invalidate_l1_cache();
                return (
                    ncrisc_noc_nonposted_atomics_flushed(noc_index) &&
                    returned[0] != kAskNoAnswer
                );
            },
            limit
        );
        if (code != kGaveNone) {
            return give_up(code);
        }
        const uint32_t number = returned[0];
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = number + 1;
#endif
        code = put_rings_read(core, link, area, build, rings, number);
        if (code != kGaveNone) {
            return give_up(code);
        }
        const uint32_t first = batch_page(view.count(), holder, view.here(), owner);
        // the line, its check folded as it is written (every word set: no memset)
        uint32_t made[16];
        made[KM_ASK_NUMBER] = 0;
        made[KM_ASK_END] = 0;
        made[KM_ASK_TO] = 0;
        made[KM_ASK_DRAM] = 0;
        made[KM_ASK_DRAM_FIRST] = 0;
        made[KM_ASK_KEEPER] = 0;
        made[KM_ASK_TENSOR] = landing;
        made[KM_ASK_PAGE] = KM_PUT_BATCH_BYTES;
        made[KM_ASK_FIRST] = first;
        made[KM_ASK_PAGES] = 1;
        made[KM_ASK_CORE] = core.control(KM_CONTROL_CORES)[core.args().me];
        made[KM_ASK_COUNT] = (
            core.args().control + KM_CONTROL_PORT + pages_port(core) * KM_PORT_STRIDE +
            KM_PORT_COUNT * 4
        );
        made[KM_ASK_HOLDER] = holder;
        made[KM_ASK_FROM] = view.here();
        made[KM_ASK_RING] = KM_ASK_OP_WRITE << KM_ASK_OP_SHIFT | KM_ASK_RING_BATCH;
        made[KM_ASK_OWNER] = owner;
        line_copy(l1(mine + queue.own), made, number + 1);
        const uint32_t to_line = (
            rings.queue + KM_QUEUE_PUTS + number % KM_QUEUE_LINES * 64
        );
        noc_async_write(mine + queue.own, core.core_noc(link, to_line), 64);
#if KM_GUARD && defined(KM_PAGE_LINKS)
        held = 0;  // written: its queue no longer waits for it
#endif
        code = core.poll_at(
            kWhereAskSent,
            [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            },
            limit
        );
        own[KM_OWN_PUT_SENT / 4] = own[KM_OWN_PUT_SENT / 4] + 1;
        own[KM_OWN_PUT_NUMBER / 4 + parity] = KM_OWN_CONFIRM(number, holder);
        if (code == kGaveNone) {
            PutRun run;
            put_run_clear(run);
            run.rings = rings;
            run.holder = holder;
            run.area = area;
            run.build = build;
            run.answer = mine + queue.returned;
            run.number = number;
            run.hops = 1;
            run.address = landing;
            run.bytes = KM_PUT_BATCH_BYTES;
            run.first = first;
            run.pages = 1;
            run.owner = owner;
            code = put_ring_pieces(core, run, batch, 1);
        }
        head[KM_BATCH_USED] = KM_BATCH_HEAD;
        head[KM_BATCH_RECORDS] = 0;
        return code == kGaveNone || give_up(code);
    }

    // This CPU's batch `head` for `command`: an earlier command's emptied. KM_GUARD:
    // one with records left (no km::put_wait) gives up by name (putunsent, handler 0).
    template <typename Kernel>
    inline bool batch_begin(
        const Kernel& core,
        const km_command_t& command,
        uint32_t word,
        volatile tt_l1_ptr uint32_t* head
    ) {
        if (
            head[KM_BATCH_SEQUENCE] == command.sequence &&
            head[KM_BATCH_USED] >= KM_BATCH_HEAD
        ) {
            return true;
        }
        const bool left = (
            head[KM_BATCH_USED] >= KM_BATCH_HEAD && head[KM_BATCH_RECORDS] != 0
        );
        head[KM_BATCH_USED] = KM_BATCH_HEAD;
        head[KM_BATCH_RECORDS] = 0;
        head[KM_BATCH_SEQUENCE] = command.sequence;
#if KM_GUARD
        if (left) {
            core.gave_up(
                word, kGaveBadTransfer, kWherePutUnsent, slot(command), command.sequence
            );
            return false;
        }
#endif
        static_cast<void>(left), static_cast<void>(word);
        return true;
    }

    // Bytes `offset` on of page `page` become L1 `source`'s, unwaited (put_wait): here
    // a NoC write (`source` kept), else a record in this CPU's batch. False: gave up.
    template <typename Kernel, uint32_t Base>
    inline bool put_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t source
    ) {
        // multiples of 4 inside the page, `source` with the offset's low 4 bits
        const uint32_t page_bytes = tensor.page_bytes();
        const uint32_t word = core.role() == kRoleWriter ? kStWriter : kStReader;
        if (
            bytes == 0 || (offset | bytes) % 4 != 0 || offset >= page_bytes ||
            bytes > page_bytes - offset || (source ^ offset) % 16 != 0
        ) {
            core.gave_up(
                word, kGaveBadTransfer, kWhereAsk, slot(command), command.sequence
            );
            return false;
        }
        if (!pages_inside(core, slot(command), command.sequence, tensor, page, 1)) {
            return false;  // KM_GUARD
        }
        if constexpr (Tensor<Base>::kLocal) {
            noc_async_write(source, tensor.accessor.get_noc_addr(page, offset), bytes);
            return true;
        } else {
            const PageAt at = page_at(tensor.word, page);
            if (at.island == island()) {
                noc_async_write(
                    source,
                    TensorAccessor(Tensor<Base>::kArgs, at.address)
                        .get_noc_addr(at.index, offset),
                    bytes
                );
                return true;
            }
            const uint32_t own = islands_at(core.args().control).own_words();
            const uint32_t batch = put_batch(own, core.role() == kRoleWriter ? 1 : 0);
            if (batch == 0 || offset + bytes > (1u << KM_BATCH_SPAN_SHIFT)) {
                core.gave_up(
                    word,
                    kGaveBadItem,
                    kWhereAsk,
                    slot(command) | at.island << 8,
                    command.sequence
                );
                return false;
            }
            volatile tt_l1_ptr uint32_t* head = l1(batch);
            if (!batch_begin(core, command, word, head)) {
                return false;
            }
            // a record's bytes at most: a batch's, less its header, the record's and
            // the offset's low 4 bits
            constexpr uint32_t most = KM_PUT_BATCH_BYTES - 3 * KM_BATCH_HEAD;
            for (uint32_t done = 0; done < bytes;) {
                const uint32_t to = offset + done;
                const uint32_t n = bytes - done < most ? bytes - done : most;
                const uint32_t size = KM_BATCH_HEAD + (to % 16 + n + 15) / 16 * 16;
                if (
                    head[KM_BATCH_RECORDS] != 0 &&
                    (
                        head[KM_BATCH_HOLDER] != at.island ||
                        head[KM_BATCH_USED] + size > KM_PUT_BATCH_BYTES
                    ) &&
                    !put_batch_send(core, slot(command), command.sequence, batch)
                ) {
                    return false;
                }
                head[KM_BATCH_HOLDER] = at.island;
                const uint32_t record = batch + head[KM_BATCH_USED];
                l1(record)[0] = at.address;
                l1(record)[1] = at.index;
                l1(record)[2] = page_bytes;
                l1(record)[3] = to | n << KM_BATCH_SPAN_SHIFT;
                volatile tt_l1_ptr uint32_t* into = (
                    l1(record + KM_BATCH_HEAD + to % 16)
                );
                const volatile tt_l1_ptr uint32_t* from = l1(source + done);
                for (uint32_t w = 0; w < n / 4; w++) {
                    into[w] = from[w];
                }
                head[KM_BATCH_USED] = head[KM_BATCH_USED] + size;
                head[KM_BATCH_RECORDS] = head[KM_BATCH_RECORDS] + 1;
                done += n;
            }
            return true;
        }
    }

    // This CPU's batch sent, then waits until its batches were confirmed (written
    // there) and its writes here are written. False: gave up.
    template <typename Kernel>
    inline bool put_wait(const Kernel& core, const km_command_t& command) {
        const uint32_t mine = islands_at(core.args().control).own_words();
#if defined(KM_TENSOR_TABLE)  // else every page is here: no batch
        const uint32_t batch = put_batch(mine, core.role() == kRoleWriter ? 1 : 0);
        if (
            batch != 0 && l1(batch)[KM_BATCH_SEQUENCE] == command.sequence &&
            l1(batch)[KM_BATCH_RECORDS] != 0 &&
            !put_batch_send(core, slot(command), command.sequence, batch)
        ) {
            return false;
        }
#endif
        volatile tt_l1_ptr uint32_t* own = (
            l1(mine + (core.role() == kRoleWriter ? KM_OWN_CPU_BYTES : 0))
        );
        const uint32_t code = core.poll_at(
            kWhereAskConfirm,
            [&] {
                invalidate_l1_cache();
                return (
                    ncrisc_noc_nonposted_writes_flushed(noc_index) &&
                    (
                        mine == 0 ||
                        (
                            own[KM_OWN_PUT_NUMBER / 4] ==
                                KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4]) &&
                            own[KM_OWN_PUT_NUMBER / 4 + 1] ==
                                KM_OWN_CONFIRMED(own[KM_OWN_PUT_CONFIRMED / 4 + 1])
                        )
                    )
                );
            },
            core.args().wait_limit
        );
        if (code != kGaveNone) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                code,
                kWhereAsk,
                slot(command) | island() << 8,
                command.sequence
            );
            return false;
        }
        if (mine != 0 && put_refusal(own, kGaveNone) != kGaveNone) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                kGaveBadItem,
                kWherePutRefused,
                slot(command) | island() << 8,
                command.sequence
            );
            return false;
        }
        return true;
    }

    // put_bytes, then put_wait: the bytes written on return.
    template <typename Kernel, uint32_t Base>
    inline bool write_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Tensor<Base>& tensor,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t source
    ) {
        return (
            put_bytes(core, command, tensor, page, offset, bytes, source) &&
            put_wait(core, command)
        );
    }

    // Whether a copy's side names, by its reference word, a tensor of which another
    // island holds pages (its pages then go page by page by their holder).
    inline bool copy_placed(const km_copy_side_t& side) {
        return side.bank == KM_COPY_INTERLEAVED && held_elsewhere(side.address);
    }

    // The copy of two tensors no other island holds pages of, by their bank addresses
    // here; a side placed over islands keeps its word (copy_across).
    inline km_copy_t copy_resolved(km_copy_t c) {
        invalidate_l1_cache();  // the table may have grown since the last read
        const auto resolve = [](km_copy_side_t& side) {
            if (
                side.bank == KM_COPY_INTERLEAVED && side.address < KM_TENSORS_MAX &&
                !held_elsewhere(side.address)
            ) {
                side.address = page_at(side.address, side.first).address;
            }
        };
        resolve(c.from);
        resolve(c.to);
        return c;
    }

    // Whether a copy has a side with pages another island holds.
    inline bool copy_crosses(const km_copy_t& c) {
        invalidate_l1_cache();  // the table may have grown since the last read
        return copy_placed(c.from) || copy_placed(c.to);
    }

    // Reader: rank `rank` of `count` copies by chunks; each run a placed side holds on
    // another island is one get or put line, waited per chunk. False: gave up.
    inline bool copy_across(
        const Reader& reader,
        const km_command_t& command,
        const km_copy_t& c,
        uint32_t rank,
        uint32_t count
    ) {
        uint32_t code = kGaveNone;
        const auto give_up = [&](uint32_t why) {
            reader.gave_up(kStReader, why, kWhereCopy, slot(command), command.sequence);
            return false;
        };
        if (rank >= count || !km_copy_fits(&c, count, MEM_L1_SIZE, NUM_DRAM_BANKS)) {
            return give_up(kGaveBadTransfer);
        }
        const auto wait = [&](bool (*ready)()) {
            code = reader.poll_at(kWhereCopy, ready, reader.args().wait_limit);
            return code == kGaveNone;
        };
        const auto read_done = [] {
            return ncrisc_noc_reads_flushed(noc_index);
        };
        const auto write_done = [] {
            return ncrisc_noc_nonposted_writes_flushed(noc_index);
        };
        // the lines' pages on the port; a miss names the island
        const auto copy_wait = [&](uint32_t holder, uint32_t pages) {
            return (
                ask_wait(
                    reader,
                    slot(command),
                    command.sequence,
                    pages_port(reader),
                    pages,
                    holder
                )
            );
        };
        const uint32_t here = island();
        const bool from = copy_placed(c.from);
        const bool to = copy_placed(c.to);
        const Partition share = partition(c.pages, rank, count);
        const uint32_t chunk_pages = c.chunk / c.page;
        if (from != to) {
            // the placed side's runs: elsewhere one line each, DRAM to DRAM; here
            // through the chunk
            const km_copy_side_t& placed = from ? c.from : c.to;
            const km_copy_side_t& mine = from ? c.to : c.from;
            const AskQueue queue = from ? ask_gets() : ask_puts(kRoleReader);
            uint32_t lined = 0, holder = here;
            for (uint32_t k = 0; k < share.len;) {
                const uint32_t page = placed.first + share.start + k;
                const PageAt where = page_at(placed.address, page);
                const uint32_t run = (
                    page_run(placed.address, page, share.len - k, where)
                );
                if (where.island != here) {
                    if (!ask_line_at(
                        reader,
                        slot(command),
                        command.sequence,
                        queue,
                        where.island,
                        where.address,
                        c.page,
                        where.index,
                        run,
                        mine.address,
                        pages_port(reader),
                        mine.bank == KM_COPY_INTERLEAVED ? 1 : 2 + mine.bank,
                        mine.first + share.start + k
                    )) {
                        return false;
                    }
                    lined += run;
                    holder = where.island;
                    k += run;
                    continue;
                }
                const uint32_t n = run < chunk_pages ? run : chunk_pages;
                km_copy_side_t local = placed;
                local.address = where.address;
                for (uint32_t m = 0; m < n; m++) {
                    const uint64_t at = (
                        from
                            ? copy_noc(local, c.page, where.index + m)
                            : copy_noc(mine, c.page, mine.first + share.start + k + m)
                    );
                    noc_async_read(at, c.buffer + m * c.page, c.page);
                }
                if (!wait(read_done)) {
                    return give_up(code);
                }
                for (uint32_t m = 0; m < n; m++) {
                    const uint64_t at = (
                        from
                            ? copy_noc(mine, c.page, mine.first + share.start + k + m)
                            : copy_noc(local, c.page, where.index + m)
                    );
                    noc_async_write(c.buffer + m * c.page, at, c.page);
                }
                if (!wait(write_done)) {
                    return give_up(code);
                }
                k += n;
            }
            return lined == 0 || copy_wait(holder, lined);
        }
        // One side of `n` pages from `start`: local ones by `local(noc, k)`, runs held
        // elsewhere one line each from L1 `at`. Returns pages done, last run's island.
        const auto side = [&](
            const km_copy_side_t& s,
            bool placed,
            const AskQueue& queue,
            uint32_t start,
            uint32_t n,
            uint32_t at,
            auto local,
            uint32_t& holder
        ) -> uint32_t {
            uint32_t lined = 0;
            for (uint32_t k = 0; k < n;) {
                const uint32_t page = s.first + start + k;
                const PageAt where = placed ? page_at(s.address, page)
                                            : PageAt{here, s.address, page};
                if (where.island == here) {
                    km_copy_side_t mine = s;
                    mine.address = where.address;
                    local(copy_noc(mine, c.page, where.index), k);
                    k++;
                    continue;
                }
                const uint32_t run = page_run(s.address, page, n - k, where);
                if (!ask_line(
                    reader,
                    command,
                    queue,
                    where.island,
                    where.address,
                    c.page,
                    where.index,
                    run,
                    at + k * c.page,
                    pages_port(reader)
                )) {
                    return 0xFFFFFFFFu;
                }
                lined += run;
                holder = where.island;
                k += run;
            }
            return lined;
        };
        for (uint32_t done = 0; done < share.len; done += chunk_pages) {
            const uint32_t n = (
                share.len - done < chunk_pages ? share.len - done : chunk_pages
            );
            const uint32_t start = share.start + done;
            uint32_t holder = here, to_holder = here;  // each side's own, for its wait
            const uint32_t got = side(
                c.from,
                from,
                ask_gets(),
                start,
                n,
                c.buffer,
                [&](uint64_t noc, uint32_t k) {
                    noc_async_read(noc, c.buffer + k * c.page, c.page);
                },
                holder
            );
            if (got == 0xFFFFFFFFu) {
                return false;
            }
            if (!wait(read_done)) {
                return give_up(code);
            }
            if (got != 0 && !copy_wait(holder, got)) {
                return false;
            }
            const uint32_t put = side(
                c.to,
                to,
                ask_puts(kRoleReader),
                start,
                n,
                c.buffer,
                [&](uint64_t noc, uint32_t k) {
                    noc_async_write(c.buffer + k * c.page, noc, c.page);
                },
                to_holder
            );
            if (put == 0xFFFFFFFFu) {
                return false;
            }
            if (!wait(write_done)) {
                return give_up(code);
            }
            if (put != 0 && !copy_wait(to_holder, put)) {
                return false;
            }
        }
        return true;
    }

    // Records in this CPU's batch for island `holder`: bytes `offset` on of page
    // `index` (`page` bytes) at bank address `address`, L1 `source`'s. False: gave up.
    template <typename Kernel>
    inline bool put_records(
        const Kernel& core,
        const km_command_t& command,
        uint32_t holder,
        uint32_t address,
        uint32_t index,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t source
    ) {
        const uint32_t own = islands_at(core.args().control).own_words();
        const uint32_t batch = put_batch(own, core.role() == kRoleWriter ? 1 : 0);
        if (batch == 0 || offset + bytes > (1u << KM_BATCH_SPAN_SHIFT)) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                kGaveBadItem,
                kWhereAsk,
                slot(command) | holder << 8,
                command.sequence
            );
            return false;
        }
        volatile tt_l1_ptr uint32_t* head = l1(batch);
        if (!batch_begin(
            core, command, core.role() == kRoleWriter ? kStWriter : kStReader, head
        )) {
            return false;
        }
        // a record's bytes at most: a batch's, less its header, the record's and the
        // offset's low 4 bits
        constexpr uint32_t most = KM_PUT_BATCH_BYTES - 3 * KM_BATCH_HEAD;
        for (uint32_t done = 0; done < bytes;) {
            const uint32_t to = offset + done;
            const uint32_t n = bytes - done < most ? bytes - done : most;
            const uint32_t size = KM_BATCH_HEAD + (to % 16 + n + 15) / 16 * 16;
            if (
                head[KM_BATCH_RECORDS] != 0 &&
                (
                    head[KM_BATCH_HOLDER] != holder ||
                    head[KM_BATCH_USED] + size > KM_PUT_BATCH_BYTES
                ) &&
                !put_batch_send(core, slot(command), command.sequence, batch)
            ) {
                return false;
            }
            head[KM_BATCH_HOLDER] = holder;
            const uint32_t record = batch + head[KM_BATCH_USED];
            l1(record)[0] = address;
            l1(record)[1] = index;
            l1(record)[2] = page;
            l1(record)[3] = to | n << KM_BATCH_SPAN_SHIFT;
            volatile tt_l1_ptr uint32_t* into = l1(record + KM_BATCH_HEAD + to % 16);
            const volatile tt_l1_ptr uint32_t* from = l1(source + done);
            for (uint32_t w = 0; w < n / 4; w++) {
                into[w] = from[w];
            }
            head[KM_BATCH_USED] = head[KM_BATCH_USED] + size;
            head[KM_BATCH_RECORDS] = head[KM_BATCH_RECORDS] + 1;
            done += n;
        }
        return true;
    }

    // Built for one island (no tensor table): SizedTensor's and BankRange's words are
    // bank addresses and every page is here.
#if defined(KM_TENSOR_TABLE)
    constexpr bool kDramLocal = false;
#else
    constexpr bool kDramLocal = true;
#endif

    // An interleaved DRAM tensor (word `word`: its reference word) read and written in
    // pages of `page_bytes` (64s), as long as its entry's bytes in each bank allow.
    struct SizedTensor {
        using DramForm = void;
        uint32_t word;
        uint32_t bytes;

        SizedTensor(uint32_t word, uint32_t page_bytes) :
            word(word), bytes(page_bytes) {
        }

        uint32_t page_bytes() const {
            return bytes;
        }

        // Built for one island: page `page` plus `offset`, as a kernel names it.
        uint64_t local(uint32_t page, uint32_t offset) const {
            const InterleavedAddrGen<true> pages = {
                .bank_base_address = word, .page_size = bytes
            };
            return pages.get_noc_addr(page, offset);
        }

        DramRun place(uint32_t page, uint32_t most) const {
            return sized_page_at(word, bytes, page, most);
        }
    };

    // A range of DRAM bank `bank` (word `word`: its entry, or a bank address there)
    // in pages of `page_bytes` (64s); an entry's bank and bank address are its own.
    struct BankRange {
        using DramForm = void;
        uint32_t word;
        uint32_t bank;
        uint32_t bytes;

        BankRange(uint32_t word, uint32_t bank, uint32_t page_bytes) :
            word(word), bank(bank), bytes(page_bytes) {
        }

        uint32_t page_bytes() const {
            return bytes;
        }

        // Built for one island: page `page` plus `offset` in the bank.
        uint64_t local(uint32_t page, uint32_t offset) const {
            return get_noc_addr_from_bank_id<true>(bank, word + page * bytes + offset);
        }

        DramRun place(uint32_t page, uint32_t) const {
            return bank_page_at(word, bank, bytes, page);
        }
    };

    // A page the entry of a SizedTensor or BankRange refuses: recorded, false.
    template <typename Kernel>
    inline bool dram_refused(const Kernel& core, uint32_t slot, uint32_t sequence) {
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveBadItem,
            kWhereAsk,
            slot,
            sequence
        );
        return false;
    }

    // The bank and bank address of byte `offset` of index `index` of the DRAM pages
    // of `page` bytes at bank address `address` (DramRun's).
    struct DramSpot {
        uint32_t bank;
        uint32_t address;
    };

    inline DramSpot dram_spot(
        const DramRun& at, uint32_t index, uint32_t page, uint32_t offset
    ) {
        return {
            index % NUM_DRAM_BANKS, at.address + index / NUM_DRAM_BANKS * page + offset
        };
    }

    // Pages first .. of `form` into L1 `to`: here a read a page, another island's
    // runs a get line each, waited for. One island: the reads alone. False: gave up.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool read_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Form& form,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        if (!pages_inside(core, slot, sequence, form, first, pages)) {
            return false;  // KM_GUARD
        }
        const uint32_t bytes = form.page_bytes();
        if constexpr (kDramLocal) {
            for (uint32_t k = 0; k < pages; k++) {
                noc_async_read(form.local(first + k, 0), to + k * bytes, bytes);
            }
            return true;
        } else {
            const uint32_t here = island();
            const uint32_t port = pages_port(core);
            invalidate_l1_cache();  // the table may have grown since the last read
            uint32_t asked = 0, holder = here;
            for (uint32_t k = 0; k < pages;) {
                const DramRun at = form.place(first + k, pages - k);
                if (at.pages == 0) {
                    return dram_refused(core, slot, sequence);
                }
                if (at.island == here) {
                    const InterleavedAddrGen<true> place = {
                        .bank_base_address = at.address, .page_size = bytes
                    };
                    for (uint32_t m = 0; m < at.pages; m++) {
                        noc_async_read(
                            place.get_noc_addr(at.index + m),
                            to + (k + m) * bytes,
                            bytes
                        );
                    }
                } else {
                    if (!ask_line_at(
                        core,
                        slot,
                        sequence,
                        ask_gets(core.role()),
                        at.island,
                        at.address,
                        bytes,
                        at.index,
                        at.pages,
                        to + k * bytes,
                        port
                    )) {
                        return false;
                    }
                    asked += at.pages;
                    holder = at.island;
                }
                k += at.pages;
            }
            return asked == 0 || ask_wait(core, slot, sequence, port, asked, holder);
        }
    }

    // read_pages_at of `form` for `command`.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool read_pages(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t first,
        uint32_t pages,
        uint32_t to
    ) {
        return (
            read_pages_at(core, slot(command), command.sequence, form, first, pages, to)
        );
    }

    // Pages first .. of `form` from L1 `from`: here a write a page (unwaited), another
    // island's runs a put line each, waited. `from` free after the caller's barrier.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool write_pages_at(
        const Kernel& core,
        uint32_t slot,
        uint32_t sequence,
        const Form& form,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        if (!pages_inside(core, slot, sequence, form, first, pages)) {
            return false;  // KM_GUARD
        }
        const uint32_t bytes = form.page_bytes();
        if (!page_source_ok(core, from, bytes KM_LINE)) {
            return false;  // KM_GUARD
        }
        if constexpr (kDramLocal) {
            for (uint32_t k = 0; k < pages; k++) {
                noc_async_write(from + k * bytes, form.local(first + k, 0), bytes);
            }
            return true;
        } else {
            const uint32_t here = island();
            const uint32_t port = pages_port(core);
            invalidate_l1_cache();  // the table may have grown since the last read
            uint32_t put = 0, holder = here;
            for (uint32_t k = 0; k < pages;) {
                const DramRun at = form.place(first + k, pages - k);
                if (at.pages == 0) {
                    return dram_refused(core, slot, sequence);
                }
                if (at.island == here) {
                    const InterleavedAddrGen<true> place = {
                        .bank_base_address = at.address, .page_size = bytes
                    };
                    for (uint32_t m = 0; m < at.pages; m++) {
                        noc_async_write(
                            from + (k + m) * bytes,
                            place.get_noc_addr(at.index + m),
                            bytes
                        );
                    }
                } else {
                    if (!ask_line_at(
                        core,
                        slot,
                        sequence,
                        ask_puts(core.role()),
                        at.island,
                        at.address,
                        bytes,
                        at.index,
                        at.pages,
                        from + k * bytes,
                        port
                    )) {
                        return false;
                    }
                    put += at.pages;
                    holder = at.island;
                }
                k += at.pages;
            }
            return put == 0 || ask_wait(core, slot, sequence, port, put, holder);
        }
    }

    // write_pages_at of `form` for `command`.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool write_pages(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t first,
        uint32_t pages,
        uint32_t from KM_SOURCE_LINE
    ) {
        return (
            write_pages_at(
                core, slot(command), command.sequence, form, first, pages, from KM_LINE
            )
        );
    }

    // `bytes` at `offset` of page `page` of `form` into L1 `into`, not waited for
    // (bytes_wait): here a NoC read, else a get line, `asked` + 1. False: gave up.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool ask_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into,
        uint32_t& asked
    ) {
        if (!pages_inside(core, slot(command), command.sequence, form, page, 1)) {
            return false;  // KM_GUARD
        }
        if constexpr (kDramLocal) {
#if KM_GUARD  // the range in its page and on the read's 64-byte phase
            if (!bytes_fit(core, command, form.page_bytes(), offset, bytes, into)) {
                return false;
            }
#endif
            noc_async_read(form.local(page, offset), into, bytes);
            return true;
        } else {
            if (!bytes_fit(core, command, form.page_bytes(), offset, bytes, into)) {
                return false;
            }
            invalidate_l1_cache();  // the table may have grown since the last read
            const DramRun at = form.place(page, 1);
            if (at.pages == 0) {
                return dram_refused(core, slot(command), command.sequence);
            }
            const DramSpot spot = dram_spot(at, at.index, form.page_bytes(), offset);
            if (at.island == island()) {
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(spot.bank, spot.address),
                    into,
                    bytes
                );
                return true;
            }
            // each piece as a page of its own from its 64-byte line, index its bank
            const uint32_t piece = bytes_piece(core);
            for (uint32_t done = 0; done < bytes; done += piece) {
                const uint32_t n = bytes - done < piece ? bytes - done : piece;
                const uint32_t low = (spot.address + done) % 64;
                if (!ask_bytes_line(
                    core,
                    slot(command),
                    command.sequence,
                    at.island,
                    spot.address + done - low,
                    (low + n + 15) / 16 * 16,
                    spot.bank,
                    low,
                    n,
                    into + done
                )) {
                    return false;
                }
                asked++;
            }
            return true;
        }
    }

    // ask_bytes of `form`, then bytes_wait: the bytes in L1 `into` on return.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool read_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t into
    ) {
        uint32_t asked = 0;
        return (
            ask_bytes(core, command, form, page, offset, bytes, into, asked) &&
            bytes_wait(core, command, asked)
        );
    }

    // Bytes `offset` on of page `page` of `form` become L1 `source`'s, unwaited
    // (put_wait): here a NoC write, else records in this CPU's batch. False: gave up.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool put_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t source
    ) {
        if (!pages_inside(core, slot(command), command.sequence, form, page, 1)) {
            return false;  // KM_GUARD
        }
        if constexpr (kDramLocal) {
#if KM_GUARD  // multiples of 4 inside the page, `source` with the offset's low 4 bits
            const uint32_t page_bytes = form.page_bytes();
            if (
                bytes == 0 || (offset | bytes) % 4 != 0 || offset >= page_bytes ||
                bytes > page_bytes - offset || (source ^ offset) % 16 != 0
            ) {
                core.gave_up(
                    core.role() == kRoleWriter ? kStWriter : kStReader,
                    kGaveBadTransfer,
                    kWhereAsk,
                    slot(command),
                    command.sequence
                );
                return false;
            }
#endif
            noc_async_write(source, form.local(page, offset), bytes);
            return true;
        } else {
            // multiples of 4 inside the page, `source` with the offset's low 4 bits
            const uint32_t page_bytes = form.page_bytes();
            if (
                bytes == 0 || (offset | bytes) % 4 != 0 || offset >= page_bytes ||
                bytes > page_bytes - offset || (source ^ offset) % 16 != 0
            ) {
                core.gave_up(
                    core.role() == kRoleWriter ? kStWriter : kStReader,
                    kGaveBadTransfer,
                    kWhereAsk,
                    slot(command),
                    command.sequence
                );
                return false;
            }
            invalidate_l1_cache();  // the table may have grown since the last read
            const DramRun at = form.place(page, 1);
            if (at.pages == 0) {
                return dram_refused(core, slot(command), command.sequence);
            }
            const DramSpot spot = dram_spot(at, at.index, page_bytes, 0);
            if (at.island == island()) {
                noc_async_write(
                    source,
                    get_noc_addr_from_bank_id<true>(spot.bank, spot.address + offset),
                    bytes
                );
                return true;
            }
            // the page's start in its bank as index `bank` of pages at that address
            return (
                put_records(
                    core,
                    command,
                    at.island,
                    spot.address,
                    spot.bank,
                    page_bytes,
                    offset,
                    bytes,
                    source
                )
            );
        }
    }

    // put_bytes of `form`, then put_wait: the bytes written on return.
    template <typename Kernel, typename Form, typename = typename Form::DramForm>
    inline bool write_bytes(
        const Kernel& core,
        const km_command_t& command,
        const Form& form,
        uint32_t page,
        uint32_t offset,
        uint32_t bytes,
        uint32_t source
    ) {
        return (
            put_bytes(core, command, form, page, offset, bytes, source) &&
            put_wait(core, command)
        );
    }

    // Collectives across islands: a rank's pages in its island's DRAM go to a neighbour
    // island's tensor by the page CPUs, a put line a run; waited for once at the end.

    // Pages posted by km::gather_pages and not yet waited for, the last island posted
    // to.
    struct Gather {
        uint32_t pages;
        uint32_t island;
    };

    // A gather's keeper word (km::keeper): flat rank + 1 in bits 0 to 13, ranks 14 to
    // 21, port 22 to 31; all ones for a value past its bits (refused by gather_pages).
    constexpr uint32_t kKeeperRanksShift = 14, kKeeperPortShift = 22;

    // Keepers: flat ranks rank .. rank + ranks - 1, all of the far island's, and their
    // port; once a gather's pages are all written there, keeper k counts share k.
    constexpr uint32_t keeper(uint32_t rank, uint32_t port, uint32_t ranks = 1) {
        if (
            rank + 1 >= 1u << kKeeperRanksShift ||
            ranks >= 1u << (kKeeperPortShift - kKeeperRanksShift) ||
            port >= 1u << (32 - kKeeperPortShift)
        ) {
            return ~0u;
        }
        return (rank + 1) | ranks << kKeeperRanksShift | port << kKeeperPortShift;
    }

    // `keeper` (km::keeper's flat ranks) as island `to`'s holder reads it: its own
    // ranks (KM_KEEPER_*); 0 for none, ~0u for one outside `to`'s ranks or no rank.
    inline uint32_t keeper_there(const Islands& view, uint32_t keeper, uint32_t to) {
        if (keeper == 0) {
            return 0;
        }
        const uint32_t rank = (keeper & ((1u << kKeeperRanksShift) - 1)) - 1;
        const uint32_t ranks = (
            keeper >> kKeeperRanksShift &
            ((1u << (kKeeperPortShift - kKeeperRanksShift)) - 1)
        );
        const uint32_t first = view.entry_first(to), count = view.entry_count(to);
        if (ranks == 0 || rank < first || rank - first + ranks > count) {
            return ~0u;
        }
        return (
            (rank - first + 1) | (ranks - 1) << KM_KEEPER_RANKS_SHIFT |
            (keeper >> kKeeperPortShift) << KM_KEEPER_PORT_SHIFT
        );
    }

    // Page `page` of `tensor` on island `island`: a copy's there, a split tensor's
    // where page_at says (another island's: address 0).
    inline PageAt gather_place(uint32_t tensor, uint32_t page, uint32_t island) {
        const Islands view(island_area());
        const volatile uint32_t* entry = tensor_entry(view, tensor);
        if (entry == nullptr || island >= view.count()) {
            return {island, 0, page};
        }
        if (entry[3] & 1u) {
            const volatile uint32_t* parts = entry + KM_TENSOR_HEADER_BYTES / 4;
            return {island, parts[island * kPartWords], page};
        }
        const PageAt at = page_at(tensor, page);
        return at.island == island ? at : PageAt{island, 0, page};
    }

    // gather_pages (below), page first + k of `tensor` into page `into_first` + k of
    // `into`.
    template <typename Kernel>
    __attribute__((noinline)) bool gather_run(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to,
        Gather& gather,
        uint32_t keeper,
        uint32_t into,
        uint32_t into_first
    ) {
        if (pages == 0) {
            return true;
        }
        const uint32_t target = into != 0 ? into : tensor;
        const Islands view = islands_at(core.args().control);
        const uint32_t here = view.here();
        const volatile uint32_t* entry = tensor_entry(view, tensor);
        const volatile uint32_t* other = tensor_entry(view, target);
        const auto give_up = [&](uint32_t code) {
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                code,
                kWhereAsk,
                slot(command) | to << 8,
                command.sequence
            );
            return false;
        };
        // tensors of the table, pages of one size, to a neighbour
        if (
            entry == nullptr || other == nullptr || other[0] != entry[0] ||
            to == here || view.hops(to) != 1
        ) {
            return give_up(kGaveBadItem);
        }
        const uint32_t kept = keeper_there(view, keeper, to);  // flat: `to`'s own
        if (kept == ~0u) {
            return give_up(kGaveBadItem);  // a keeper not all of `to`'s ranks
        }
#if KM_GUARD
        // the run inside both tensors (page_range_ok names its last page)
        if (
            !page_range_ok(core, tensor, first, pages, entry[0]) ||
            !page_range_ok(core, target, into_first, pages, entry[0])
        ) {
            return false;
        }
#endif
        const uint32_t bytes = entry[0];
        for (uint32_t k = 0; k < pages;) {
            const uint32_t p = first + k;
            const uint32_t q = into_first + k;
            const PageAt from = gather_place(tensor, p, here);
            const PageAt at = gather_place(target, q, to);
            if (from.address == 0 || at.address == 0) {
                return give_up(kGaveBadItem);  // not here, or not there
            }
            uint32_t run = page_run(tensor, p, pages - k, from);
            run = page_run(target, q, run, at);
            if (!ask_line_at(
                core,
                slot(command),
                command.sequence,
                ask_puts(core.role()),
                to,
                at.address,
                bytes,
                at.index,
                run,
                from.address,
                pages_port(core),
                1,
                from.index,
                nullptr,
                kept
            )) {
                return false;
            }
            gather.pages += run;
            gather.island = to;
            k += run;
        }
        return true;
    }

    // Pages first .. + pages - 1 of `tensor` here become those of `into` (0: `tensor`)
    // on neighbour `to`: a put line a run from DRAM, `keeper` counts. False: gave up.
    template <typename Kernel>
    inline bool gather_pages(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to,
        Gather& gather,
        uint32_t keeper = 0,
        uint32_t into = 0
    ) {
        return (
            gather_run(
                core, command, tensor, first, pages, to, gather, keeper, into, first
            )
        );
    }

    // Reader or writer: waits until every page `gather` posted was written on its
    // island (counted at its page port), then `gather` is empty. False: gave up.
    template <typename Kernel>
    inline bool gather_wait(
        const Kernel& core, const km_command_t& command, Gather& gather
    ) {
        if (gather.pages == 0) {
            return true;
        }
        const uint32_t pages = gather.pages;
        gather.pages = 0;
        return (
            ask_wait(
                core,
                slot(command),
                command.sequence,
                pages_port(core),
                pages,
                gather.island
            )
        );
    }

    // A give-up of the collectives' (kWhereAsk), recorded; false.
    template <typename Kernel>
    __attribute__((noinline)) bool coll_gave_up(
        const Kernel& core, const km_command_t& command, uint32_t code
    ) {
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            code,
            kWhereAsk,
            slot(command),
            command.sequence
        );
        return false;
    }

    // This CPU's atomics flushed (bounded). False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool coll_flushed(
        const Kernel& core, const km_command_t& command
    ) {
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [] {
                return ncrisc_noc_nonposted_atomics_flushed(noc_index);
            },
            core.args().wait_limit
        );
        return code == kGaveNone || coll_gave_up(core, command, code);
    }

    // Waits (bounded) until this core's L1 word `word` has counted `wanted`, then takes
    // them off by an atomic (a count landing meanwhile is not lost). False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool taken_off(
        const Kernel& core,
        const km_command_t& command,
        volatile tt_l1_ptr uint32_t* word,
        uint32_t wanted
    ) {
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [&] {
                invalidate_l1_cache();
                return static_cast<int32_t>(*word - wanted) >= 0;
            },
            core.args().wait_limit
        );
        if (code != kGaveNone) {
            return coll_gave_up(core, command, code);
        }
        noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(word)), 0u - wanted);
        return coll_flushed(core, command);
    }

    // Reader or writer, a keeper: waits until its port `port` has counted `pages` pages
    // gathered into this island (km::keeper), then takes them off it. False: gave up.
    template <typename Kernel>
    inline bool gathered(
        const Kernel& core, const km_command_t& command, uint32_t port, uint32_t pages
    ) {
        if (port >= KM_PORT_SLOTS) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
        return (
            pages == 0 ||
            taken_off(core, command, &port_words(core, port)[KM_PORT_COUNT], pages)
        );
    }

    // km::all_gather and km::all_reduce: every rank of the command calls one; the first
    // of an island's ranks sends its shares over the islands' tree, all share a fold.

    // The collectives' wall clocks (KM_COLL_STAMPS: a copy's reference word, a 128-byte
    // page a flat rank, written at the return); compiled out by default.
    enum CollStamp : uint32_t {
        kCsEntry,
        kCsMet,
        kCsArrived = 3,
        kCsConfirmed,
        kCsReleased,
        kCsReadCycles = 20,  // sums over this call's folds: waits for the reads,
        kCsAddCycles,        // the adds, waits for the writes, the words added
        kCsWriteCycles,
        kCsAddWords,
        kCsStamps = 32
    };

    // The last stage (kCsEntry .. kCsReleased) this CPU's collective reached: what a
    // leader's mark says it gave up in (an overlay part's own, as team_goes_now's).
#if defined(KM_OVERLAY_PART)
    inline uint32_t& coll_stage() {
        static uint32_t own = 0;
        return own;
    }
#else
    inline uint32_t coll_stage_state = 0;

    inline uint32_t& coll_stage() {
        return coll_stage_state;
    }
#endif
#if defined(KM_COLL_STAMPS)
#if defined(KM_OVERLAY_PART)
    // an overlay's statics are linked into its slot, in L1
    inline volatile tt_l1_ptr uint32_t* coll_words() {
        alignas(16) static uint32_t part[kCsStamps];
        return part;
    }

    inline void coll_stamps_in(uint32_t) {
    }
#else
    // a kernel's statics are the core's local memory, which the NoC cannot read: its
    // stamps are kept in 4 * kCsStamps bytes of L1 the program gives (coll_stamps_in)
    inline volatile tt_l1_ptr uint32_t*& coll_place() {
        static volatile tt_l1_ptr uint32_t* place = nullptr;
        return place;
    }

    inline volatile tt_l1_ptr uint32_t* coll_words() {
        return coll_place();
    }

    // The kernel's stamps at L1 `l1` (16-byte aligned, below the end of L1); else none.
    inline void coll_stamps_in(uint32_t l1) {
        const bool fits = l1 != 0 && l1 % 16 == 0 && l1 + 4 * kCsStamps <= MEM_L1_SIZE;
        coll_place() = fits ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1)
                            : nullptr;
    }
#endif

    inline void coll_stamp(uint32_t step) {
        coll_stage() = step;
        if (coll_words() != nullptr) {
            coll_words()[step] = wall();
        }
    }

    inline void coll_count(uint32_t step, uint32_t amount) {
        if (coll_words() != nullptr) {
            coll_words()[step] += amount;
        }
    }

    inline void coll_begin() {
        for (uint32_t w = 0; coll_words() != nullptr && w < kCsStamps; w++) {
            coll_words()[w] = 0;
        }
        coll_stamp(kCsEntry);
    }

    // This rank's stamps into its page of KM_COLL_STAMPS on its island, waited for.
    template <typename Kernel>
    inline void coll_stamps_out(const Kernel& core) {
        const uint32_t here = islands_at(core.args().control).here();
        const PageAt at = gather_place(KM_COLL_STAMPS, core.me(), here);
        const uint32_t words = reinterpret_cast<uint32_t>(coll_words());
        // a NoC write's source is L1 only (a kernel's statics are its local memory)
        if (at.address == 0 || words == 0 || words + 4 * kCsStamps > MEM_L1_SIZE) {
            return;
        }
        noc_async_write(
            words,
            pages_dram(KM_PAGES_DRAM, at.address, 4 * kCsStamps, at.index),
            4 * kCsStamps
        );
        core.poll_at(
            kWhereAsk,
            [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            },
            core.args().wait_limit
        );
    }
#else
    inline void coll_stamp(uint32_t step) {
        coll_stage() = step;
    }

    inline void coll_count(uint32_t, uint32_t) {
    }

    inline void coll_begin() {
    }

    inline void coll_stamps_in(uint32_t) {
    }

    template <typename Kernel>
    inline void coll_stamps_out(const Kernel&) {
    }
#endif

    // This island's ranks of `command`: the leader's flat rank, how many, this core's
    // place among them (from its flat rank `me`).
    struct Team {
        uint32_t leader;
        uint32_t size;
        uint32_t index;
    };

    // The releases and meetings so far in this command: a call's markers follow the
    // last call's, so a second collective never meets the first's marker.
    struct TeamGoes {
        uint32_t sequence;
        uint32_t goes;
        uint32_t meets;
    };

#if defined(KM_OVERLAY_PART)
    // a part's own: its .bss is zeroed at each call, and a command is one call
    inline TeamGoes& team_goes_now() {
        static TeamGoes own = {};
        return own;
    }
#else
    inline TeamGoes team_goes = {};

    inline TeamGoes& team_goes_now() {
        return team_goes;
    }
#endif

    // This CPU's releases and meetings in `command` (none yet as it begins).
    inline TeamGoes& team_now(const km_command_t& command) {
        TeamGoes& now = team_goes_now();
        if (now.sequence != command.sequence) {
            now = {command.sequence, 0, 0};
        }
        return now;
    }

    // The marker of `command`'s release or meeting `count`: its sequence, and count %
    // 7 + 1 (two in a row differ); no other command's word holds it (2^29 apart).
    inline uint32_t team_marker(const km_command_t& command, uint32_t count) {
        return command.sequence << 3 | (count % 7 + 1);
    }

    inline Team team_of(const Islands& view, const km_command_t& command, uint32_t me) {
        const uint32_t here = view.here();
        const uint32_t e0 = view.entry_first(here), e1 = e0 + view.entry_count(here);
        const uint32_t f0 = first(command), f1 = f0 + count(command);
        const uint32_t lo = f0 > e0 ? f0 : e0, hi = f1 < e1 ? f1 : e1;
        return {lo, hi > lo ? hi - lo : 0, me - lo};
    }

    // The leader of `command`'s ranks on island `island`: its index there.
    inline uint32_t team_leader(
        const Islands& view, const km_command_t& command, uint32_t island
    ) {
        const uint32_t e0 = view.entry_first(island), f0 = first(command);
        return (f0 > e0 ? f0 : e0) - e0;
    }

    // One more meeting on flat rank `rank` of this island (word KM_PORT_MET of its
    // KM_PORT_LEFT slot); `flush`: then this CPU's atomics flushed. False: gave up.
    template <typename Kernel>
    inline bool team_add(
        const Kernel& core,
        const km_command_t& command,
        uint32_t rank,
        bool flush = true
    ) {
        noc_semaphore_inc(
            core.core_noc(
                core.core_of(rank),
                core.args().control + KM_CONTROL_PORT + KM_PORT_LEFT * KM_PORT_STRIDE +
                    4 * KM_PORT_MET
            ),
            1
        );
        return !flush || coll_flushed(core, command);
    }

    // Waits (bounded) for `meetings` more on this core's meeting word, then takes them
    // off. False: gave up.
    template <typename Kernel>
    inline bool team_met(
        const Kernel& core, const km_command_t& command, uint32_t meetings
    ) {
        return (
            meetings == 0 ||
            taken_off(
                core, command, &port_words(core, KM_PORT_LEFT)[KM_PORT_MET], meetings
            )
        );
    }

    // This CPU's writes flushed (bounded). False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool team_wrote(
        const Kernel& core, const km_command_t& command
    ) {
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            },
            core.args().wait_limit
        );
        return code == kGaveNone || coll_gave_up(core, command, code);
    }

    // The team meets: each rank writes the meeting's marker into its word of the
    // leader's meeting words; the leader waits for all of them. False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool team_meet(
        const Kernel& core, const km_command_t& command, const Team& t
    ) {
        const uint32_t marker = team_marker(command, team_now(command).meets++);
        if (t.size < 2) {
            return true;
        }
        const uint32_t words = islands_at(core.args().control).meetings();
        if (words == 0 || t.size > l1(words)[0]) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
        if (t.index != 0) {
            noc_inline_dw_write(
                core.core_noc(core.core_of(t.leader), words + 4 + 4 * t.index), marker
            );
            return team_wrote(core, command);
        }
        const volatile tt_l1_ptr uint32_t* met = l1(words + 4);
        uint32_t k = 1;  // the ranks before it have met (a word keeps its marker)
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [&] {
                invalidate_l1_cache();
                while (k < t.size && met[k] == marker) {
                    k++;
                }
                return k == t.size;
            },
            core.args().wait_limit
        );
        return code == kGaveNone || coll_gave_up(core, command, code);
    }

    // Word KM_PORT_GO of this core's KM_PORT_LEFT slot (L1, the control block).
    template <typename Kernel>
    inline uint32_t team_go_word(const Kernel& core) {
        return (
            core.args().control + KM_CONTROL_PORT + KM_PORT_LEFT * KM_PORT_STRIDE +
            4 * KM_PORT_GO
        );
    }

    // The leader's release of a whole island: `marker` into every other core's go word,
    // a multicast a rectangle of `layout` (KM_ISLAND_GO), each acknowledged before the
    // next (hazards.md).
    template <typename Kernel>
    __attribute__((noinline)) bool team_cast(
        const Kernel& core,
        const km_command_t& command,
        uint32_t layout,
        uint32_t marker
    ) {
        const uint32_t go = team_go_word(core);
        const uint32_t columns = layout & 0xFFu;
        const uint32_t rows = layout >> KM_ISLAND_GO_ROWS & 0xFFu;
        const uint32_t split = layout >> KM_ISLAND_GO_SPLIT & 0xFFu;
        const uint32_t end = split != 0 ? split : columns;  // panel 0's columns
        const uint32_t base = islands_at(core.args().control).base();
        const volatile tt_l1_ptr uint32_t* table = core.control(KM_CONTROL_CORES);
        // columns x0 .. x1, rows y0 .. y1: the leader's row after it, panel 0's other
        // rows, panel 1; none holds the leader (core base, column 0 of row 0)
        const uint32_t rects[3][4] = {
            {1, end - 1, 0, 0},
            {0, end - 1, 1, rows - 1},
            {end, columns - 1, 0, rows - 1}
        };
        *l1(go) = marker;
        for (uint32_t r = 0; r < 3; r++) {
            const uint32_t x0 = rects[r][0], x1 = rects[r][1];
            const uint32_t y0 = rects[r][2], y1 = rects[r][3];
            if (x0 > x1 || y0 > y1 || x1 >= columns || y1 >= rows) {
                continue;  // empty
            }
            const uint32_t control = core.args().control;
            const uint32_t low = (
                core_entry(table, base + y0 * columns + x0, control, core.role())
            );
            const uint32_t high = (
                core_entry(table, base + y1 * columns + x1, control, core.role())
            );
            const uint32_t from = noc_index == 0 ? low
                                                 : high;  // NoC1: from the far end
            const uint32_t to = noc_index == 0 ? high : low;
            noc_async_write_multicast(
                go,
                get_noc_multicast_addr(
                    from & 0xFFFFu, from >> 16, to & 0xFFFFu, to >> 16, go
                ),
                4,
                (x1 - x0 + 1) * (y1 - y0 + 1)
            );
            const uint32_t code = core.poll_at(
                kWhereAsk,
                [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                },
                core.args().wait_limit
            );
            if (code != kGaveNone) {
                return coll_gave_up(core, command, code);
            }
        }
        return true;
    }

    // The leader lets the team go: the release's marker into each rank's go word (a
    // whole island by one multicast, KM_ISLAND_GO, else a write a rank).
    template <typename Kernel>
    inline bool team_go(const Kernel& core, const km_command_t& command, Team& t) {
        const Islands view = islands_at(core.args().control);
        const uint32_t layout = view.go();
        const uint32_t marker = team_marker(command, team_now(command).goes++);
        if (t.index != 0) {
            const volatile tt_l1_ptr uint32_t* word = l1(team_go_word(core));
            const uint32_t code = core.poll_at(
                kWhereAsk,
                [&] {
                    invalidate_l1_cache();
                    return *word == marker;
                },
                core.args().wait_limit
            );
            return code == kGaveNone || coll_gave_up(core, command, code);
        }
        if (
            (layout & KM_ISLAND_GO_ON) != 0 && t.size > 1 && t.size == view.ranks() &&
            core.core_of(t.leader) == view.base()
        ) {
            return team_cast(core, command, layout, marker);
        }
        for (uint32_t k = 1; k < t.size; k++) {
            noc_inline_dw_write(
                core.core_noc(core.core_of(t.leader + k), team_go_word(core)), marker
            );
        }
        return team_wrote(core, command);
    }

    // What km::all_reduce adds: 32-bit integers (modulo 2^32), float32, or two
    // bfloat16 a word (each added in float32, rounded to nearest even).
    enum class Sum : uint32_t { Int32 = 0, Float32 = 1, Bfloat16 = 2 };

#if defined(KM_SERVICE_PIECE)  // built for size but for the sums, its inner loop
#define KM_SUMS __attribute__((noinline, optimize("O2")))
#else
#define KM_SUMS __attribute__((noinline))
#endif

    // float32 a + b, rounded to nearest even (IEEE 754, subnormals kept), in integer
    // arithmetic: an overlay cannot call the soft-float routines the kernels hold.
    KM_SUMS inline uint32_t sum_float32(uint32_t a, uint32_t b) {
        if ((a & 0x7FFFFFFFu) < (b & 0x7FFFFFFFu)) {  // |a| >= |b|
            const uint32_t t = a;
            a = b, b = t;
        }
        uint32_t ea = a >> 23 & 0xFFu, eb = b >> 23 & 0xFFu;
        const uint32_t sign = a & 0x80000000u;
        if (ea == 0xFFu) {  // a NaN stays one (quiet); inf - inf is one
            if ((a & 0x7FFFFFu) != 0) {
                return a | 0x400000u;
            }
            return (
                eb == 0xFFu && (b & 0x7FFFFFu) != 0
                    ? b | 0x400000u
                    : eb == 0xFFu && (a ^ b) >> 31
                        ? 0x7FC00000u
                        : a
            );
        }
        // the significands with three bits below them (guard, round, sticky)
        uint32_t ma = (a & 0x7FFFFFu) | (ea != 0 ? 0x800000u : 0);
        uint32_t mb = (b & 0x7FFFFFu) | (eb != 0 ? 0x800000u : 0);
        ea = ea != 0 ? ea : 1, eb = eb != 0 ? eb : 1;
        ma <<= 3, mb <<= 3;
        const uint32_t d = ea - eb;
        if (d >= 27) {
            mb = mb != 0;
        } else if (d != 0) {
            mb = mb >> d | ((mb & ((1u << d) - 1)) != 0);
        }
        uint32_t m;
        if ((a ^ b) >> 31 == 0) {
            m = ma + mb;
            if (m >= 1u << 27) {
                m = m >> 1 | (m & 1), ea++;
            }
        } else {
            m = ma - mb;
            if (m == 0) {
                return 0;  // x - x: +0
            }
            while (m < 1u << 26 && ea > 1) {
                m <<= 1, ea--;
            }
        }
        const uint32_t low = m & 7;
        m >>= 3;
        if (low > 4 || (low == 4 && (m & 1))) {
            m++;
            if (m == 1u << 24) {
                m >>= 1, ea++;
            }
        }
        if (ea >= 0xFFu) {
            return sign | 0x7F800000u;  // infinity
        }
        return sign | (m >= 0x800000u ? ea : 0) << 23 | (m & 0x7FFFFFu);
    }

    inline uint32_t sum_bfloat16(uint32_t a, uint32_t b) {
        const uint32_t u = sum_float32(a << 16, b << 16);
        if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x7FFFFFu) != 0) {
            return (u >> 16) | 0x40u;  // a NaN stays one
        }
        return (u + 0x7FFFu + (u >> 16 & 1u)) >> 16;
    }

    inline uint32_t sum_word(Sum kind, uint32_t a, uint32_t b) {
        if (kind == Sum::Float32) {
            return sum_float32(a, b);
        }
        if (kind == Sum::Bfloat16) {
            return (
                sum_bfloat16(a & 0xFFFFu, b & 0xFFFFu) |
                sum_bfloat16(a >> 16, b >> 16) << 16
            );
        }
        return a + b;
    }

    // The NoC address of page `page` of the copy `tensor` (`bytes` a page) on this
    // island `here`.
    __attribute__((noinline)) inline uint64_t fold_page(
        uint32_t tensor, uint32_t page, uint32_t here, uint32_t bytes
    ) {
        const PageAt place = gather_place(tensor, page, here);
        return pages_dram(KM_PAGES_DRAM, place.address, bytes, place.index);
    }

    // The team's fold: page to_first + q of `to` = a_first + q of `a` + b_first + q of
    // `b`, its share of q < pages, through L1 `buffer` (`room`: two pages or more).
    template <typename Kernel>
    __attribute__((noinline)) bool team_fold(
        const Kernel& core,
        const km_command_t& command,
        const Team& t,
        Sum kind,
        uint32_t to,
        uint32_t to_first,
        uint32_t a,
        uint32_t a_first,
        uint32_t b,
        uint32_t b_first,
        uint32_t pages,
        uint32_t buffer,
        uint32_t room
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t here = view.here();
        const volatile uint32_t* entry = tensor_entry(view, to);
        const uint32_t bytes = entry != nullptr ? entry[0] : 0;
        const uint32_t step = bytes != 0 ? room / (2 * bytes) : 0;
        const uint32_t limit = core.args().wait_limit;
        // each of `a`, `b`, `to` a copy of the table with a part here, `bytes` a page,
        // the pages inside it (gather_place's address 0 is no tensor's)
        const auto held = [&](uint32_t tensor, uint32_t first) {
            const volatile uint32_t* e = tensor_entry(view, tensor);
            return (
                e != nullptr && (e[3] & 1u) != 0 && e[0] == bytes &&
                first + pages <= e[3] >> 2 && gather_place(tensor, 0, here).address != 0
            );
        };
        if (
            step == 0 || buffer % 16 != 0 || !held(to, to_first) || !held(a, a_first) ||
            !held(b, b_first)
        ) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
        const auto at = [&](uint32_t tensor, uint32_t page) {
            return fold_page(tensor, page, here, bytes);
        };
        const Partition share = partition(pages, t.index, t.size);
        for (uint32_t k = 0; k < share.len;) {
            const uint32_t n = share.len - k < step ? share.len - k : step;
            const uint32_t q = share.start + k;
            for (uint32_t i = 0; i < n; i++) {
                noc_async_read(at(a, a_first + q + i), buffer + i * bytes, bytes);
                noc_async_read(at(b, b_first + q + i), buffer + (n + i) * bytes, bytes);
            }
            uint32_t clock = wall();
            uint32_t code = core.poll_at(
                kWhereAsk,
                [] {
                    return ncrisc_noc_reads_flushed(noc_index);
                },
                limit
            );
            if (code != kGaveNone) {
                return coll_gave_up(core, command, code);
            }
            coll_count(kCsReadCycles, wall() - clock);
            clock = wall();
            invalidate_l1_cache();
            volatile tt_l1_ptr uint32_t* x = l1(buffer);
            const volatile tt_l1_ptr uint32_t* y = l1(buffer + n * bytes);
            for (uint32_t w = 0; w < n * bytes / 4; w++) {
                x[w] = sum_word(kind, x[w], y[w]);
            }
            coll_count(kCsAddCycles, wall() - clock);
            coll_count(kCsAddWords, n * bytes / 4);
            for (uint32_t i = 0; i < n; i++) {
                noc_async_write(buffer + i * bytes, at(to, to_first + q + i), bytes);
            }
            clock = wall();
            code = core.poll_at(
                kWhereAsk,
                [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                },
                limit
            );
            if (code != kGaveNone) {
                return coll_gave_up(core, command, code);
            }
            coll_count(kCsWriteCycles, wall() - clock);
            k += n;
        }
        return true;
    }

    // A collective's tree over the islands: the routes' tree of each root (tree());
    // the user's: island i's parent in 4 bits at 4 i of low, high (the root its own).
    struct Tree {
        uint32_t low;
        uint32_t high;
        bool given;
    };

    constexpr Tree tree() {
        return {0, 0, false};
    }

    constexpr Tree tree(uint32_t low, uint32_t high) {
        return {low, high, true};
    }

    inline uint32_t tree_parent(const Tree& tree, uint32_t island) {
        return (
            (island < 8 ? tree.low >> 4 * island : tree.high >> 4 * (island - 8)) & 15u
        );
    }

    // The root of a tree of the user's: its one island that is its own parent (a cycle
    // the host refuses); KM_ISLANDS_MAX: none, or more than 16 islands.
    inline uint32_t tree_root(const Islands& view, const Tree& tree) {
        const uint32_t n = view.count();
        uint32_t root = KM_ISLANDS_MAX, roots = 0;
        bool bad = n > 16;
        for (uint32_t i = 0; i < n && !bad; i++) {
            const uint32_t parent = tree_parent(tree, i);
            roots += parent == i ? 1 : 0;
            root = parent == i ? i : root;
            bad = parent >= n;
        }
        return !bad && roots == 1 ? root : KM_ISLANDS_MAX;
    }

    // In the routes' tree of `root`: this island's parent (this island at the root)
    // and its port there (`back`), from the next link toward the root.
    struct TreeUp {
        uint32_t parent;
        uint32_t back;
    };

    inline TreeUp tree_up(const Islands& view, uint32_t root) {
        const uint32_t here = view.here();
        uint32_t link = view.link(root);
        for (uint32_t port = 0; root != here && port < KM_ISLAND_PORTS_MAX; port++) {
            const uint32_t word = view.port_link(port, 0, 0);
            const uint32_t links = word >> 24;
            if (link < links) {
                return {word >> 16 & 0xFFu, view.port_link(port, 0, 1) >> 24};
            }
            link -= links;
        }
        return {here, 0};
    }

    // The island on port `port` of this one.
    inline uint32_t tree_far(const Islands& view, uint32_t port) {
        return view.port_link(port, 0, 0) >> 16 & 0xFFu;
    }

    // This island in share c's tree: the ports of its children, its parent (itself at
    // the root) and its port there; `ok` false: a user's parent not one link away.
    struct TreeAt {
        uint32_t kids;
        TreeUp up;
        bool ok;
    };

    inline TreeAt tree_at(const Islands& view, const Tree& tree, uint32_t c) {
        if (!tree.given) {
            return {view.children(c), tree_up(view, c), true};
        }
        const uint32_t here = view.here(), parent = tree_parent(tree, here);
        TreeAt at = {0, {here, 0}, parent == here};
        for (uint32_t port = 0; port < KM_ISLAND_PORTS_MAX; port++) {
            const uint32_t word = view.port_link(port, 0, 0);
            const uint32_t far = word >> 16 & 0xFFu;
            if (word >> 24 == 0) {
                continue;  // no neighbour on this port
            }
            at.kids |= (tree_parent(tree, far) == here ? 1u : 0u) << port;
            if (far == parent && parent != here) {
                at.up = {far, view.port_link(port, 0, 1) >> 24};
                at.ok = true;
            }
        }
        return at;
    }

    // The pages of share `c` of a collective on `pages` pages over `n` islands: all
    // of them at the root `root` alone (root < n), else partition(pages, c, n).
    inline Partition tree_share(uint32_t pages, uint32_t c, uint32_t n, uint32_t root) {
        if (root < n) {
            return c == root ? Partition{0, pages} : Partition{0, 0};
        }
        return partition(pages, c, n);
    }

    // The generation (KM_COLL_GEN_*, a DRAM page a core, raised by clear_collectives)
    // ties a leader to the clear: marked after a give-up, it refuses until raised.
    struct CollGen {
        uint32_t row;   // the core's generation row in L1 (0: the load made none)
        uint32_t dram;  // the generation pages' DRAM address
        uint32_t page;  // their page bytes
    };

    // After the meeting words: the pages' address and page bytes, the landing's two
    // words (land_run), then at the next KM_COLL_GEN_ALIGN bytes the row (km_abi.h).
    inline CollGen coll_gen_of(const Islands& view) {
        const uint32_t meets = view.meetings();
        if (meets == 0) {
            return {0, 0, 0};
        }
        const uint32_t at = meets + 4 * (1 + l1(meets)[0]);
        const volatile tt_l1_ptr uint32_t* words = l1(at);
        if (words[0] == 0) {
            return {0, 0, 0};
        }
        const uint32_t row = (
            (at + 4 * 4 + KM_COLL_GEN_ALIGN - 1) / KM_COLL_GEN_ALIGN * KM_COLL_GEN_ALIGN
        );
        return {row, words[0], words[1]};
    }

    // This CPU's generation, read as its collective began (an overlay part's own, as
    // team_goes_now's).
#if defined(KM_OVERLAY_PART)
    inline uint32_t& coll_gen_now() {
        static uint32_t own = 0;
        return own;
    }
#else
    inline uint32_t coll_gen_state = 0;

    inline uint32_t& coll_gen_now() {
        return coll_gen_state;
    }
#endif

    // The row from this core's DRAM page, or into it (`write`), done at return: a wait
    // the abort does not end, so a mark made after a give-up lands. Its kGave* code.
    template <typename Kernel>
    inline uint32_t coll_gen_io(const Kernel& core, const CollGen& g, bool write) {
        const Islands view = islands_at(core.args().control);
        const InterleavedAddrGen<true> pages = {
            .bank_base_address = g.dram, .page_size = g.page
        };
        const uint32_t page = core.me() - view.offset();
        if (write) {
            noc_async_write(g.row, pages.get_noc_addr(page), KM_COLL_GEN_BYTES);
        } else {
            noc_async_read(pages.get_noc_addr(page), g.row, KM_COLL_GEN_BYTES);
        }
        return core.poll_stop_at(
            kWhereAsk,
            [write] {
                return (
                    write
                        ? ncrisc_noc_nonposted_writes_flushed(noc_index)
                        : ncrisc_noc_reads_flushed(noc_index)
                );
            },
            core.args().wait_limit
        );
    }

    // The guard gave up, named: what (kColl*), the island. False.
    template <typename Kernel>
    __attribute__((noinline)) bool coll_refused(
        const Kernel& core,
        const km_command_t& command,
        uint32_t code,
        uint32_t what,
        uint32_t island
    ) {
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            code,
            kWhereColl,
            (what << 4 | 0xFu) | island << 8,
            command.sequence
        );
        return false;
    }

    // A leader's collective marks itself with its generation if it does not end; the
    // first mark keeps what it gave up in (word or 0, sequence, stage) for the host.
    template <typename Kernel>
    struct CollMark {
        const Kernel& core;
        const km_command_t& command;
        bool armed;

        ~CollMark() {
            const CollGen g = coll_gen_of(islands_at(core.args().control));
            if (armed && g.row != 0) {
                volatile tt_l1_ptr uint32_t* gen = l1(g.row);
                if (gen[KM_COLL_GEN_MARK] != coll_gen_now()) {
                    const uint32_t word = (
                        core.role() == kRoleWriter ? kStWriter : kStReader
                    );
                    const volatile tt_l1_ptr uint32_t* state = (
                        l1(core.args().control + KM_CONTROL_STATE)
                    );
                    gen[KM_COLL_GEN_GAVE] = (
                        state[word + 1] == command.sequence ? state[word] : 0
                    );
                    gen[KM_COLL_GEN_SEQUENCE] = command.sequence;
                    gen[KM_COLL_GEN_STAGE] = coll_stage();
                }
                gen[KM_COLL_GEN_MARK] = coll_gen_now();
                static_cast<void>(coll_gen_io(core, g, true));  // for its next begin
            }
        }

        bool done(bool ok) {
            armed = armed && !ok;
            return ok;
        }
    };

    // A leader begins a collective: marked and not cleared, it gives up at once; its
    // first under a generation starts its counts table at 0. False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool coll_guard(
        const Kernel& core, const km_command_t& command
    ) {
        const Islands view = islands_at(core.args().control);
        const CollGen g = coll_gen_of(view);
        coll_stage() = kCsEntry;
        if (g.row == 0) {
            return coll_refused(core, command, kGaveBadItem, kCollNone, view.here());
        }
        const uint32_t code = coll_gen_io(core, g, false);
        if (code != kGaveNone) {
            return coll_refused(core, command, code, kCollGen, view.here());
        }
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* gen = l1(g.row);
        coll_gen_now() = gen[KM_COLL_GEN_NOW];
        if (gen[KM_COLL_GEN_MARK] == coll_gen_now()) {
            return coll_refused(core, command, kGaveRefused, kCollStale, view.here());
        }
        if (gen[KM_COLL_GEN_LAST] != coll_gen_now()) {  // first under this generation
            for (uint32_t c = 0; c < view.count(); c++) {
                l1(view.counts() + 4 * c)[0] = 0;
            }
            gen[KM_COLL_GEN_MARK] = 0;
            gen[KM_COLL_GEN_LAST] = coll_gen_now();
            const uint32_t cleared = coll_gen_io(core, g, true);
            if (cleared != kGaveNone) {
                return coll_refused(core, command, cleared, kCollGen, view.here());
            }
        }
        return true;
    }

#if defined(KM_COLL_QUIET)  // a load with links whose movers call a collective
    // ENTRY's QUIET on a rank (clear_collectives): READ writes both CPUs' put words to
    // page r of a2's tensor; SETTLE resets ports as settle_pages does. kGave* code.
    template <typename Kernel>
    __attribute__((noinline)) uint32_t
    quiet_rank(const Kernel& core, const km_command_t& command) {
        const uint32_t control = core.args().control;
        const Islands view = islands_at(control);
        const uint32_t mine = view.own_words();
        if (command.a1 == KM_QUIET_READ) {
            if (mine == 0) {
                return kGaveNone;  // no own words: the host's zeros
            }
            const InterleavedAddrGen<true> to = {
                .bank_base_address = command.a2, .page_size = KM_QUIET_RANK_PAGE
            };
            const uint64_t row = to.get_noc_addr(core.me() - view.offset());
            for (uint32_t cpu = 0; cpu < 2; cpu++) {
                noc_async_write(
                    mine + cpu * KM_OWN_CPU_BYTES + KM_OWN_PUT_SENT, row + 64 * cpu, 64
                );
            }
            return core.poll_at(
                kWhereClear,
                [] {
                    return ncrisc_noc_nonposted_writes_flushed(noc_index);
                },
                core.args().wait_limit
            );
        }
        if (command.a1 != KM_QUIET_SETTLE) {
            return kGaveBadTransfer;
        }
        for (uint32_t cpu = 0; cpu < 2; cpu++) {
            volatile tt_l1_ptr uint32_t* port = (
                l1(control + KM_CONTROL_PORT + (KM_PORT_PAGES + cpu) * KM_PORT_STRIDE)
            );
            port[KM_PORT_COUNT] = 0;
            port[KM_PORT_WANT] = 0;
            port[KM_PORT_FLIGHT] = 0;
            if (mine != 0) {
                volatile tt_l1_ptr uint32_t* own = l1(mine + cpu * KM_OWN_CPU_BYTES);
                volatile tt_l1_ptr uint32_t* puts = own + KM_OWN_PUTS / 4;
                puts[KM_PORT_COUNT] = 0;
                puts[KM_PORT_WANT] = 0;
                puts[KM_PORT_FLIGHT] = 0;
            }
        }
        return kGaveNone;
    }
#endif

#if defined(KM_LINK_NO_FAR_DRAM)
    // Another island's pages land in its leader's L1 (hazards.md, far Wormhole DRAM);
    // a slot: header (1 + share | gen << 8, tensor, first, pages | sender << 16), pages
    constexpr uint32_t kLandHead = 32;
    // A slot or credit of another generation is dropped (KM_COLL_GEN_DROPS); a header
    // holds the generation's low 24 bits, a credit its whole row.
    constexpr uint32_t kLandGenBits = 0xFFFFFFu;
    constexpr uint32_t kLandStride = 32;  // a credit's bytes

    struct Landing {
        uint32_t slots;  // a port's (0: the load made no landing)
        uint32_t chunk;  // a slot's bytes after its header
        uint32_t base;   // the credits' L1 address
        CollGen gen;     // the core's generation row and its DRAM page
    };

    inline Landing landing_of(const Islands& view) {
        const CollGen g = coll_gen_of(view);
        if (g.row == 0) {
            return {0, 0, 0, g};
        }
        const uint32_t meets = view.meetings();
        const volatile tt_l1_ptr uint32_t* words = l1(meets + 4 * (1 + l1(meets)[0]));
        return {words[2], words[3], g.row + KM_COLL_GEN_BYTES, g};
    }

    template <typename Kernel>
    inline uint32_t land_role(const Kernel& core) {
        return core.role() == kRoleWriter ? 1u : 0u;
    }

    inline uint32_t land_credit(const Landing& l, uint32_t port, uint32_t s) {
        return l.base + kLandStride * (port * l.slots + s);
    }

    inline uint32_t land_staging(const Landing& l) {
        return land_credit(l, KM_ISLAND_PORTS_MAX, 0);
    }

    inline uint32_t land_slot(const Landing& l, uint32_t port, uint32_t s) {
        return land_staging(l) + (1 + port * l.slots + s) * (kLandHead + l.chunk);
    }

    // A wait of the landing given up (or a bad slot), named: what (kLand*), the port,
    // the island. False.
    template <typename Kernel>
    __attribute__((noinline)) bool land_gave_up(
        const Kernel& core,
        const km_command_t& command,
        uint32_t code,
        uint32_t what,
        uint32_t port,
        uint32_t island
    ) {
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            code,
            kWhereLand,
            (what << 4 | (port & 0xFu)) | island << 8,
            command.sequence
        );
        return false;
    }

    // This CPU's collective: its slots in flight (a bit a slot, a port each; all free
    // as it begins; an overlay part's own, as team_goes_now's).
    struct LandNow {
        uint32_t busy[KM_ISLAND_PORTS_MAX];
    };

#if defined(KM_OVERLAY_PART)
    inline LandNow& land_now() {
        static LandNow own = {};
        return own;
    }
#else
    inline LandNow land_state = {};

    inline LandNow& land_now() {
        return land_state;
    }
#endif

    inline uint32_t* land_busy() {
        return land_now().busy;
    }

    // The slots of `port` credited since in this generation: free again (their credit
    // words cleared); a credit of another generation is never taken.
    inline void land_credited(const Landing& l, uint32_t port) {
        uint32_t& busy = land_busy()[port];
        invalidate_l1_cache();
        for (uint32_t s = 0; busy != 0 && s < l.slots; s++) {
            volatile tt_l1_ptr uint32_t* credit = l1(land_credit(l, port, s));
            if ((busy >> s & 1u) != 0 && credit[0] == coll_gen_now()) {
                credit[0] = 0;
                busy &= ~(1u << s);
            }
        }
    }

    // A landed slot's pages from L1 `from` into their places in DRAM, the writes issued
    // (not flushed); out of land_serve's frame. False: a page has no place.
    __attribute__((noinline)) inline bool land_pages(
        uint32_t from,
        uint32_t target,
        uint32_t q,
        uint32_t pages,
        uint32_t bytes,
        uint32_t here
    ) {
        for (uint32_t k = 0; k < pages;) {
            const PageAt to = gather_place(target, q + k, here);
            if (to.address == 0) {
                return false;
            }
            const uint32_t run = page_run(target, q + k, pages - k, to);
            const InterleavedAddrGen<true> place = {
                .bank_base_address = to.address, .page_size = bytes
            };
            for (uint32_t m = 0; m < run; m++) {
                noc_async_write(
                    from + (k + m) * bytes, place.get_noc_addr(to.index + m), bytes
                );
            }
            k += run;
        }
        return true;
    }

    // Another generation's landing at `head` (its first word `word`): dropped, counted
    // for the host, the generation written again; out of land_serve's frame.
    template <typename Kernel>
    __attribute__((noinline)) uint32_t land_drop(
        const Kernel& core,
        const CollGen& gen,
        volatile tt_l1_ptr uint32_t* head,
        uint32_t word
    ) {
        if (head[0] == word) {  // not a new header landed meanwhile
            head[0] = 0;
        }
        l1(gen.row)[KM_COLL_GEN_DROPS] += 1;  // for the host
        return coll_gen_io(core, gen, true);
    }

    // The leader: every full slot's pages into its DRAM, the slot cleared, its sender
    // credited, the pages counted for their share. False: gave up (recorded).
    template <typename Kernel>
    __attribute__((noinline)) bool land_serve(
        const Kernel& core, const km_command_t& command
    ) {
        const Islands view = islands_at(core.args().control);
        const Landing l = landing_of(view);
        const uint32_t here = view.here(), counts = view.counts(), n = view.count();
        for (uint32_t port = 0; port < KM_ISLAND_PORTS_MAX; port++) {
            if (view.port_link(port, 0, 0) >> 24 == 0) {
                continue;  // no neighbour on this port
            }
            for (uint32_t s = 0; s < l.slots; s++) {
                const uint32_t at = land_slot(l, port, s);
                volatile tt_l1_ptr uint32_t* head = l1(at);
                invalidate_l1_cache();
                const uint32_t word = head[0];
                if (word == 0) {
                    continue;
                }
                const uint32_t from = tree_far(view, port);
                // another generation's: dropped
                if (word >> 8 != (coll_gen_now() & kLandGenBits)) {
                    const uint32_t code = land_drop(core, l.gen, head, word);
                    if (code != kGaveNone) {
                        return land_gave_up(core, command, code, kLandGen, port, from);
                    }
                    continue;
                }
                const uint32_t c = (word & 0xFFu) - 1, target = head[1], q = head[2];
                const uint32_t pages = head[3] & 0xFFFFu, sender = head[3] >> 16;
                const volatile uint32_t* entry = tensor_entry(view, target);
                const uint32_t bytes = entry != nullptr ? entry[0] : 0;
                if (c >= n || bytes == 0 || pages * bytes > l.chunk) {
                    return (
                        land_gave_up(
                            core, command, kGaveBadItem, kLandHeader, port, from
                        )
                    );
                }
                if (!land_pages(at + kLandHead, target, q, pages, bytes, here)) {
                    return (
                        land_gave_up(
                            core, command, kGaveBadItem, kLandHeader, port, from
                        )
                    );
                }
                const uint32_t code = core.poll_at(
                    kWhereAsk,
                    [] {
                        return ncrisc_noc_nonposted_writes_flushed(noc_index);
                    },
                    core.args().wait_limit
                );
                if (code != kGaveNone) {  // its pages still in the slot: kept
                    return land_gave_up(core, command, code, kLandWrite, port, from);
                }
                head[0] = 0;  // after its pages left the slot: then credit, count
                const uint32_t back = view.port_link(port, 0, 1) >> 24;
                const void* gen = reinterpret_cast<const void*>(l.gen.row);
                if (!write_l1(  // the generation, whole: a credit of this one only
                    core, command, sender, land_credit(l, back, s), gen, kLandStride
                )) {
                    return false;
                }
                noc_semaphore_inc(get_noc_addr(counts + 4 * c), pages);
                if (!coll_flushed(core, command)) {
                    return false;
                }
            }
        }
        return true;
    }

    // A free slot of `port` (waits, serving this core's landings); l.slots: gave up.
    template <typename Kernel>
    inline uint32_t land_take(
        const Kernel& core,
        const km_command_t& command,
        const Islands& view,
        const Landing& l,
        uint32_t port
    ) {
        uint32_t s = l.slots;
        bool bad = false;
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [&] {
                land_credited(l, port);
                for (uint32_t k = 0; k < l.slots && s == l.slots; k++) {
                    s = (land_busy()[port] >> k & 1u) == 0 ? k : s;
                }
                bad = s == l.slots && !land_serve(core, command);
                return s != l.slots || bad;
            },
            core.args().wait_limit
        );
        if (bad) {
            return l.slots;
        }
        if (code != kGaveNone) {
            land_gave_up(core, command, code, kLandSlot, port, tree_far(view, port));
            return l.slots;
        }
        l1(land_credit(l, port, s))[0] = 0;  // no credit of an earlier filling
        return s;
    }

    // gather_run where links may not target far DRAM: each run of pages into slots of
    // the far leader's landing (keeper: its flat rank, port KM_PORT_SLOTS + c).
    template <typename Kernel>
    __attribute__((noinline)) bool land_run(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t to,
        Gather& gather,
        uint32_t keeper,
        uint32_t into,
        uint32_t into_first
    ) {
        if (pages == 0) {
            return true;
        }
        const uint32_t target = into != 0 ? into : tensor;
        const Islands view = islands_at(core.args().control);
        const uint32_t here = view.here();
        const Landing l = landing_of(view);
        const volatile uint32_t* entry = tensor_entry(view, tensor);
        const volatile uint32_t* other = tensor_entry(view, target);
        const uint32_t rank = (keeper & ((1u << kKeeperRanksShift) - 1)) - 1;
        const uint32_t c = (keeper >> kKeeperPortShift) - KM_PORT_SLOTS;
        uint32_t port = KM_ISLAND_PORTS_MAX;
        for (uint32_t p = 0; p < KM_ISLAND_PORTS_MAX; p++) {
            const bool linked = view.port_link(p, 0, 0) >> 24 != 0;
            port = linked && tree_far(view, p) == to ? p : port;
        }
        if (
            l.slots == 0 || entry == nullptr || other == nullptr ||
            other[0] != entry[0] || entry[0] > l.chunk || keeper == ~0u ||
            port == KM_ISLAND_PORTS_MAX || c >= view.count()
        ) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
#if KM_GUARD
        if (
            !page_range_ok(core, tensor, first, pages, entry[0]) ||
            !page_range_ok(core, target, into_first, pages, entry[0])
        ) {
            return false;
        }
#endif
        const uint32_t bytes = entry[0], most = l.chunk / bytes;
        const uint32_t there = view.port_link(port, 0, 1) >> 24;  // its port to here
        const uint32_t staging = land_staging(l);
        volatile tt_l1_ptr uint32_t* head = l1(staging);
        for (uint32_t k = 0; k < pages;) {
            const uint32_t p = first + k, q = into_first + k;
            const PageAt from = gather_place(tensor, p, here);
            if (from.address == 0 || gather_place(target, q, to).address == 0) {
                return coll_gave_up(core, command, kGaveBadItem);
            }
            uint32_t run = page_run(tensor, p, pages - k, from);
            run = run < most ? run : most;
            const uint32_t s = land_take(core, command, view, l, port);
            if (s == l.slots) {
                return false;
            }
            const InterleavedAddrGen<true> place = {
                .bank_base_address = from.address, .page_size = bytes
            };
            for (uint32_t m = 0; m < run; m++) {
                noc_async_read(
                    place.get_noc_addr(from.index + m),
                    staging + kLandHead + m * bytes,
                    bytes
                );
            }
            const uint32_t code = core.poll_at(
                kWhereAsk,
                [] {
                    return ncrisc_noc_reads_flushed(noc_index);
                },
                core.args().wait_limit
            );
            if (code != kGaveNone) {
                return land_gave_up(core, command, code, kLandSlot, port, to);
            }
            const uint32_t slot_at = land_slot(l, there, s);
            const void* pages_at = reinterpret_cast<const void*>(staging + kLandHead);
            if (!write_l1(
                core, command, rank, slot_at + kLandHead, pages_at, run * bytes
            )) {
                return false;
            }
            head[0] = (c + 1) | (coll_gen_now() & kLandGenBits) << 8;
            head[1] = target, head[2] = q, head[3] = run | core.me() << 16;
            if (!write_l1(
                core,
                command,
                rank,
                slot_at,
                reinterpret_cast<const void*>(staging),
                kLandHead
            )) {
                return false;
            }
            land_busy()[port] |= 1u << s;
            gather.pages += run;
            gather.island = to;
            k += run;
        }
        return true;
    }

    // gather_wait of a tree: every slot this CPU filled credited (serving meanwhile).
    template <typename Kernel>
    inline bool land_drained(const Kernel& core, const km_command_t& command) {
        const Islands view = islands_at(core.args().control);
        const Landing l = landing_of(view);
        bool bad = false;
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [&] {
                uint32_t left = 0;
                for (uint32_t port = 0; port < KM_ISLAND_PORTS_MAX; port++) {
                    land_credited(l, port);
                    left |= land_busy()[port];
                }
                bad = left != 0 && !land_serve(core, command);
                return left == 0 || bad;
            },
            core.args().wait_limit
        );
        if (bad || code == kGaveNone) {
            return !bad;
        }
        uint32_t port = 0;  // the first port still waited on
        while (port + 1 < KM_ISLAND_PORTS_MAX && land_busy()[port] == 0) {
            port++;
        }
        return (
            land_gave_up(core, command, code, kLandCredits, port, tree_far(view, port))
        );
    }

    // A leader begins a collective (its generation read by coll_guard): its slots free;
    // a load without the landing gives up by name. False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool land_begin(
        const Kernel& core, const km_command_t& command
    ) {
        const Islands view = islands_at(core.args().control);
        const Landing l = landing_of(view);
        for (uint32_t port = 0; port < KM_ISLAND_PORTS_MAX; port++) {
            land_busy()[port] = 0;
        }
        if (l.slots == 0) {
            return (
                land_gave_up(core, command, kGaveBadItem, kLandNone, 0xFu, view.here())
            );
        }
        return true;
    }
#endif

    // The leader waits (bounded) until word `c` of its counts table counted `pages`
    // pages, then takes them off. False: gave up.
    template <typename Kernel>
    inline bool tree_counted(
        const Kernel& core, const km_command_t& command, uint32_t c, uint32_t pages
    ) {
        const uint32_t counts = islands_at(core.args().control).counts();
        if (counts == 0) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
#if defined(KM_LINK_NO_FAR_DRAM)
        if (pages == 0) {
            return true;
        }
        volatile tt_l1_ptr uint32_t* word = l1(counts + 4 * c);
        bool bad = false;
        const uint32_t code = core.poll_at(
            kWhereAsk,
            [&] {
                invalidate_l1_cache();
                if (static_cast<int32_t>(*word - pages) >= 0) {
                    return true;
                }
                bad = !land_serve(core, command);  // the counts come from its landings
                return bad;
            },
            core.args().wait_limit
        );
        if (bad) {
            return false;
        }
        if (code != kGaveNone) {
            return land_gave_up(core, command, code, kLandShare, 0xFu, c);
        }
        noc_semaphore_inc(get_noc_addr(counts + 4 * c), 0u - pages);
        return coll_flushed(core, command);
#else
        return pages == 0 || taken_off(core, command, l1(counts + 4 * c), pages);
#endif
    }

    // The leader's down sweep: each share, nearest root first, from its parent (counted
    // in its counts table) on to its children in its root's tree, DRAM to DRAM.
    template <typename Kernel>
    __attribute__((noinline)) bool tree_down(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t root,
        const Tree& tree,
        Gather& posted
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t n = view.count(), here = view.here();
        uint32_t done = 0;
        for (uint32_t h = 0; done < n && h < n; h++) {  // a hop is below the count
            for (uint32_t c = 0; c < n; c++) {
                if (view.hops(c) != h) {
                    continue;
                }
                done++;
                const Partition part = tree_share(pages, c, n, root);
                if (part.len == 0) {
                    continue;
                }
                const TreeAt at = tree_at(view, tree, c);
                if (!at.ok) {
                    return coll_gave_up(core, command, kGaveBadItem);
                }
                if (c != here && !tree_counted(core, command, c, part.len)) {
                    return false;
                }
                for (uint32_t kids = at.kids, port = 0; kids != 0; port++) {
                    if ((kids >> port & 1u) == 0) {
                        continue;
                    }
                    kids &= ~(1u << port);
                    const uint32_t to = tree_far(view, port);
#if defined(KM_LINK_NO_FAR_DRAM)
                    if (!land_run(
#else
                        if (!gather_run(
#endif
                            core,
                            command,
                            tensor,
                            first + part.start,
                            part.len,
                            to,
                            posted,
                            keeper(
                                view.entry_first(to) + team_leader(view, command, to),
                                KM_PORT_SLOTS + c
                            ),
                            0,
                            first + part.start
                        )) {
                            return false;
                        }
                    }
                    }
        }
        if (done < n) {  // an island past every hop: a broken island table
            return coll_gave_up(core, command, kGaveBadItem);
        }
        return true;
    }

    // The team's up sweep, each share farthest root first: its children's partials (in
    // scratch at port x pages) added into the copy, then put into its parent's scratch.
    template <typename Kernel>
    __attribute__((noinline)) bool tree_reduce(
        const Kernel& core,
        const km_command_t& command,
        Team& t,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t scratch,
        Sum kind,
        uint32_t buffer,
        uint32_t room,
        uint32_t root,
        const Tree& tree,
        Gather& posted
    ) {
        const Islands view = islands_at(core.args().control);
        const uint32_t n = view.count(), here = view.here();
        const bool lead = t.index == 0;
        uint32_t deepest = 0;
        for (uint32_t c = 0; c < n; c++) {
            deepest = view.hops(c) > deepest ? view.hops(c) : deepest;
        }
        for (uint32_t h = deepest + 1; h-- > 0;) {
            for (uint32_t c = 0; c < n; c++) {
                const Partition part = tree_share(pages, c, n, root);
                if (view.hops(c) != h || part.len == 0) {
                    continue;
                }
                const TreeAt at = tree_at(view, tree, c);
                const uint32_t kids = at.kids;
                if (!at.ok) {
                    return coll_gave_up(core, command, kGaveBadItem);
                }
                if (kids != 0) {
                    const uint32_t partials = popcount(kids) * part.len;
                    if (
                        (lead && !tree_counted(core, command, c, partials)) ||
                        !team_go(core, command, t)
                    ) {
                        return false;
                    }
                    for (uint32_t port = 0; port < KM_ISLAND_PORTS_MAX; port++) {
                        if (
                            (kids >> port & 1u) != 0 &&
                            !team_fold(
                                core,
                                command,
                                t,
                                kind,
                                tensor,
                                first + part.start,
                                tensor,
                                first + part.start,
                                scratch,
                                port * pages + part.start,
                                part.len,
                                buffer,
                                room
                            )
                        ) {
                            return false;
                        }
                    }
                    if (!team_meet(core, command, t)) {
                        return false;
                    }
                }
                if (c == here || !lead) {
                    continue;
                }
                const TreeUp up = at.up;
#if defined(KM_LINK_NO_FAR_DRAM)
                if (!land_run(
#else
                    if (!gather_run(
#endif
                        core,
                        command,
                        tensor,
                        first + part.start,
                        part.len,
                        up.parent,
                        posted,
                        keeper(
                            view.entry_first(up.parent) +
                                team_leader(view, command, up.parent),
                            KM_PORT_SLOTS + c
                        ),
                        scratch,
                        up.back * pages + part.start
                    )) {
                        return false;
                    }
                }
                }
        return true;
    }

    // The leader's posts confirmed, then the team let go. False: gave up.
    template <typename Kernel>
    inline bool tree_end(
        const Kernel& core, const km_command_t& command, Team& t, Gather& posted
    ) {
        if (t.index == 0) {
            coll_stamp(kCsArrived);
#if defined(KM_LINK_NO_FAR_DRAM)
            static_cast<void>(posted);
            if (!land_drained(core, command)) {
#else
            if (!gather_wait(core, command, posted)) {
#endif
                return false;
            }
            coll_stamp(kCsConfirmed);
        }

        if (!team_go(core, command, t)) {
            return false;
        }
        coll_stamp(kCsReleased);
        coll_stamps_out(core);
        return true;
    }

    // All-gather of pages first .. + pages - 1 of the copy `tensor`, island c's share
    // partition(pages, c, islands), each down its island's tree: every copy all of it.
    template <typename Kernel>
    __attribute__((noinline)) bool all_gather(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        Tree tree = km::tree()
    ) {
#if defined(KM_ISLAND_NEAR)
        static_cast<void>(tree);
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | kNearNoIsland << 8,
            command.sequence
        );
        return false;  // built without the far paths (the load refuses the call)
#elif defined(KM_TENSOR_TABLE)
        const Islands view = islands_at(core.args().control);
        if (view.count() < 2) {
            return true;
        }
        if (tree.given) {  // each share from its own island: the routes' trees
            core.gave_up(
                core.role() == kRoleWriter ? kStWriter : kStReader,
                kGaveBadItem,
                kWhereGatherTree,
                slot(command),
                command.sequence
            );
            return false;
        }
        coll_begin();
        Team t = team_of(view, command, core.me());
        Gather posted = {};
        CollMark<Kernel> marked = {core, command, t.index == 0};
        if (t.index == 0 && !coll_guard(core, command)) {
            return false;
        }
#if defined(KM_LINK_NO_FAR_DRAM)
        if (t.index == 0 && !land_begin(core, command)) {
            return false;
        }
#endif
        if (!team_meet(core, command, t)) {
            return false;
        }
        coll_stamp(kCsMet);
        if (
            t.index == 0 &&
            !tree_down(core, command, tensor, first, pages, view.count(), tree, posted)
        ) {
            return false;
        }
        return marked.done(tree_end(core, command, t, posted));
#else
    static_cast<void>(core), static_cast<void>(command), static_cast<void>(tensor);
    static_cast<void>(first), static_cast<void>(pages), static_cast<void>(tree);
    return true;  // one island: it holds the whole tensor
#endif
    }

    // The tree reduces of km::all_reduce (root: islands) and km::reduce_to, then (down)
    // the sums down the same trees. False: gave up.
    template <typename Kernel>
    __attribute__((noinline)) bool tree_collective(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t scratch,
        Sum kind,
        uint32_t buffer,
        uint32_t room,
        uint32_t root,
        bool down,
        Tree tree
    ) {
        const Islands view = islands_at(core.args().control);
        if (tree.given) {  // a user's tree: every page up (and down) it, from its root
            const uint32_t at = tree_root(view, tree);
            if (at >= view.count() || (root < view.count() && root != at)) {
                return coll_gave_up(core, command, kGaveBadItem);
            }
            root = at;
        }
        coll_begin();
        Team t = team_of(view, command, core.me());
        Gather posted = {};
        CollMark<Kernel> marked = {core, command, t.index == 0};
        if (t.index == 0 && !coll_guard(core, command)) {
            return false;
        }
#if defined(KM_LINK_NO_FAR_DRAM)
        if (t.index == 0 && !land_begin(core, command)) {
            return false;
        }
#endif
        if (!team_meet(core, command, t)) {
            return false;
        }
        coll_stamp(kCsMet);
        if (!tree_reduce(
            core,
            command,
            t,
            tensor,
            first,
            pages,
            scratch,
            kind,
            buffer,
            room,
            root,
            tree,
            posted
        ) ||
            (
                down && t.index == 0 &&
                !tree_down(core, command, tensor, first, pages, root, tree, posted)
            )) {
            return false;
        }
        return marked.done(tree_end(core, command, t, posted));
    }

    // All-reduce of pages first .. + pages - 1 of the copy `tensor` (`kind`): share c
    // summed up island c's tree, then down it; `scratch` ports x pages, `buffer` L1.
    template <typename Kernel>
    __attribute__((noinline)) bool all_reduce(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t scratch,
        Sum kind,
        uint32_t buffer,
        uint32_t room,
        Tree tree = km::tree()
    ) {
#if defined(KM_ISLAND_NEAR)
        static_cast<void>(tree);
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | kNearNoIsland << 8,
            command.sequence
        );
        return false;  // built without the far paths (the load refuses the call)
#elif defined(KM_TENSOR_TABLE)
        const uint32_t n = islands_at(core.args().control).count();
        return (
            n < 2 ||
            tree_collective(
                core,
                command,
                tensor,
                first,
                pages,
                scratch,
                kind,
                buffer,
                room,
                n,
                true,
                tree
            )
        );
#else
    static_cast<void>(core), static_cast<void>(command), static_cast<void>(tensor);
    static_cast<void>(first), static_cast<void>(pages), static_cast<void>(scratch);
    static_cast<void>(kind), static_cast<void>(buffer), static_cast<void>(room);
    static_cast<void>(tree);
    return true;  // one island: its partial is the sum
#endif
    }

    // Reduce of the copies' pages first .. + pages - 1 into island `root`'s copy, up
    // its tree (the other copies are left partial); `scratch` ports x pages.
    template <typename Kernel>
    __attribute__((noinline)) bool reduce_to(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t scratch,
        Sum kind,
        uint32_t buffer,
        uint32_t room,
        uint32_t root,
        Tree tree = km::tree()
    ) {
#if defined(KM_ISLAND_NEAR)
        static_cast<void>(tree);
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | kNearNoIsland << 8,
            command.sequence
        );
        return false;  // built without the far paths (the load refuses the call)
#elif defined(KM_TENSOR_TABLE)
        const Islands view = islands_at(core.args().control);
        if (view.count() < 2) {
            return true;
        }
        if (root >= view.count()) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
        return (
            tree_collective(
                core,
                command,
                tensor,
                first,
                pages,
                scratch,
                kind,
                buffer,
                room,
                root,
                false,
                tree
            )
        );
#else
    static_cast<void>(core), static_cast<void>(command), static_cast<void>(tensor);
    static_cast<void>(first), static_cast<void>(pages), static_cast<void>(scratch);
    static_cast<void>(kind), static_cast<void>(buffer), static_cast<void>(room);
    static_cast<void>(root), static_cast<void>(tree);
    return true;  // one island: its copy is the sum
#endif
    }

    // Broadcast of island `root`'s copy's pages first .. + pages - 1 into every other
    // island's copy, down its tree.
    template <typename Kernel>
    __attribute__((noinline)) bool broadcast_from(
        const Kernel& core,
        const km_command_t& command,
        uint32_t tensor,
        uint32_t first,
        uint32_t pages,
        uint32_t root,
        Tree tree = km::tree()
    ) {
#if defined(KM_ISLAND_NEAR)
        static_cast<void>(tree);
        core.gave_up(
            core.role() == kRoleWriter ? kStWriter : kStReader,
            kGaveRefused,
            kWhereNear,
            slot(command) | kNearNoIsland << 8,
            command.sequence
        );
        return false;  // built without the far paths (the load refuses the call)
#elif defined(KM_TENSOR_TABLE)
        const Islands view = islands_at(core.args().control);
        if (view.count() < 2) {
            return true;
        }
        if (root >= view.count() || (tree.given && tree_root(view, tree) != root)) {
            return coll_gave_up(core, command, kGaveBadItem);
        }
        coll_begin();
        Team t = team_of(view, command, core.me());
        Gather posted = {};
        CollMark<Kernel> marked = {core, command, t.index == 0};
        if (t.index == 0 && !coll_guard(core, command)) {
            return false;
        }
#if defined(KM_LINK_NO_FAR_DRAM)
        if (t.index == 0 && !land_begin(core, command)) {
            return false;
        }
#endif
        if (!team_meet(core, command, t)) {
            return false;
        }
        coll_stamp(kCsMet);
        if (
            t.index == 0 &&
            !tree_down(core, command, tensor, first, pages, root, tree, posted)
        ) {
            return false;
        }
        return marked.done(tree_end(core, command, t, posted));
#else
    static_cast<void>(core), static_cast<void>(command), static_cast<void>(tensor);
    static_cast<void>(first), static_cast<void>(pages), static_cast<void>(root);
    static_cast<void>(tree);
    return true;  // one island: its copy is the root's
#endif
    }

}  // namespace km
