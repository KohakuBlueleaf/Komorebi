// Messages between two cards on the simulated grid: two islands with a dispatcher each,
// a link core on each whose two CPUs serve a link apiece, the runtime's own kernels.
#include <stdint.h>

#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "checks.hpp"
#include "forward.h"
#include "komorebi/device/core/km_core.hpp"
#include "komorebi/device/messages/km_blocks.hpp"

void kmsim_links_reader_main();
void kmsim_links_writer_main();
void kmsim_link_core_reader_main();
void kmsim_link_core_writer_main();
void kmsim_link_core_unpack_main();
void kmsim_link_core_math_main();
void kmsim_link_core_pack_main();
void kmsim_forward_unpack_main();
void kmsim_forward_math_main();
void kmsim_forward_pack_main();

using namespace kmsim;
using namespace scen;

namespace {

    constexpr uint32_t kQueue = 0x200000;  // DRAM: the queues
    constexpr uint32_t kArea = 0xE200;  // image: a rank's slots; a link core's regions
    constexpr uint32_t kResults = 0x1F000;            // image: the example's results
    constexpr uint32_t kIslandRanks = 4;              // message ranks an island
    constexpr uint32_t kReserved = kIslandRanks + 1;  // and its counter tile
    constexpr uint32_t kEach = kReserved + 1;         // and its link core
    constexpr uint32_t kRow = 3;                      // cores a grid row
    constexpr uint32_t kLinks = 2;

    struct Over {
        uint32_t runs = 1;
        uint32_t messages = 1;
        uint32_t forwards = 1;
        int32_t one_core = -1, stall = -1;
    };

    // Message rank `rank`'s core of the grid.
    uint32_t core_of(uint32_t rank) {
        return rank / kIslandRanks * kEach + rank % kIslandRanks;
    }

    uint32_t tile(uint32_t core) {
        return (core % kRow + 1) | (core / kRow + 1) << 16;
    }

    void put(uint8_t* image, uint32_t at, uint32_t word) {
        std::memcpy(image + at, &word, 4);
    }

    // What the host writes before a load: the island table, a link CPU's far places.
    void image_of(uint32_t core, uint8_t* image) {
        const uint32_t here = core / kEach, far = 1 - here;
        const uint32_t area = kControlOff + KM_CONTROL_ISLANDS;
        const uint32_t table = 0x1F800;
        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(image));
        put(image, area + 4 * KM_ISLAND_HERE, here);
        put(image, area + 4 * KM_ISLAND_COUNT, 2);
        put(image, area + 4 * KM_ISLAND_FIRST, here * kReserved);
        put(image, area + 4 * KM_ISLAND_RANKS, kReserved);
        put(image, area + 4 * KM_ISLAND_BASE, here * kEach);
        put(image, area + 4 * KM_ISLAND_PACKET, 4096);
        put(image, area + 4 * KM_ISLAND_TABLE, base + table);
        for (uint32_t island = 0; island < 2; island++) {
            const uint32_t at = table + island * KM_ISLAND_ENTRY_BYTES;
            put(image, at, island * kReserved | kReserved << 16);
            put(
                image,
                at + 4,
                (island == here ? KM_ISLAND_NO_LINK : 0u) |
                    (island == here ? 0u : 1u << 8 | 1u << 16) | island * kEach << 24
            );
        }
        if (core % kEach != kReserved) {
            return;
        }
        const uint32_t stride = km::link_region_bytes(kIslandRanks / kLinks);
        for (uint32_t link = 0; link < kLinks; link++) {
            const uint32_t region = kArea + link * stride;
            put(image, region + km::kLinkPeer, tile(far * kEach + kReserved));
            for (uint32_t r = 0; r < kIslandRanks / kLinks; r++) {
                put(
                    image,
                    region + km::kLinkFar + 4 * r,
                    tile(far * kEach + link + r * kLinks)
                );
            }
        }
    }

    // Two islands of the forward example; before each RUN the link cores' command.
    Config over_links(const Over& h) {
        Config cfg;
        cfg.cores = 2 * kEach;
        cfg.islands = 2;
        cfg.links = 1;
        cfg.row = kRow;
        cfg.idle_limit = 0;
        cfg.wait_limit = 256;
        cfg.deadline = 4000000;
        cfg.timeout = 1ull << 27;
        cfg.messages_handler = kHandlerForward;
        cfg.kernels[kReader] = kmsim_links_reader_main;
        cfg.kernels[kWriter] = kmsim_links_writer_main;
        cfg.kernels[kUnpack] = kmsim_forward_unpack_main;
        cfg.kernels[kMath] = kmsim_forward_math_main;
        cfg.kernels[kPack] = kmsim_forward_pack_main;
        cfg.link_kernels[kReader] = kmsim_link_core_reader_main;
        cfg.link_kernels[kWriter] = kmsim_link_core_writer_main;
        cfg.link_kernels[kUnpack] = kmsim_link_core_unpack_main;
        cfg.link_kernels[kMath] = kmsim_link_core_math_main;
        cfg.link_kernels[kPack] = kmsim_link_core_pack_main;
        cfg.cbs = {
            {km::kCbMessagesIn, 0xC000, km::kMessagesLines + 32 * 64, 2},
            {km::kCbMessagesOut, 0xD200, 64, 64},
        };
        cfg.slots = kArea;
        cfg.slots_end = kResults;
        cfg.image = image_of;
        cfg.program_args = [](
            uint32_t core, std::vector<uint32_t>& rw, std::vector<uint32_t>& c
        ) {
            const uint32_t base = rw[0] - kControlOff;
            const uint32_t lines = rw[4] - kDispAck + kDispLines;
            rw.insert(
                rw.end(),
                {kHandlerForward, kQueue, 256, 64, lines, 2000, base + kArea, 1}
            );
            rw.insert(rw.end(), km::kMessagesArgs - 8, 0u);
            // km::BlocksArgs: link core 0, its regions, the links
            rw.insert(
                rw.end(),
                {
                    core / kEach * kEach + kReserved,
                    base + kArea,
                    km::link_region_bytes(kIslandRanks / kLinks),
                    kLinks
                }
            );
            c.insert(c.end(), {64, 256, 1, 0, 0, base + kResults});
        };
        Job serve;
        serve.handler = kHandlerServe;
        serve.first = KM_GROUP_LINK_BASE;
        serve.count = 1;
        serve.a[0] = 2 * kReserved << 16;  // the RUN's group word
        Job run;
        run.handler = kHandlerForward;
        run.first = 0;
        run.count = 2 * kReserved;
        run.flags = KM_FLAG_EXCLUSIVE;
        run.a[0] = h.messages;
        run.a[1] = h.forwards;
        run.a[2] = h.one_core >= 0 ? kModeOneCore : kModeRandom;
        run.a[3] = h.one_core >= 0 ? h.one_core : 0;
        run.a[4] = h.stall + 1;
        for (uint32_t k = 0; k < h.runs; k++) {
            cfg.jobs.push_back(serve);
            cfg.jobs.push_back(run);
        }
        return cfg;
    }

    uint32_t result(const Sim& s, uint32_t rank, uint32_t word) {
        return s.word(core_of(rank), kResults - kControlOff + 4 * word);
    }

    // Every command of both islands done, no kernel left behind, and the last run's
    // messages consumed, and its lines crossed, as the replay says.
    void exact(const Sim& s, const Over& h, Check& c) {
        c.expect(s.all_returned, "every kernel returned");
        c.expect(s.violations.empty(), "no stub contract or landing violation");
        c.expect(!s.timed_out, "no deadline passed and no core gave up");
        for (uint32_t core = 0; core < s.cfg.cores; core++) {
            const uint32_t gave = KM_CONTROL_MESSAGES + KM_MESSAGES_GAVE;
            c.expect(
                s.word(core, gave) == 0,
                fmt(
                    "core %u gave up at %u (%u)",
                    core,
                    s.word(core, gave),
                    s.word(core, gave + 12)
                )
            );
        }
        for (const auto* jobs : {&s.jobs, &s.far_jobs}) {
            uint32_t done = 0;
            for (const JobResult& job : *jobs) {
                done += job.status == kDone;
            }
            c.expect(
                done == 3 * h.runs, fmt("%u commands done of %u", done, 3 * h.runs)
            );
        }
        c.expect(s.exit_job.status == kDone, "island 0 left");
        c.expect(s.far_exit_job.status == kDone, "island 1 left");
        constexpr uint32_t kRanks = 2 * kIslandRanks;
        uint32_t consumed[kRanks] = {}, visits[kRanks] = {}, crossed = 0, seen = 0;
        for (uint32_t m = 0; m < kRanks; m++) {
            const km::Partition part = km::partition(h.messages, m, kRanks);
            for (uint32_t id = part.start; id < part.start + part.len; id++) {
                uint32_t state = forward_seed(id), at = m;
                for (uint32_t k = 0; k <= h.forwards; k++) {
                    visits[at]++;
                    state = forward_next(state);
                    if (k < h.forwards) {
                        const uint32_t to = (
                            h.one_core >= 0 ? h.one_core : state % kRanks
                        );
                        crossed += to / kIslandRanks != at / kIslandRanks;
                        at = to;
                    }
                }
                consumed[at]++;
            }
        }
        for (uint32_t m = 0; m < kRanks; m++) {
            c.expect(
                result(s, m, kResConsumed) == consumed[m] &&
                    result(s, m, kResVisits) == visits[m],
                fmt(
                    "rank %u: %u visits, the replay %u",
                    m,
                    result(s, m, kResVisits),
                    visits[m]
                )
            );
            seen += s.word(core_of(m), KM_CONTROL_MESSAGES + KM_MESSAGES_SENT + 4);
        }
        c.expect(
            seen == crossed, fmt("%u lines crossed, the replay %u", seen, crossed)
        );
    }

    void play(Outcome& o, const Over& h, Config cfg) {
        Sim s(std::move(cfg));
        s.run();
        exact(s, h, o.check);
        finish(s, o);
    }

    // Random targets over both links, a run right after a run, uneven delivery.
    void links_runs(Outcome& o) {
        Over h;
        h.runs = 4;
        h.messages = 40;
        h.forwards = 6;
        Config cfg = over_links(h);
        std::mt19937 rng(11);
        cfg.delay = [&](const Chunk&) -> int64_t {
            return 32 + static_cast<int64_t>(rng() % 700);
        };
        play(o, h, std::move(cfg));
    }

    // One message a run, whose last hop crosses, many runs in a row.
    void links_last_crosses(Outcome& o) {
        Over h;
        h.runs = 12;
        h.one_core = 2 * kIslandRanks - 1;
        play(o, h, over_links(h));
    }

    // Runs in which nothing crosses: the links' services begin and end all the same.
    void links_nothing_crosses(Outcome& o) {
        Over h;
        h.runs = 5;
        h.messages = 16;
        h.forwards = 0;
        play(o, h, over_links(h));
    }

    // As a run's end command leaves, one CPU of a link core sleeps: the other sees the
    // end long before it, and the next run is there when it wakes.
    void sleeps_at_end(Outcome& o, Role role) {
        Over h;
        h.runs = 3;
        h.messages = 24;
        h.forwards = 3;
        Config cfg = over_links(h);
        Sim* sim = nullptr;
        cfg.on_command = [&](uint32_t island, uint32_t handler) {
            if (handler == KM_HANDLER_MESSAGES_END) {
                sim->freeze(island * kEach + kReserved, role, 60000);
            }
        };
        Sim s(std::move(cfg));
        sim = &s;
        s.run();
        exact(s, h, o.check);
        finish(s, o);
    }

    void links_reader_ends_first(Outcome& o) {
        sleeps_at_end(o, kWriter);
    }

    void links_writer_ends_first(Outcome& o) {
        sleeps_at_end(o, kReader);
    }

    // One CPU of a link core comes to a run when its ranks have long done its work.
    void links_one_begins_late(Outcome& o) {
        Over h;
        h.runs = 3;
        Config cfg = over_links(h);
        Sim* sim = nullptr;
        cfg.on_command = [&](uint32_t island, uint32_t handler) {
            if (handler == kHandlerServe) {
                sim->freeze(island * kEach + kReserved, kWriter, 60000);
            }
        };
        Sim s(std::move(cfg));
        sim = &s;
        s.run();
        exact(s, h, o.check);
        finish(s, o);
    }

    // A rank that never leaves its body: the grid is stopped by the flag, and the link
    // cores' CPUs, in their service, return as every other kernel.
    void links_stop(Outcome& o) {
        Over h;
        h.messages = 16;
        h.forwards = 4;
        h.stall = 1;
        Config cfg = over_links(h);
        cfg.deadline = 400000;
        Sim s(std::move(cfg));
        s.run();
        o.check.expect(s.timed_out, "the grid was stopped");
        o.check.expect(s.all_returned, "every kernel returned at the stop flag");
        finish(s, o);
    }

}  // namespace

namespace scen {

    const std::vector<Case>& links_cases() {
        static const std::vector<Case> cases = {
            {"links_runs", links_runs},
            {"links_last_crosses", links_last_crosses},
            {"links_nothing_crosses", links_nothing_crosses},
            {"links_reader_ends_first", links_reader_ends_first},
            {"links_writer_ends_first", links_writer_ends_first},
            {"links_one_begins_late", links_one_begins_late},
            {"links_stop", links_stop},
        };
        return cases;
    }

}  // namespace scen
