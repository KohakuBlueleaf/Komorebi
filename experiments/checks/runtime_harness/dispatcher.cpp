// The dispatcher model and the grid's set-up: commands submitted as the dispatcher
// does, MAP inputs prepared and outputs checked, every core's buffers and arguments.
#include <stdint.h>

#include <cstring>

#include "sim_impl.hpp"

namespace kmsim {

    void Sim::Impl::prepare_map(Job& job, uint32_t k, uint32_t j) {
        const uint32_t tiles = job.a[1];
        job.a[0] = kDramIn + j * kInTiles * kTileBytes;
        job.a[2] = kDramOut + j * kOutPages * kTileBytes;
        job.a[3] = 0;
        for (uint32_t i = 0; i < tiles && i < kInTiles; i++) {
            uint16_t* t = (
                reinterpret_cast<uint16_t*>(dram.data() + job.a[0] + i * kTileBytes)
            );
            for (uint32_t e = 0; e < kTileBytes / 2; e++) {
                t[e] = to_bf16(input_value(k, i, e));
            }
        }
        std::memset(dram.data() + job.a[2], 0xFF, kOutPages * kTileBytes);
    }

    uint32_t Sim::Impl::check_map(const Job& job, uint32_t k) {
        uint32_t bad = 0;
        for (uint32_t m = 0; m < job.count && m < kOutPages; m++) {
            const km::Partition s = km::partition(job.a[1], m, job.count);
            const uint16_t* t = (
                reinterpret_cast<const uint16_t*>(
                    dram.data() + job.a[2] + (job.a[3] + m) * kTileBytes
                )
            );
            for (uint32_t e = 0; e < kTileBytes / 2; e++) {
                float want = 0;
                for (uint32_t i = s.start; i < s.start + s.len; i++) {
                    want += input_value(k, i, e);
                }
                bad += from_bf16(t[e]) != want;
            }
        }
        return bad;
    }

    uint32_t Sim::Impl::submit(const Job& job, int32_t k, uint32_t j) {
        const uint32_t s = next_sequence();
        uint32_t w[16] = {};
        w[0] = w[4] = w[8] = w[12] = s;
        w[1] = (
            km::make_hdr(job.handler, job.flags, job.hdr_slot >= 0 ? job.hdr_slot : j)
        );
        w[2] = km::make_group(job.first, job.count);
        const uint32_t at[10] = {3, 5, 6, 7, 9, 10, 11, 13, 14, 15};
        for (uint32_t i = 0; i < 10; i++) {
            w[at[i]] = job.a[i];
        }
        const Island& island = mine();
        for (uint32_t c = island.first; c < island.first + island.count; c++) {
            send(
                self->core,
                self,
                c,
                kControlOff + KM_CONTROL_RING + j * 64,
                reinterpret_cast<const uint8_t*>(w),
                64,
                k,
                0,
                s
            );
        }
        if (cfg.on_command) {
            cfg.on_command(self->core - n, job.handler);
        }
        if (cfg.on_submit && k >= 0) {
            cfg.on_submit(static_cast<uint32_t>(k), s, j);
        }
        return s;
    }

    // The dispatcher's give-up at a deadline: an inspect of the group (each core's live
    // words), then the abort word of the slot set to the sequence on every core of it.
    void Sim::Impl::give_up(const Job& job, JobResult& r, uint32_t j) {
        r.live.clear();
        for (uint32_t c = job.first; c < job.first + job.count && c < n; c++) {
            std::vector<uint32_t> words(KM_LIVE_READ / 4);
            std::memcpy(
                words.data(), cores[c].mem + kControlOff + KM_CONTROL_LIVE, KM_LIVE_READ
            );
            r.live.push_back(std::move(words));
        }
        for (uint32_t c = job.first; c < job.first + job.count && c < n; c++) {
            send(
                self->core,
                self,
                c,
                kControlOff + KM_CONTROL_ABORT + 4 * j,
                reinterpret_cast<const uint8_t*>(&r.sequence),
                4,
                -1,
                3,
                0
            );
        }
    }

    // Whether no kernel of the group still runs `sequence` (its live sequence words).
    bool Sim::Impl::left(const Job& job, uint32_t sequence) const {
        for (uint32_t c = job.first; c < job.first + job.count && c < n; c++) {
            for (uint32_t role = 0; role < km::kRoles; role++) {
                uint32_t word = 0;
                std::memcpy(
                    &word,
                    cores[c].mem + kControlOff + KM_CONTROL_LIVE +
                        4 * (km::kLvSequence + role),
                    4
                );
                if (word == sequence) {
                    return false;
                }
            }
        }
        return true;
    }

    bool Sim::Impl::booting() {
        const uint64_t t0 = clock;
        const uint32_t groups = (mine().count + cfg.row - 1) / cfg.row;
        for (;;) {
            bool ok = disp_word(kDispMailbox) == 1;
            for (uint32_t g = 0; g < groups; g++) {
                ok = ok && disp_word(kDispReady + g * 16) == KM_READY;
            }
            if (ok) {
                return true;
            }
            if (clock - t0 > cfg.deadline || abort) {
                return false;
            }
            yield();
        }
    }

    bool Sim::Impl::held(
        const std::vector<Job>& jobs, size_t k, const int32_t* busy, uint32_t d
    ) {
        if ((jobs[k].flags & KM_FLAG_EXCLUSIVE) == 0) {
            return false;
        }
        const uint32_t group = km::make_group(jobs[k].first, jobs[k].count);
        for (uint32_t j = 0; j < d; j++) {
            if (
                busy[j] >= 0 &&
                km::groups_overlap(
                    group, km::make_group(jobs[busy[j]].first, jobs[busy[j]].count)
                )
            ) {
                return true;
            }
        }
        return false;
    }

    void Sim::Impl::dispatcher() {
        if (!cfg.dispatch) {
            return;
        }
        if (!booting()) {
            stop_all();
            sim.timed_out = true;
            return;
        }
        sim.booted = ++booted == cfg.islands;
        std::vector<Job> jobs = first_jobs;
        std::vector<JobResult>& results = *mine().jobs;
        results.assign(jobs.size(), JobResult{});
        int32_t busy[KM_RING_SLOTS];
        for (auto& b : busy) {
            b = -1;
        }
        const uint32_t depth = cfg.depth == 0 || cfg.depth > 16 ? 16 : cfg.depth;
        uint32_t given[KM_RING_SLOTS] = {};    // the sequence given up in a slot, or 0
        uint64_t leaving[KM_RING_SLOTS] = {};  // after an abort: the end of its grace
        size_t next = 0, done = 0;
        while (done < jobs.size()) {
            if (abort) {
                return;
            }
            if (cfg.islands > 1 && sim.timed_out) {  // the host stops both cards
                stop_all();
                return;
            }
            for (uint32_t j = 0; j < depth; j++) {
                if (busy[j] < 0) {
                    continue;
                }
                JobResult& r = results[busy[j]];
                if (given[j] != 0 && disp_word(kDispAck + j * 16) == KM_ACK(given[j])) {
                    sim.late_acks++;
                    given[j] = 0;
                }
                if (disp_word(kDispAck + j * 16) == KM_ACK(r.sequence)) {
                    r.acked = clock;
                    r.result = disp_word(kDispAck + j * 16 + 4);
                    r.status = kDone;
                    if (jobs[busy[j]].map) {
                        r.data_bad = check_map(jobs[busy[j]], busy[j]);
                    }
                    busy[j] = -1;
                    done++;
                } else if (leaving[j] != 0 && left(jobs[busy[j]], r.sequence)) {
                    r.status = kGivenUp;  // every core left it: the slot is free
                    given[j] = r.sequence;
                    leaving[j] = 0;
                    busy[j] = -1;
                    done++;
                } else if (leaving[j] != 0 && clock > leaving[j]) {
                    r.status = kTimedOut;  // a core still runs it: the run ends
                    sim.timed_out = true;
                    stop_all();
                    return;
                } else if (leaving[j] != 0) {
                    continue;
                } else if (clock - r.submitted > cfg.deadline && cfg.give_up) {
                    give_up(jobs[busy[j]], r, j);
                    leaving[j] = clock + cfg.give_up_grace;
                } else if (clock - r.submitted > cfg.deadline) {
                    r.status = kTimedOut;
                    sim.timed_out = true;
                    stop_all();
                    return;
                }
            }
            for (uint32_t j = 0; j < depth; j++) {
                if (
                    busy[j] < 0 && given[j] != 0 &&
                    disp_word(kDispAck + j * 16) == KM_ACK(given[j])
                ) {
                    sim.late_acks++;
                    given[j] = 0;
                }
            }
            messages_watch(jobs, next);
            if (mine().messages->gave != 0) {
                return;
            }
            const uint64_t last = next ? results[next - 1].submitted : 0;
            if (next < jobs.size() && clock >= last + jobs[next].gap) {
                uint32_t j = 0;
                while (j < depth && busy[j] >= 0) {
                    j++;
                }
                if (j < depth && held(jobs, next, busy, depth)) {
                    j = depth;
                }
                if (j < depth) {
                    Job& job = jobs[next];
                    if (job.map) {
                        prepare_map(job, next, j);
                    }
                    JobResult& r = results[next];
                    r.slot = j;
                    r.submitted = clock;
                    r.status = kSubmitted;
                    r.sequence = submit(job, static_cast<int32_t>(next), j);
                    messages_submitted(job, next, r.sequence);
                    busy[j] = static_cast<int32_t>(next);
                    next++;
                }
            }
            yield();
        }
        if (!cfg.exit) {
            return;
        }
        Job x;
        x.handler = KM_HANDLER_EXIT;
        x.first = cfg.exit_group & 0xFFFFu;
        x.count = cfg.exit_group ? cfg.exit_group >> 16 : n;
        JobResult& r = *mine().exit_job;
        r.slot = 0;
        r.submitted = clock;
        r.status = kSubmitted;
        r.sequence = submit(x, -1, 0);
        for (;;) {
            if (disp_word(kDispAck) == KM_ACK(r.sequence)) {
                r.acked = clock;
                r.status = kDone;
                return;
            }
            if (clock - r.submitted > cfg.deadline) {
                r.status = kTimedOut;
                sim.timed_out = true;
                stop_all();
                return;
            }
            if (abort) {
                return;
            }
            yield();
        }
    }

    void Sim::Impl::setup() {
        const size_t bytes = static_cast<size_t>(n + cfg.islands) * kL1Bytes;
        void* p = (
            mmap(
                nullptr,
                bytes,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                -1,
                0
            )
        );
        if (p == MAP_FAILED) {
            std::perror("mmap");
            std::exit(2);
        }
        region = static_cast<uint8_t*>(p);
        region_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p));
        dram.assign(kDramBytes, 0);
        first_jobs = cfg.jobs;
        cores.resize(n + cfg.islands);
        for (uint32_t c = 0; c < n + cfg.islands; c++) {
            CoreState& s = cores[c];
            s.mem = region + static_cast<size_t>(c) * kL1Bytes;
            s.base = region_base + c * kL1Bytes;
            s.x = c < n ? c % cfg.row + 1 : 100 + c - n;
            s.y = c < n ? c / cfg.row + 1 : 100;
            for (auto& d : s.dst) {
                d.assign(kTileBytes / 2, 0.0f);
            }
            const auto cb = [&](
                uint32_t id, uint32_t off, uint32_t page, uint32_t pages
            ) {
                s.cb[id] = Cb{s.base + off, page, pages};
            };
            static_assert(
                kControlOff + KM_CONTROL_BYTES <= 0x3F00, "after the control block"
            );
            cb(km::kCbTokenCompute, 0x3F00, km::kTokenBytes, 1);
            cb(km::kCbTokenWriter, 0x3F40, km::kTokenBytes, 1);
            cb(0, 0x4000, kTileBytes, 16);
            cb(16, 0x10000, kTileBytes, 2);
            for (const CbSpec& x : cfg.cbs) {
                cb(x.id, x.off, x.page, x.pages);
            }
            if (c < n) {
                uint32_t* table = reinterpret_cast<uint32_t*>(dram.data() + kDramTable);
                table[c] = s.x | s.y << 16;
            }
        }
        const uint32_t each = n / cfg.islands;
        for (uint32_t c = 0; c < n; c++) {
            CoreState& s = cores[c];
            const uint32_t first = c / each * each;  // its island's first core
            const CoreState& d = cores[n + c / each];
            const uint32_t leader = first + (c - first) / cfg.row * cfg.row;
            const uint32_t row_end = std::min(leader + cfg.row, first + each);
            km::Args a = {};
            a.control = s.base + kControlOff;
            a.me = c;
            a.cores = kDramTable;
            a.dispatcher_coordinates = d.x | d.y << 16;
            a.ack_base = d.base + kDispAck;
            a.mailbox = c == first ? d.base + kDispMailbox : 0;
            a.leader = leader;
            a.rank = c == leader ? 0 : c - leader - 1;
            a.peers = row_end - leader - 1;
            a.ready_slot = (leader - first) / cfg.row;
            a.ready_base = d.base + kDispReady;
            a.tag = 0x5A5A;
            a.depth = cfg.depth;
            a.wait_limit = cfg.wait_limit;
            a.idle_limit = cfg.idle_limit;
            a.row = cfg.tree_row;
            a.workers = each - cfg.links;
            const uint32_t* f = &a.control;
            s.args.assign(f, f + km::kArgs);
            s.compute_args = {a.control, a.me, a.wait_limit, a.idle_limit};
            if (cfg.program_args) {
                cfg.program_args(c, s.args, s.compute_args);
            }
            if (cfg.image) {
                cfg.image(c, s.mem);
            }
        }
    }

}  // namespace kmsim
