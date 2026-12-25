// The simulator's state shared by its two translation units: the scheduler, L1 images,
// circular buffers, NoC delivery, compute threads and the dispatcher model.
#pragma once

#include <pthread.h>
#include <sched.h>
#include <linux/futex.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <chrono>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <queue>
#include <random>
#include <thread>

#include "api/dataflow/dataflow_api.h"
#include "harness.hpp"
#include "komorebi/device/core/km_core.hpp"

namespace kmsim {

    inline const char* role_name(uint32_t role) {
        static const char* names[] = {"reader", "writer", "unpack", "math", "pack"};
        return role < kRoles ? names[role] : "?";
    }

    namespace detail {

        // Image offset of the buffers' counter registers (8 bytes per buffer).
        constexpr uint32_t kCbRegisters = 0x200;

        struct Abort {};

        // A thread's turn: set by the thread before it, waited for without spinning.
        class Gate {
        public:
            void open() {
                flag_.store(1, std::memory_order_release);
                syscall(SYS_futex, &flag_, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            }

            void pass() {
                while (flag_.exchange(0, std::memory_order_acquire) == 0) {
                    syscall(
                        SYS_futex, &flag_, FUTEX_WAIT_PRIVATE, 0, nullptr, nullptr, 0
                    );
                }
            }

        private:
            std::atomic<int> flag_{0};
        };

        struct Thread {
            Gate sem;
            std::thread th;
            bool alive = true;
            bool kernel = false;
            bool returned = false;
            uint32_t core = 0;
            Role role = kReader;
            void (*fn)() = nullptr;
            const char* last = "start";
            uint32_t last_cb = ~0u;
            uint64_t frozen_until = 0;
            uint32_t writes = 0;            // writes submitted and not yet landed
            uint32_t atomics = 0;           // atomics submitted and not yet landed
            uint32_t trid = 0;              // the transaction id of the next writes
            uint32_t trid_writes[16] = {};  // writes not yet landed, by id
        };

        struct Cb {
            uint32_t base = 0, page = 0, pages = 0;
            uint32_t wr = 0, rd = 0, received = 0, acked = 0, reserved = 0;
        };

        struct CoreState {
            uint8_t* mem = nullptr;
            uint32_t base = 0;  // host address of the image (below 4 GiB)
            uint32_t x = 0, y = 0;
            Cb cb[32];
            std::deque<uint32_t> mbox[4][4];  // [from][to], thread ids 1 to 3
            std::deque<std::vector<float>> src;
            std::vector<float> dst[16];
            int dst_state = 0;           // 0 free, 1 math, 2 committed, 3 pack
            uint32_t writes_landed = 0;  // the NoC's count of acknowledged writes
            uint32_t writer_sequence = 0;
            uint32_t reader_sequence = 0,
                     compute_sequence = 0;  // command each side works on
            std::vector<uint32_t> args, compute_args;
        };

        struct Pending {
            uint64_t due, ord;
            uint32_t src, dst, off, bytes;
            uint8_t data[16];
            bool atomic;
            uint32_t value;
            Thread* from;
            uint32_t kind;  // 0 plain, 1 report, 2 ack, 3 stop
            uint32_t sequence;
            uint32_t trid = 0;
            uint32_t ret = ~0u;  // atomic: image offset of the value before the add

            bool operator>(const Pending& o) const {
                return due != o.due ? due > o.due : ord > o.ord;
            }
        };

        inline thread_local Thread* self = nullptr;

        inline uint16_t to_bf16(float f) {
            uint32_t u;
            std::memcpy(&u, &f, 4);
            return static_cast<uint16_t>(u >> 16);
        }

        inline float from_bf16(uint16_t h) {
            const uint32_t u = static_cast<uint32_t>(h) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            return f;
        }

        // Input element e of tile i of job k: small integers, exact in bfloat16 sums.
        inline float input_value(uint32_t k, uint32_t i, uint32_t e) {
            return static_cast<float>((k + i + e) % 4);
        }

    }  // namespace detail

    using namespace detail;

    struct Sim::Impl {
        Sim& sim;
        Config& cfg;
        uint32_t n;  // workers; index n + i is island i's dispatcher
        uint8_t* region = nullptr;
        uint32_t region_base = 0;
        std::vector<CoreState> cores;
        std::vector<uint8_t> dram;
        std::vector<Job> first_jobs;  // as the case gave them
        std::vector<std::unique_ptr<Thread>> threads;
        size_t cur = 0;
        uint32_t alive = 0, kernels_alive = 0;
        uint32_t dispatchers_alive = 0;
        uint64_t clock = 0;
        std::atomic<bool> abort{false};
        uint32_t booted = 0;  // dispatchers whose cores have all started

        // What one island's dispatcher keeps: its image, its cores, its commands.
        struct Island {
            uint32_t first, count;  // cores, link cores included
            std::vector<JobResult>* jobs;
            JobResult* exit_job;
            MessagesResult* messages;
            uint32_t sequence = 0;
            // a dynamic run in flight (messages_dispatch.cpp): job messages_k; its end
            // command goes to the jobs once the status lines are quiet
            int32_t messages_k = -1;
            uint32_t messages_sequence = 0;
            bool messages_ended = true;
        };

        std::vector<Island> islands;

        // The calling dispatcher's island.
        Island& mine() {
            return islands[self->core - n];
        }

        std::priority_queue<Pending, std::vector<Pending>, std::greater<Pending>>
            pending;
        uint64_t ord = 0;
        std::mt19937_64 rng;
        std::mutex mu;
        std::condition_variable cv;
        bool finished = false;

        Impl(Sim& s, Config& c) : sim(s), cfg(c), n(c.cores), rng(c.seed) {
            const uint32_t each = n / c.islands;
            islands.push_back({0, each, &s.jobs, &s.exit_job, &s.messages});
            if (c.islands == 2) {
                islands.push_back({
                    each,
                    each,
                    &s.far_jobs,
                    &s.far_exit_job,
                    &s.far_messages
                });
            }
        }

        void violation(const std::string& what) {
            char head[96];
            std::snprintf(
                head,
                sizeof head,
                "t=%llu core %u %s: ",
                static_cast<unsigned long long>(clock),
                self ? self->core : 0,
                self ? (self->kernel ? role_name(self->role) : "harness") : "main"
            );
            if (sim.violations.size() < 64) {
                sim.violations.push_back(head + what);
            }
        }

        void log(uint32_t core, uint32_t kind, uint32_t a, uint32_t b) {
            sim.events.push_back({clock, core, kind, a, b});
        }

        CoreState& me() {
            return cores[self->core];
        }

        uint8_t* host(uint32_t addr) {
            return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(addr));
        }

        // ---- scheduler ----

        void tick() {
            clock += cfg.tick;
            wall_clock[0] = static_cast<uint32_t>(clock);
            wall_clock[1] = static_cast<uint32_t>(clock >> 32);
            if (!abort && clock > cfg.timeout) {
                abort = true;
            }
        }

        size_t next_alive() const {
            for (size_t k = 1; k <= threads.size(); k++) {
                const size_t i = (cur + k) % threads.size();
                if (threads[i]->alive) {
                    return i;
                }
            }
            return threads.size();
        }

        void yield() {
            tick();
            const size_t next = next_alive();
            if (next != cur) {
                Thread* t = threads[next].get();
                cur = next;
                t->sem.open();
                self->sem.pass();
            }
            if (abort && self->kernel) {
                throw Abort{};
            }
        }

        void finish() {
            self->alive = false;
            alive--;
            if (self->kernel) {
                kernels_alive--;
            }
            const size_t next = next_alive();
            if (next < threads.size()) {
                cur = next;
                threads[next]->sem.open();
            } else {
                std::lock_guard<std::mutex> lock(mu);
                finished = true;
                cv.notify_all();
            }
        }

        void kernel_thread(Thread* t) {
            self = t;
            t->sem.pass();
            try {
                if (abort) {
                    throw Abort{};
                }
                t->fn();
                t->returned = true;
                if (t->writes != 0 || t->atomics != 0) {  // the card may end the core
                    violation(
                        "returned with " + std::to_string(t->writes) + " writes and " +
                        std::to_string(t->atomics) + " atomics not landed"
                    );
                }
            } catch (const Abort&) {
            }
            finish();
        }

        // ---- addresses ----

        // Offset in a core's image of a host address inside any image; ~0u: none.
        uint32_t image_off(uint32_t addr) const {
            const uint64_t end = (
                region_base + static_cast<uint64_t>(n + cfg.islands) * kL1Bytes
            );
            if (addr < region_base || addr >= end) {
                return ~0u;
            }
            return (addr - region_base) % kL1Bytes;
        }

        uint32_t core_at(uint32_t x, uint32_t y) const {
            for (uint32_t c = 0; c < n + cfg.islands; c++) {
                if (cores[c].x == x && cores[c].y == y) {
                    return c;
                }
            }
            return ~0u;
        }

        // ---- NoC ----

        void send(
            uint32_t src,
            Thread* from,
            uint32_t dst,
            uint32_t off,
            const uint8_t* data,
            uint32_t bytes,
            int32_t job,
            uint32_t kind,
            uint32_t sequence
        ) {
            const uint32_t first = off / 16, last = (off + bytes - 1) / 16;
            const uint32_t parts = last - first + 1;
            for (uint32_t p = 0; p < parts; p++) {
                const uint32_t lo = p == 0 ? off : (first + p) * 16;
                const uint32_t hi = p + 1 == parts ? off + bytes : (first + p + 1) * 16;
                const Chunk c = {src, dst, lo, hi - lo, p, parts, false, job};
                const int64_t d = cfg.delay ? cfg.delay(c) : 32 + (rng() & 63);
                if (d < 0) {
                    continue;
                }
                Pending q = {};
                // one source's writes to one 16-byte piece of a core land in order
                uint64_t& due = last_due[{src, uint64_t{dst} << 32 | (first + p)}];
                due = std::max(due, clock + static_cast<uint64_t>(d));
                q.due = due;
                q.trid = from->trid;
                from->trid_writes[q.trid]++;
                q.ord = ord++;
                q.src = src;
                q.dst = dst;
                q.off = lo;
                q.bytes = hi - lo;
                std::memcpy(q.data, data + (lo - off), hi - lo);
                q.from = from;
                q.kind = kind;
                q.sequence = sequence;
                from->writes++;
                pending.push(q);
            }
        }

        // When the last write from a core to a 16-byte piece lands.
        std::map<std::pair<uint32_t, uint64_t>, uint64_t> last_due;

        // What a core may receive from the NoC; anything else is a violation.
        bool may_land(const Pending& q) const {
            if (q.dst == kDram) {
                return true;
            }
            const uint32_t at = q.off - kControlOff;
            if (q.dst >= n) {
                const auto in = [&](uint32_t base, uint32_t count, uint32_t bytes) {
                    return (
                        q.off >= base && q.off < base + count * 16 &&
                        (q.off - base) % 16 + q.bytes <= bytes
                    );
                };
                return (
                    !q.atomic &&
                    (
                        in(kDispAck, KM_RING_SLOTS, 8) || in(kDispReady, 16, 4) ||
                        (q.off == kDispMailbox && q.bytes <= 8) ||
                        (in(kDispLines, n, 16) && q.bytes == 16)
                    )
                );
            }
            if (q.off < kControlOff) {
                return false;
            }
            if (q.src < n && q.off >= cfg.slots && q.off + q.bytes <= cfg.slots_end) {
                return true;
            }
            if (q.atomic) {
                return (
                    q.src < n &&
                    (
                        (
                            at >= KM_CONTROL_DONE &&
                            at < KM_CONTROL_DONE + 16 * KM_RING_SLOTS &&
                            (at - KM_CONTROL_DONE) % 16 == 0
                        ) ||
                        (
                            at >= KM_CONTROL_TAILS + KM_TAILS_LINE &&
                            at < KM_CONTROL_TAILS + KM_TAILS_BYTES &&
                            (at - KM_CONTROL_TAILS - KM_TAILS_LINE) % 16 == 0
                        ) ||
                        at == KM_CONTROL_MESSAGES + KM_MESSAGES_QUEUED
                    )
                );
            }
            if (q.src >= n) {
                return (
                    (at >= KM_CONTROL_RING && at + q.bytes <= KM_CONTROL_BYTES) ||
                    (at == KM_CONTROL_STOP && q.bytes == 4) ||
                    (
                        at >= KM_CONTROL_ABORT &&
                        at < KM_CONTROL_ABORT + 4 * KM_RING_SLOTS && at % 4 == 0 &&
                        q.bytes == 4
                    )
                );
            }
            return (
                booted < cfg.islands && at >= KM_CONTROL_BOOT &&
                at < KM_CONTROL_STATE && (at - KM_CONTROL_BOOT) % 16 == 0 &&
                q.bytes == 4
            );
        }

        void deliver() {
            while (!pending.empty() && pending.top().due <= clock) {
                const Pending q = pending.top();
                pending.pop();
                if (!may_land(q)) {
                    char what[160];
                    std::snprintf(
                        what,
                        sizeof what,
                        "%s from core %u landed outside what core %u receives: offset "
                        "0x%x, %u bytes",
                        q.atomic ? "atomic" : "write",
                        q.src,
                        q.dst,
                        q.off,
                        q.bytes
                    );
                    violation(what);
                }
                uint8_t* to = (
                    q.dst == kDram ? dram.data() + q.off : cores[q.dst].mem + q.off
                );
                if (q.atomic) {
                    uint32_t v;
                    std::memcpy(&v, to, 4);
                    if (q.ret != ~0u) {  // the response carries the old value
                        std::memcpy(cores[q.src].mem + q.ret, &v, 4);
                    }
                    v += q.value;
                    std::memcpy(to, &v, 4);
                    q.from->atomics--;
                } else {
                    std::memcpy(to, q.data, q.bytes);
                    if (q.dst != kDram) {
                        cores[q.dst].writes_landed++;
                    }
                    q.from->writes--;
                    q.from->trid_writes[q.trid]--;
                }
                if (q.kind == 1) {
                    log(q.src, kEventReportLand, q.sequence, q.dst);
                } else if (q.kind == 2) {
                    log(q.src, kEventAckLand, q.sequence, (q.off - kDispAck) / 16);
                } else if (q.kind == 3) {
                    log(q.dst, kEventStop, 0, q.src);
                }
            }
        }

        void delivery_thread(Thread* t) {
            self = t;
            t->sem.pass();
            for (;;) {
                deliver();
                if (kernels_alive == 0 && dispatchers_alive == 0) {
                    break;
                }
                yield();
            }
            finish();
        }

        // ---- dispatcher ----

        uint32_t& disp_word(uint32_t off) {
            return *reinterpret_cast<uint32_t*>(cores[self->core].mem + off);
        }

        void stop_all() {
            const uint32_t one = 1;
            const Island& island = mine();
            for (uint32_t w = island.first; w < island.first + island.count; w++) {
                send(
                    self->core,
                    self,
                    w,
                    kControlOff + KM_CONTROL_STOP,
                    reinterpret_cast<const uint8_t*>(&one),
                    4,
                    -1,
                    3,
                    0
                );
            }
        }

        uint32_t next_sequence() {
            uint32_t& sequence = mine().sequence;
            sequence = (
                sequence == 0
                    ? cfg.first_sequence
                    : (cfg.next_sequence ? cfg.next_sequence(sequence) : sequence + 1)
            );
            return sequence;
        }

        void prepare_map(Job& job, uint32_t k, uint32_t j);

        uint32_t check_map(const Job& job, uint32_t k);

        uint32_t submit(const Job& job, int32_t k, uint32_t j);

        bool booting();
        void give_up(const Job& job, JobResult& r, uint32_t j);
        bool left(const Job& job, uint32_t sequence) const;

        // True when a KM_FLAG_EXCLUSIVE command's group overlaps a group in flight, as
        // the dispatcher holds it.
        bool held(
            const std::vector<Job>& jobs, size_t k, const int32_t* busy, uint32_t d
        );

        void messages_submitted(const Job& job, size_t k, uint32_t sequence);
        void messages_watch(std::vector<Job>& jobs, size_t next);

        void dispatcher();

        void dispatcher_thread(Thread* t) {
            self = t;
            t->sem.pass();
            dispatcher();
            dispatchers_alive--;
            finish();
        }

        // ---- set-up and run ----

        void setup();

        void add(void (*fn)(), uint32_t core, Role role, bool kernel) {
            auto t = std::make_unique<Thread>();
            t->fn = fn;
            t->core = core;
            t->role = role;
            t->kernel = kernel;
            threads.push_back(std::move(t));
        }

        void run() {
            add(nullptr, n, kReader, false);  // delivery
            for (uint32_t i = 0; i < cfg.islands; i++) {
                add(nullptr, n + i, kReader, false);  // a dispatcher
            }
            dispatchers_alive = cfg.islands;
            const uint32_t each = n / cfg.islands;
            for (uint32_t c = 0; c < n; c++) {
                for (uint32_t r = 0; r < kRoles; r++) {
                    const bool link = c % each >= each - cfg.links;
                    add(
                        link ? cfg.link_kernels[r] : cfg.kernels[r],
                        c,
                        static_cast<Role>(r),
                        true
                    );
                }
            }
            alive = static_cast<uint32_t>(threads.size());
            kernels_alive = alive - 1 - cfg.islands;
            for (size_t i = 0; i < threads.size(); i++) {
                Thread* t = threads[i].get();
                t->th = std::thread([this, t, i] {
                    if (i == 0) {
                        delivery_thread(t);
                    } else if (!t->kernel) {
                        dispatcher_thread(t);
                    } else {
                        kernel_thread(t);
                    }
                });
            }
            // One thread runs at a time: all on one CPU, a switch stays on it.
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(sched_getcpu(), &one);
            for (auto& t : threads) {
                pthread_setaffinity_np(t->th.native_handle(), sizeof one, &one);
            }
            const auto t0 = std::chrono::steady_clock::now();
            cur = 0;
            threads[0]->sem.open();
            {
                std::unique_lock<std::mutex> lock(mu);
                const auto limit = std::chrono::duration<double>(cfg.host_seconds);
                if (!cv.wait_for(lock, limit, [&] {
                    return finished;
                })) {
                    abort = true;  // read by the running thread at its next step
                    if (!cv.wait_for(lock, std::chrono::seconds(5), [&] {
                        return finished;
                    })) {
                        std::fprintf(
                            stderr, "a thread runs without scheduling points\n"
                        );
                        std::fflush(stderr);
                        std::_Exit(3);
                    }
                    sim.violations.push_back("host-time watchdog passed");
                }
            }
            for (auto& t : threads) {
                t->th.join();
            }
            sim.host_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            sim.end_cycles = clock;
            sim.all_returned = true;
            for (auto& t : threads) {
                if (t->kernel && !t->returned) {
                    sim.all_returned = false;
                    char line[128];
                    std::snprintf(
                        line,
                        sizeof line,
                        "core %u %s did not return; last call %s(cb %d)",
                        t->core,
                        role_name(t->role),
                        t->last,
                        static_cast<int>(t->last_cb)
                    );
                    sim.stuck.push_back(line);
                }
            }
        }
    };

    inline Sim::Impl* g = nullptr;

}  // namespace kmsim
