// The simulated grid behind the stub: cores with L1 images, a thread per kernel, the
// delivery thread, the dispatcher model, fault injection and the log the cases check.
#pragma once

#include <stdint.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "kmsim/sim.hpp"
#include "komorebi/abi/km_abi.h"

// The kernels under test, built with kernel_main renamed to these.
void kmsim_reader_main();
void kmsim_writer_main();
void kmsim_unpack_main();
void kmsim_math_main();
void kmsim_pack_main();

// Rows of the completion tree the build is checked against (0: one level).
#if !defined(KMSIM_TREE_ROW)
#define KMSIM_TREE_ROW 0
#endif

namespace kmsim {

    constexpr uint32_t kL1Bytes = 0x20000;    // one core's L1 image
    constexpr uint32_t kControlOff = 0x0C00;  // the control block in every image
    constexpr uint32_t kDram = 0xFFFFu;       // Chunk::dst of a DRAM write
    constexpr int64_t kDrop = -1;             // a delay that drops the chunk
    constexpr uint32_t kTileBytes = 2048;     // a page of the example's buffers

    // Dispatcher image: ack word j, READY word g (16 bytes apart), the hello mailbox.
    constexpr uint32_t kDispAck = 0x100;
    constexpr uint32_t kDispReady = kDispAck + 16 * KM_RING_SLOTS;
    constexpr uint32_t kDispMailbox = kDispReady + 0x100;
    constexpr uint32_t kDispLines = kDispMailbox +
        0x100;  // a dynamic run's status lines

    // DRAM: core table, the input tiles and the output pages of each ring slot.
    constexpr uint32_t kDramBytes = 4u << 20;
    constexpr uint32_t kDramTable = 0;
    constexpr uint32_t kDramIn = 0x10000;
    constexpr uint32_t kInTiles = 64;  // most input tiles of a command
    constexpr uint32_t kDramOut = kDramIn + 16 * kInTiles * kTileBytes;
    constexpr uint32_t kOutPages = 16;  // output pages of a slot

    // One piece of a NoC write or one atomic on its way: a write is cut at the
    // receiver's 16-byte boundaries, each piece gets its own delay.
    struct Chunk {
        uint32_t src;    // sending core; island i's dispatcher is Config::cores + i
        uint32_t dst;    // receiving core, the dispatcher, or kDram
        uint32_t off;    // offset in the receiver's image (DRAM: the address)
        uint32_t bytes;  // at most 16
        uint32_t part;   // index of this piece in its write
        uint32_t parts;  // pieces in the write
        bool atomic;
        int32_t job;  // dispatcher writes: the command's index; else -1
    };

    // A stub call of a kernel thread, as the case's triggers see it; cb is the buffer,
    // or for a mailbox call the other thread's id (1 unpack, 2 math, 3 pack).
    struct Probe {
        uint32_t core;
        Role role;
        const char* name;
        uint32_t cb;
        uint64_t t;
    };

    // Log entries: a is a sequence number unless said otherwise.
    enum EventKind : uint32_t {
        kEventTake,        // reader handed command a to compute and writer
        kEventWriterTake,  // writer took the token of command a
        kEventReport,      // writer sent its increment for a to core b
        kEventReportLand,  // that increment landed on core b
        kEventAck,         // writer wrote ack word b with value a
        kEventAckLand,     // that ack landed
        kEventStop,        // the stop flag of the core was set (landed)
    };

    struct Event {
        uint64_t t;
        uint32_t core;
        uint32_t kind;
        uint32_t a;
        uint32_t b;
    };

    // One command for the dispatcher. map: a0 to a3 are filled in (inputs written,
    // outputs checked); hdr_slot >= 0 replaces the slot field of the header.
    struct Job {
        uint32_t handler = 0;
        uint32_t first = 0;
        uint32_t count = 1;
        uint32_t a[10] = {};
        uint32_t flags = 0;  // header flags: KM_FLAG_EXCLUSIVE
        bool map = false;
        int32_t hdr_slot = -1;
        uint64_t gap = 0;  // cycles after the previous submit before this one
    };

    enum JobStatus : uint32_t {
        kNotSubmitted,
        kSubmitted,
        kDone,
        kTimedOut,
        kGivenUp  // the deadline passed with give_up set: the run went on
    };

    struct JobResult {
        uint32_t sequence = 0;
        uint32_t slot = 0;
        uint64_t submitted = 0;
        uint64_t acked = 0;
        uint32_t status = kNotSubmitted;
        uint32_t data_bad = 0;  // output elements that differ from the expectation
        uint32_t result = 0;    // word 1 of its ack line when it was acknowledged
        // At a give-up: the live words 0 to 31 of every core of the group, read before
        // the abort word was set (what the dispatcher's inspect of a timeout reads).
        std::vector<std::vector<uint32_t>> live;
    };

    // A circular buffer of every core: id, offset in the L1 image, page size, pages.
    struct CbSpec {
        uint32_t id, off, page, pages;
    };

    struct Config {
        uint32_t cores = 4;  // workers 0 to cores - 1
        // Islands of equal cores, a dispatcher each; of an island's cores the last
        // `links` are link cores, which run link_kernels and are in no group of ranks.
        uint32_t islands = 1, links = 0;
        uint32_t row = 2;                    // cores per grid row: start-up groups
        uint32_t tree_row = KMSIM_TREE_ROW;  // completion tree rows; 0: one level
        uint32_t mailbox_depth = 4;          // words per compute mailbox
        uint32_t depth = 4;
        uint32_t wait_limit = 16;  // 1024-cycle units
        uint32_t idle_limit = 512;
        uint32_t tick = 16;             // cycles per scheduling step
        uint64_t deadline = 1u << 20;   // cycles from submit to ack (also start-up)
        uint64_t timeout = 1ull << 24;  // cycles by which every thread has returned
        double host_seconds = 60;       // host-time watchdog
        uint64_t seed = 1;
        std::vector<Job> jobs;
        bool dispatch = true;     // false: no dispatcher (a case's own kernels)
        std::vector<CbSpec> cbs;  // buffers added to or replacing the example's
        void (*kernels[kRoles])() = {
            kmsim_reader_main,
            kmsim_writer_main,
            kmsim_unpack_main,
            kmsim_math_main,
            kmsim_pack_main
        };
        void (*link_kernels[kRoles])() = {};
        std::function<void(uint32_t core, uint8_t* image)>
            image;                      // L1 before the start
        bool give_up = false;           // a deadline gives the command up, not the run
        uint64_t give_up_grace = 4000;  // after the abort, for the group to leave it
        bool exit = true;               // EXIT after the last job
        uint32_t exit_group = 0;        // its group field; 0: every core
        uint32_t first_sequence = 1;
        std::function<uint32_t(uint32_t)> next_sequence;  // default: + 1
        std::function<int64_t(const Chunk&)> delay;       // default: 32 to 95 cycles
        std::vector<std::function<void(const Probe&)>> triggers;
        std::function<void(uint32_t job, uint32_t sequence, uint32_t slot)> on_submit;
        std::function<void(uint32_t island, uint32_t handler)> on_command;
        // Program arguments after the start-up ones: reader and writer, compute.
        std::function<
            void(uint32_t core, std::vector<uint32_t>&, std::vector<uint32_t>&)>
            program_args;
        // Image offsets from `slots` to `slots_end`: a dynamic run's cores write there.
        uint32_t slots = 0, slots_end = 0;
        uint32_t messages_handler = 0;  // commands of this handler are dynamic runs
                                        // (quiet end)
    };

    // What the dispatcher saw of a dynamic run.
    struct MessagesResult {
        uint64_t quiet_at = 0;  // the two passes agreed: the end command is submitted
        uint32_t checks = 0;    // two-pass checks made
        uint32_t gave = 0;      // 1 + the core whose line said it gave up
        uint64_t sent = 0;      // sum of the lines' sent at the end
    };

    class Sim {
    public:
        explicit Sim(Config cfg);
        ~Sim();
        void run();

        // Fault injection, from a trigger or on_submit.
        void freeze(uint32_t core, Role role, uint64_t cycles);
        void set_stop(uint32_t core);
        uint64_t now() const;

        // After run().
        uint32_t word(uint32_t core, uint32_t off) const;  // control-relative, 32-bit
        uint32_t state(uint32_t core, uint32_t index) const;
        uint32_t mailbox_words() const;  // words left in compute mailboxes, all cores
        uint32_t mailbox_peak = 0;       // most words ever queued in one mailbox
        uint32_t popped(uint32_t core, uint32_t cb) const;  // pages popped so far

        Config cfg;
        bool all_returned = false;
        std::vector<std::string> stuck;       // kernels that did not return, and where
        std::vector<std::string> violations;  // stub contract or landing violations
        std::vector<Event> events;
        std::vector<JobResult> jobs;
        JobResult exit_job;
        MessagesResult messages;
        // the same as island 1's dispatcher saw them
        std::vector<JobResult> far_jobs;
        JobResult far_exit_job;
        MessagesResult far_messages;
        bool booted = false;
        bool timed_out = false;
        uint32_t late_acks = 0;  // acks that came for a command after it was given up
        uint64_t end_cycles = 0;
        double host_ms = 0;

        struct Impl;

    private:
        std::unique_ptr<Impl> impl_;
    };

    const char* role_name(uint32_t role);

}  // namespace kmsim
