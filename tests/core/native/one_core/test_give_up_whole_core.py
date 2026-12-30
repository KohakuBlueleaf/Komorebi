"""A command given up on a whole core: a run's reader, writer and compute kernel leave
it, whichever of them waits and whatever pages it leaves, and the commands after it give
their own values. The kernels are the real ones (one_core.py)."""

import subprocess

import pytest
from one_core import built, ran

# Every program's part: the reader fills buffer a0 (a9: with its block's number, else it
# leaves the block unread), compute hands the pages on to a1, the writer adds them up.
OVERLAY = r"""
#pragma once
#include <unistd.h>
#define Overlay LoadedOverlay
#include "../km_worker.hpp"
#include "km_overlay_core.hpp"
#if CPU > 2
#include "../movement/km_port.hpp"
#endif
#undef Overlay
namespace km {
    constexpr uint32_t kBlockBytes = 192;
    inline uint32_t page_word(uint32_t sequence, uint32_t i) {
        return sequence * 100 + i;
    }
    // A long piece of work with no wait in it: past the command's abort, or the stop.
    inline void outlast(uint32_t control, const km_command_t& command) {
        while (
            !given_up(control, slot(command), command.sequence) &&
            *l1(control + KM_CONTROL_STOP) == 0
        ) {
            usleep(100);
        }
        usleep(5000);
    }
#if CPU > 2
    // A mover's waits: of its own, for a port no core counts up, and for a DRAM read
    // that does not land: the runtime's timed wait, or tt-metal's plain barrier.
    enum { kOwn, kPort, kRead, kBarrier };
    template <class Kernel>
    bool waited(Kernel& kernel, const km_command_t& command) {
        if (command.a6 == kOwn) {
            return kernel.wait([] { return false; });
        }
        if (command.a6 == kPort) {
            return port_wait_at(kernel, command, 0, 1, kWherePort, 0);
        }
        shared->lost = true;
        if (command.a6 == kRead) {
            return kernel.flushed(kFlushReads, CPU == 3 ? kStReader : kStWriter);
        }
        noc_async_read_barrier();
        return true;
    }
#endif
    template <class Kernel>
    struct Overlay {
        Kernel& kernel;
        Overlay(Kernel& kernel, uint32_t) : kernel(kernel) {}
        bool load() { return true; }
        uint32_t call(const km_command_t& command) {
            if (handler(command) != 1) {
                return 1;
            }
            // a2, a3, a4: the pages of the reader, compute and the writer; a5: the
            // kernel (role + 1) that then waits for what never comes; a6: a mover's how
#if CPU == 3
            uint32_t number = command.sequence;
            if (command.a9 != 0) {
                const Block block = kernel.block(command);
                if (block.bytes != kBlockBytes) {
                    return 0;
                }
                number = block.words[kBlockBytes / 4 - 1];
            }
            for (uint32_t i = 0; i < command.a2; i++) {
                if (!kernel.reserve(command.a0, 1)) {
                    return 0;
                }
                *l1(get_write_ptr(command.a0)) = page_word(number, i);
                cb_push_back(command.a0, 1);
            }
            return command.a5 != kRoleReader + 1 || waited(kernel, command);
#elif CPU == 4
            uint32_t sum = 0;
            for (uint32_t i = 0; i < command.a4; i++) {
                if (!kernel.wait_front(command.a1, 1)) {
                    return 0;
                }
                sum += *l1(get_read_ptr(command.a1));
                cb_pop_front(command.a1, 1);
            }
            kernel.result(sum);
            return command.a5 != kRoleWriter + 1 || waited(kernel, command);
#else
            bool room = true;  // pack's: it still takes every word sent to it
            for (uint32_t i = 0; i < command.a3; i++) {
                if (!kernel.wait_front(command.a0, 1)) {
                    return 0;
                }
                uint32_t word = 0;
                UNPACK((word = *l1(get_local_cb_interface(command.a0).fifo_rd_ptr)));
                UNPACK((kernel.hand(ckernel::PackThreadId, word)));
                PACK((word = kernel.handed(ckernel::UnpackThreadId)));
                cb_pop_front(command.a0, 1);
                if (command.a5 == kRoleMath + 1 && i == 0) {
                    UNPACK((outlast(kernel.control(), command)));
                }
                room = room && kernel.reserve_back(command.a1, 1);
                if (room) {
                    PACK((*l1(get_local_cb_interface(command.a1).fifo_wr_ptr) = word));
                    cb_push_back(command.a1, 1);
                }
            }
            if (command.a5 == kRoleUnpack + 1) {
                kernel.wait_front(command.a1 + 1, 1);  // a buffer that no one fills
            }
            return 1;
#endif
        }
    };
}
"""

# The dispatcher: commands into the ring, their acknowledgement, a deadline's abort and
# its own test of a core that left (kmd_core_left).
MAIN = r"""
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <string>
#include "komorebi/device/overlays/km_overlay.hpp"
#include "km_dispatch.h"
using namespace km;
constexpr uint32_t kBlock = 0x10000000u, kBuffers = 0x10040000u, kTokens = 0x10050000u;
constexpr uint32_t kRecords = 0x10060000u, kAcks = 0x10070000u, kReady = 0x10071000u;
constexpr uint32_t kCores = 0x10072000u, kBlocks = 0x10074000u;
constexpr uint32_t kDepth = 4, kTag = 0x6543, kPages = 4;
Shared* shared;
uint32_t sequence = 0;
const char* now = "the start";

volatile uint32_t* in(uint32_t offset) { return l1(kBlock + offset); }

template <class Ready>
bool within(Ready ready) {  // ten seconds at most
    for (int i = 0; i < 100000; i++) {
        if (ready()) {
            return true;  // once is enough: it need not stay so
        }
        usleep(100);
    }
    return false;
}

int said(const char* what) {
    printf("%s: %s, command %u; stop %u;", now, what, sequence, *in(KM_CONTROL_STOP));
    const char* kernels[] = {"reader", "writer", "unpack", "math", "pack"};
    for (uint32_t role = 0; role < kRoles; role++) {
        const volatile uint32_t* live = in(KM_CONTROL_LIVE);
        printf(" %s in %u waits in %u;", kernels[role], live[kLvSequence + role],
               live[kLvWhere + role]);
    }
    for (uint32_t word : {kStReader, kStWriter, kStCompute}) {
        const volatile uint32_t* gave = in(KM_CONTROL_STATE) + word;
        printf(" gave up %u in %u, command %u;", gave[0] & 0xFF, gave[0] >> 8 & 0xFF,
               gave[1]);
    }
    puts("");
    fflush(stdout);
    _exit(1);
}

enum { kOwn, kPort, kRead, kBarrier };  // a mover's waits, as the kernels' part
struct Pages { uint32_t reader, compute, writer, stuck, how; };

uint32_t give(uint32_t handler, uint32_t program, Pages pages = {}) {
    const uint32_t slot = ++sequence % kDepth;
    km_command_t line = {};
    line.sequence = line.land1 = line.land2 = line.land3 = sequence;
    line.hdr = make_hdr(handler, KM_FLAG_RESULT, slot) | program << 24;
    line.group = KM_GROUP_ALL(1);
    line.a0 = handler == KM_HANDLER_LOAD ? kRecords + program * kRecordBytes
                                         : 3 + 5 * program;
    line.a1 = 4 + 5 * program;
    line.a2 = pages.reader, line.a3 = pages.compute, line.a4 = pages.writer;
    line.a5 = pages.stuck, line.a6 = pages.how;
    if (handler == 1) {
        line.a7 = kBlocks + slot * 256, line.a8 = kBlockBytes | 1u << 16;
        line.a9 = sequence % 5 % 2;
        if (sequence % 7 % 2 != 0) {  // else an older sender's: read as it is asked for
            line.hdr |= KM_FLAG_BLOCK << 8;
        }
        for (uint32_t word = 0; word < kBlockBytes / 4; word++) {
            l1(line.a7)[word] = sequence;
        }
    }
    if (KM_ORDERED) {  // grid_store_left
        *in(KM_CONTROL_DONE + 16 * slot) = 0;
    }
    volatile uint32_t* to = in(KM_CONTROL_RING + slot * sizeof(line));
    for (uint32_t word = 16; word-- > 0;) {  // word 0 last
        to[word] = reinterpret_cast<const uint32_t*>(&line)[word];
    }
    return sequence;
}

bool ended(uint32_t number, uint32_t pages) {  // acknowledged, with its own sum
    volatile uint32_t* ack = l1(kAcks + number % kDepth * KM_ACK_STRIDE);
    if (!within([&] { return ack[0] == KM_ACK(number); })) {
        return said("a command did not end");
    }
    uint32_t sum = 0;
    for (uint32_t i = 0; i < pages; i++) {
        sum += page_word(number, i);
    }
    if (ack[1] != sum) {
        printf("%u for %u of %u pages: ", ack[1], sum, pages);
        return said("a command gave another's values");
    }
    return true;
}

bool left(uint32_t number) {
    const uint32_t magic = in(KM_CONTROL_STATE)[kStMagic];
    uint32_t live[KM_LIVE_ROLES];
    for (uint32_t role = 0; role < KM_LIVE_ROLES; role++) {
        live[role] = in(KM_CONTROL_LIVE)[kLvSequence + role];
    }
    return kmd_core_left(magic, kTag, live, number);
}

bool drained() {
    for (uint32_t cb = 0; cb < kClearBuffers; cb++) {
        if (shared->got[cb] != shared->freed[cb]) {
            return false;
        }
    }
    return true;
}

// `stuck` waits, is given up after `pause` us, wherever its kernels are by then, and
// left; `queued`: the next command is there before.
void given_up_and_on(uint32_t program, Pages stuck, bool queued, uint32_t pause) {
    const uint32_t number = give(1, program, stuck);
    const uint32_t next = queued ? give(1, program, {2, 2, 2, 0}) : 0;
    usleep(pause);
    if (l1(kAcks + number % kDepth * KM_ACK_STRIDE)[0] == KM_ACK(number)) {
        said("it does not wait");
    }
    in(KM_CONTROL_ABORT)[number % kDepth] = number;
    if (!within([&] { return left(number); })) {
        said("the command given up was not left");
    }
    in(KM_CONTROL_DONE + 16 * (number % kDepth))[kDoneAll] = number;  // grid_tell_left
    if (queued) {
        ended(next, 2);
    }
    for (uint32_t pages : {3, 1, 4, 2}) {
        ended(give(1, program, {pages, pages, pages, 0}), pages);
    }
    if (*in(KM_CONTROL_STOP) != 0 || !within(drained)) {
        said("the core stopped, or pages stayed");
    }
}

// Case `one` under the run's stop, or its own abort (`stop` false): who leaves.
struct Case {
    const char* name;
    Pages pages;
    bool fewer = false;  // a wrong program: the command behind it would make up for it
    bool read = false;   // stuck in a DRAM read: an abort does not end it
};

int ended_by(const Case& one, bool stop, std::atomic<int>& gone) {
    now = one.name;
    const uint32_t number = give(1, 0, one.pages);
    if (one.read && !within([] { return shared->lost.load(); })) {
        return said("it does not come to its read");
    }
    usleep(3000);
    if (one.pages.how == kBarrier) {  // held until DRAM answers, whatever is said
        in(KM_CONTROL_ABORT)[number % kDepth] = number;
        *in(KM_CONTROL_STOP) = 1;
        if (!within([&] { return gone == 4; })) {
            return said("the others stay");
        }
        usleep(1500000);  // two wait limits
        if (gone != 4) {
            return said("a plain barrier was left");
        }
        shared->lost = false;
    } else if (stop) {
        *in(KM_CONTROL_STOP) = 1;
    } else {  // its limit ends it, and the run with it
        in(KM_CONTROL_ABORT)[number % kDepth] = number;
        usleep(100000);
        if (left(number) || *in(KM_CONTROL_STOP) != 0) {
            return said("the abort ended it");
        }
        if (!within([] { return *in(KM_CONTROL_STOP) != 0; })) {
            return said("its limit did not end it");
        }
    }
    return within([&] { return gone == 5; }) ? 0 : said("they stay");
}

int main(int, char** given) {
    if (mmap((void*)(uintptr_t)kBlock, 1 << 20, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == MAP_FAILED) {
        return puts("no memory at the block's address"), 77;
    }
    shared = new ((void*)0x10090000u) Shared();
    Args movers = {};
    movers.control = kBlock, movers.cores = kCores, movers.dispatcher_coordinates = 1;
    movers.ack_base = kAcks, movers.ready_base = kReady, movers.tag = kTag;
    movers.workers = 1, movers.depth = kDepth, movers.wait_limit = 60000;
    std::copy(&movers.control, &movers.control + kArgs, shared->arguments[1]);
    const uint32_t compute[] = {kBlock, 0, movers.wait_limit, 0};
    std::copy(compute, compute + 4, shared->arguments[0]);
    *l1(kCores) = 1;
    for (uint32_t which = 0; which < 2; which++) {
        const uint32_t token[] = {kTokens + 64 * which, 16, 1, 16};  // one page
        std::copy(token, token + 4, shared->tokens[which]);
    }
    *l1(kBlock + kOverlayArea + kOverlaySwitch) = kSwitchNone;
    for (uint32_t program = 0; program < 2; program++) {
        volatile uint32_t* record = l1(kRecords + program * kRecordBytes);
        record[kRecordMask] = 7u << (3 + 5 * program);
        record[kRecordField] = program;
        for (uint32_t cb = 3 + 5 * program; cb < 6 + 5 * program; cb++) {
            volatile uint32_t* words = record + kRecordBuffers + 4 * cb;
            words[0] = kBuffers + 256 * cb, words[1] = 64 * kPages;
            words[2] = kPages, words[3] = 64;
        }
    }
    std::thread([] {
        for (auto* clock = (std::atomic<uint64_t>*)0x10080000u;; usleep(10)) {
            *clock += 1000;
        }
    }).detach();
    std::atomic<int> gone = 0;
    for (int cpu = 0; cpu < 5; cpu++) {
        void* library = dlopen(given[1 + cpu], RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            return puts(dlerror()), 2;
        }
        *(Shared**)dlsym(library, "shared") = shared;
        std::thread([&, kernel = (void (*)())dlsym(library, "begin")] {
            kernel();
            gone++;
        }).detach();
    }
    if (!within([] { return *l1(kReady) == KM_READY; })) {
        return said("the core is not ready");
    }
    const Case cases[] = {
        {"the reader waits, all pages taken", {2, 2, 2, kRoleReader + 1}},
        {"the reader waits, compute for its next page", {1, 2, 2, kRoleReader + 1}},
        {"the writer waits, all pages taken", {2, 2, 2, kRoleWriter + 1}},
        {"compute waits for a page never sent", {1, 2, 2, 0}, true},
        {"the writer waits for a page never sent", {2, 2, 3, 0}, true},
        {"pages stay before compute", {3, 1, 2, kRoleUnpack + 1}},
        {"pages stay before the writer", {3, 3, 1, kRoleWriter + 1}},
        {"the reader finds no room", {7, 1, 2, kRoleUnpack + 1}},
        {"compute is slow, the reader finds no room", {7, 7, 7, kRoleMath + 1}},
        {"pack finds no room", {6, 6, 1, kRoleWriter + 1}},
        {"nothing was sent", {0, 1, 1, 0}, true},
        {"the reader waits at a port", {2, 2, 2, kRoleReader + 1, kPort}},
        {"the writer waits at a port", {2, 2, 2, kRoleWriter + 1, kPort}},
        {"the reader waits for DRAM", {1, 2, 2, kRoleReader + 1, kRead}, true, true},
        {"the writer waits for DRAM", {2, 2, 2, kRoleWriter + 1, kRead}, true, true},
        {"the reader in a barrier", {1, 2, 2, kRoleReader + 1, kBarrier}, true, true},
        {"the writer in a barrier", {2, 2, 2, kRoleWriter + 1, kBarrier}, true, true},
    };
    if (given[6] != nullptr) {  // case given[7] alone, then given[6]: stop or abort
        now = "a load";
        ended(give(KM_HANDLER_LOAD, 0), 0);
        const bool stop = given[6] == std::string("stop");
        for (const auto& one : cases) {
            if (one.name == std::string(given[7])) {
                _exit(ended_by(one, stop, gone));
            }
        }
        return puts("no such case"), 3;
    }
    for (uint32_t round = 0; round < 12; round++) {
        const uint32_t program = round % 2;  // from round 1 on, after a switch
        now = "a load";
        ended(give(KM_HANDLER_LOAD, program), 0);
        ended(give(1, program, {4, 4, 4, 0}), 4);
        for (const auto& one : cases) {
            now = one.name;
            const bool queued = round % 4 >= 2;
            if (one.read || (queued && one.fewer)) {
                continue;
            }
            given_up_and_on(program, one.pages, queued, round < 4 ? 3000 : round * 20);
        }
    }
    give(KM_HANDLER_EXIT, 0);
    return within([&] { return gone == 5; }) ? (_exit(0), 0) : said("no end");
}
"""


@pytest.fixture(scope="module", params=(0, 1), ids=("any order", "ordered"))
def core(request, tmp_path_factory):
    """The dispatcher and the core's five CPUs, built once a form of run."""
    folder = tmp_path_factory.mktemp("core")
    return built(folder, OVERLAY, MAIN, 5, [f"KM_ORDERED={request.param}"])


def test_a_command_given_up_is_left_by_every_kernel(core):
    """Whoever waits: the next commands run, on their own pages, in both programs."""
    ran(core)


STOPPED = [
    "the reader waits, all pages taken",
    "the writer waits, all pages taken",
    "compute waits for a page never sent",
    "the writer waits for a page never sent",
    "the reader finds no room",
    "pack finds no room",
    "the reader waits at a port",
    "the writer waits at a port",
    "the reader waits for DRAM",
    "the writer waits for DRAM",
]


@pytest.mark.parametrize("case", STOPPED)
def test_a_stop_ends_every_kernel(core, case):
    """The run's stop, with a command stuck: all five end."""
    ran(core, "stop", case)


@pytest.mark.parametrize("mover", ("reader", "writer"))
def test_a_dram_read_that_does_not_land_ends_the_run_not_the_command(core, mover):
    """The command's abort leaves a mover in it, whose limit then stops the run."""
    ran(core, "abort", f"the {mover} waits for DRAM")


@pytest.mark.parametrize("mover", ("reader", "writer"))
def test_a_plain_barrier_is_left_by_nothing_but_its_landing(core, mover):
    """Neither the abort nor the stop: such a core is the host's to reset."""
    ran(core, "stop", f"the {mover} in a barrier")


UNREAD = """            if (!block_landed(0)) {
                hand_off_exit();
                return nullptr;
            }
"""


def test_an_unread_block_lands_on_the_next_one_if_no_one_waits_for_it(tmp_path):
    """Without the reader's wait before its next command: a block a handler left unread
    lands last, and the command behind it takes the wrong one's words."""
    core = built(
        tmp_path, OVERLAY, MAIN, 5, ["KM_ORDERED=1"], ("km_worker.hpp", UNREAD)
    )
    done = subprocess.run(core, capture_output=True, text=True, timeout=60)
    assert done.returncode != 0
    assert "a command gave another's values" in done.stdout
