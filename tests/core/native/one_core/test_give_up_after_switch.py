"""A command given up after the group changed its program: the compute kernel leaves it,
takes the next load and runs again. The real compute kernel of a run of programs, its
three CPUs as threads, over a small stand-in for tt-metal's buffers and mailboxes."""

import pytest
from one_core import built, ran

# In the overlays' place: every program's part is this body.
OVERLAY = r"""
#pragma once
#include "../km_worker.hpp"
#define Overlay LoadedOverlay
#include "km_overlay_core.hpp"
#undef Overlay
namespace km {
    template <class Kernel>
    struct Overlay {
        const Kernel& compute;
        Overlay(const Kernel& kernel, uint32_t) : compute(kernel) {}
        bool load() { return true; }
        void call(const km_command_t& command) {  // handler 1: a page of buffer a0
            if (handler(command) == 1 && compute.wait_front(command.a0, 1)) {
                cb_pop_front(command.a0, 1);
            }
        }
    };
}
"""

# The rest of the core and the dispatcher: loads, commands, a deadline.
MAIN = r"""
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include "komorebi/device/overlays/km_overlay.hpp"
using namespace km;
constexpr uint32_t kBlock = 0x10000000u;
Shared* shared;
uint32_t sequence = 0, filled = 0;

uint32_t live(uint32_t word) { return l1(kBlock + KM_CONTROL_LIVE)[word]; }

template <class Ready>
bool within(Ready ready) {  // a second at most
    for (int i = 0; i < 10000; i++) {
        if (ready()) {
            return true;  // once is enough: it need not stay so
        }
        usleep(100);
    }
    return false;
}

uint32_t slot() { return sequence % 4; }

void give(uint32_t handler, uint32_t program, uint32_t buffer) {
    auto* job = reinterpret_cast<km_command_t*>(kBlock + KM_CONTROL_JOB);
    *job = {};
    job->sequence = job->land1 = job->land2 = job->land3 = ++sequence;
    job->hdr = make_hdr(handler, 0, slot()) | program << 24;
    job->a0 = buffer;
    l1(kBlock + KM_CONTROL_LIVE)[kLvSequence] = sequence;
    *l1(0x10070000u) = sequence;
    shared->got[kCbTokenCompute]++;
}

bool ended() {  // the mover's part of it, then compute's
    end_command(kBlock, kRoleReader, sequence, filled, kProducerReader, [](uint32_t c) {
        return shared->got[c].load();
    });
    return within([] {
        return l1(kBlock + KM_CONTROL_DONE + slot() * 16)[kDoneCompute] == sequence &&
            live(kLvFinished + kRoleUnpack) == sequence &&
            live(kLvFinished + kRolePack) == sequence;
    });
}

bool load(uint32_t program, uint32_t buffers) {  // as program_switch of the reader
    give(KM_HANDLER_LOAD, program, 0);
    volatile uint32_t* line = program_line(kBlock);
    if (!within([&] {
        const uint32_t* at = (const uint32_t*)line + kSwitchArrived;
        return at[1] == sequence && at[2] == sequence && at[3] == sequence;
    })) {
        return false;
    }
    for (uint32_t cb = 0; cb < kClearBuffers; cb++) {
        shared->got[cb] = shared->freed[cb] = 0;
        uint32_t* words = program_buffers(kBlock) + 4 * cb;
        words[0] = 0x4000, words[1] = 256, words[2] = 2, words[3] = 128;
    }
    line[kSwitchMask] = buffers;
    line[kSwitchGo] = sequence;
    return ended();
}

bool run(uint32_t program, uint32_t buffer) {
    give(1, program, buffer);
    filled |= 1u << buffer;
    l1(kBlock + KM_CONTROL_LIVE)[kLvProduces + kProducerReader] = filled;
    shared->got[buffer]++;
    return ended();
}

int said(const char* what) {
    const volatile uint32_t* gave = l1(kBlock + KM_CONTROL_STATE) + kStCompute;
    printf("%s at command %u; gave up: code %u in %u, command %u; stop %u, "
           "unpack waits in %u, math in %u, pack in %u\n", what, sequence,
           gave[0] & 0xFF, gave[0] >> 8 & 0xFF, gave[1],
           *l1(kBlock + KM_CONTROL_STOP), live(kLvWhere + kRoleUnpack),
           live(kLvWhere + kRoleMath), live(kLvWhere + kRolePack));
    fflush(stdout);
    _exit(1);
}

int main(int count, char** given) {
    if (mmap((void*)(uintptr_t)kBlock, 1 << 20, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == MAP_FAILED) {
        return puts("no memory at the block's address"), 77;
    }
    const bool dead = count > 4;  // the mover never ends the command given up
    const bool parked = count > 5;  // or a load finds a buffer that holds pages
    shared = new ((void*)0x10090000u) Shared();  // its addresses fit in 32 bits
    const uint32_t arguments[] = {kBlock, 0, 2000, 0};  // block, core, wait, idle
    std::copy(arguments, arguments + 4, shared->arguments[0]);
    const uint32_t token[] = {0x10070000u, 16, 1, 16};
    std::copy(token, token + 4, shared->tokens[0]);
    std::thread([] {
        for (auto* clock = (std::atomic<uint64_t>*)0x10080000u;; usleep(10)) {
            *clock += 1000;
        }
    }).detach();
    std::atomic<int> left = 0;
    for (int cpu = 0; cpu < 3; cpu++) {
        void* library = dlopen(given[1 + cpu], RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr) {
            return puts(dlerror()), 2;
        }
        *(Shared**)dlsym(library, "shared") = shared;
        std::thread([&, kernel = (void (*)())dlsym(library, "begin")] {
            kernel();
            left++;
        }).detach();
    }
    if (!load(0, 1 << 3) || !run(0, 3) || !run(0, 3)) {
        return said("the first program did not run");
    }
    if (!load(1, 1 << 8) || !run(1, 8)) {
        return said("the second program did not run");
    }
    if (parked) {
        give(KM_HANDLER_LOAD, 0, 0);
        usleep(5000);
        *l1(kBlock + KM_CONTROL_STOP) = 1;  // the run's stop
        return within([&] { return left == 3; }) ? (_exit(0), 0) : said("they stay");
    }
    give(1, 1, 8);  // no page of buffer 8 comes
    if (!within([] { return live(kLvWhere + kRoleUnpack) == kWhereCInput; })) {
        return said("it does not wait");
    }
    l1(kBlock + KM_CONTROL_ABORT)[slot()] = sequence;
    if (dead) {
        return within([&] { return left == 3; }) ? (_exit(0), 0)
                                                 : said("its CPUs did not end");
    }
    if (!ended()) {
        return said("the command given up was not left");
    }
    if (*l1(kBlock + KM_CONTROL_STOP) != 0) {
        return said("the core stopped");
    }
    if (!run(1, 8) || !load(0, 1 << 3) || !run(0, 3)) {
        return said("the next command did not run");
    }
    give(KM_HANDLER_EXIT, 0, 0);
    return within([&] { return left == 3; }) ? (_exit(0), 0) : said("no end");
}
"""


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    """The program and its three compute CPUs, built once."""
    return built(tmp_path_factory.mktemp("core"), OVERLAY, MAIN, 3)


def test_a_command_given_up_after_a_switch_is_left(core):
    """The first program's buffers are no part of what is cleared for the second's."""
    ran(core)


def test_every_cpu_ends_when_the_clear_gives_up(core):
    """Unpack alone clears: math and pack, which wait for its word, are told."""
    ran(core, "dead")


def test_every_cpu_ends_a_load_that_never_goes(core):
    """The reader waits for a buffer to be empty: a stop ends those parked behind it."""
    ran(core, "dead", "parked")
