"""A command with KM_FLAG_AFTER in an ordered run: the reader hands it to the core's
other CPUs once every core has left the command before it, whoever that was for."""

import subprocess

from one_core import mover, ran

# Core 0 of four. Command 1 is another core's and not left yet; 2 is this core's.
PROGRAM = r"""
#include <sys/mman.h>
#include <chrono>
#include <cstdio>
#include "metal.h"
#define private public
#define protected public
#include "komorebi/device/km_worker.hpp"
Shared* shared;
constexpr uint32_t kControl = 0x10000000u, kDepth = 32;

int main(int count, char** given) {
    if (mmap((void*)(uintptr_t)kControl, 4 * kApart, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == MAP_FAILED ||
        mmap((void*)(uintptr_t)0x10080000u, 4096, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == MAP_FAILED) {
        return puts("no memory at the block's address"), 77;
    }
    static Shared all;
    shared = &all;
    km::Args movers = {};
    movers.control = kControl, movers.me = 0, movers.workers = 4, movers.row = 4;
    movers.depth = kDepth, movers.dispatcher_coordinates = 3 << 16;
    for (uint32_t i = 0; i < km::kArgs; i++) {
        shared->arguments[1][i] = (&movers.control)[i];
    }
    for (uint32_t cb : {29, 30}) {
        const uint32_t words[4] = {kControl + 0x70000 + cb * 64, 64, 1, 64};
        set_up(cb, words);
    }
    auto* ring = (km_command_t*)km::l1(kControl + KM_CONTROL_RING);
    for (uint32_t n : {1, 2}) {
        km_command_t line = {};
        line.sequence = line.land1 = line.land2 = line.land3 = n;
        line.hdr = km::make_hdr(1, n == 2 ? KM_FLAG_AFTER : 0, n);
        line.group = km::make_group(n == 1 ? 3 : 0, 1);
        ring[n] = line;
    }
    volatile uint32_t* left = km::l1(km::left_word(kControl, 1, kDepth));
    std::atomic<bool> told = false;
    std::thread last([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        told = true;
        *left = 1;
    });
    km::Reader reader;
    const km_command_t* got = reader.next();
    const bool waited = told;
    last.join();
    if (got == nullptr || got->sequence != 2 || shared->got[29] != 1) {
        return puts("the command was not handed on"), 1;
    }
    return waited ? 0 : (puts("handed on before 1 was left"), 1);
}
"""


def test_it_waits_for_the_command_before(tmp_path):
    ran(mover(tmp_path, PROGRAM, "KM_ORDERED=1"))


def test_without_the_flag_it_does_not(tmp_path):
    source = PROGRAM.replace("n == 2 ? KM_FLAG_AFTER : 0", "0")
    core = mover(tmp_path, source, "KM_ORDERED=1")
    done = subprocess.run(core, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "handed on before 1 was left" in done.stdout
