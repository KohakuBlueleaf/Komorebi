"""A command with KM_FLAG_AFTER in an ordered run: the reader hands it to the core's
other CPUs once every core has left the command before it, whoever that was for, also
where the count of commands goes round and where a slot's word is very old."""

import subprocess

import pytest
from one_core import mover, ran

# Core 0 of four. The first command is another core's and not left yet; the second is
# this core's. The word of the first's slot tells of a command OLD before it.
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
    const uint32_t first = KM_SEQUENCE_FIRST, second = km::sequence_after(first);
    for (uint32_t n : {first, second}) {
        km_command_t line = {};
        line.sequence = line.land1 = line.land2 = line.land3 = n;
        line.hdr = km::make_hdr(1, n == second ? KM_FLAG_AFTER : 0, n % kDepth);
        line.group = km::make_group(n == first ? 3 : 0, 1);
        ring[n % kDepth] = line;
    }
    volatile uint32_t* left = km::l1(km::left_word(kControl, first, kDepth));
    *left = first - OLD;
    std::atomic<bool> told = false;
    std::thread last([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        told = true;
        *left = first;
    });
    km::Reader reader;
    const km_command_t* got = reader.next();
    const bool waited = told;
    last.join();
    if (got == nullptr || got->sequence != second || shared->got[29] != 1) {
        return puts("the command was not handed on"), 1;
    }
    return waited ? 0 : (puts("handed on before the first was left"), 1);
}
"""


@pytest.mark.parametrize("first", ["1u", "0xFFFFFFE0u", "0xFFFFFFFFu"])
@pytest.mark.parametrize("old", ["32u", "0x80000020u", "0xFFFFFF80u"])
def test_it_waits_for_the_command_before(tmp_path, first, old):
    defines = "KM_ORDERED=1", f"KM_SEQUENCE_FIRST={first}", f"OLD={old}"
    ran(mover(tmp_path, PROGRAM, *defines))


def test_without_the_flag_it_does_not(tmp_path):
    source = PROGRAM.replace("n == second ? KM_FLAG_AFTER : 0", "0")
    core = mover(tmp_path, source, "KM_ORDERED=1", "OLD=32u")
    done = subprocess.run(core, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "handed on before the first was left" in done.stdout
