"""A command's end leaves the page count of every buffer its kernel fills, and of no
other (km::end_command): a give-up's clear takes them from there."""

import pytest
from one_core import mover, ran

PROGRAM = r"""
#include <sys/mman.h>
#include <cstdio>
#include <random>
#include "komorebi/device/core/km_core.hpp"
Shared* shared;
constexpr uint32_t kBlock = 0x10000000u;  // a word holds an address of L1

int main() {
    if (mmap((void*)(uintptr_t)kBlock, 1 << 20, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == MAP_FAILED) {
        return puts("no memory at the block's address"), 77;
    }
    std::mt19937 dice(7);
    const uint32_t all = (1u << km::kClearBuffers) - 1;
    for (uint32_t turn = 0; turn < 20000; turn++) {
        uint32_t mask = dice() & dice() & dice() & all;
        if (turn < 32) {  // each alone, none, all
            mask = turn < km::kClearBuffers ? 1u << turn : turn == 30 ? 0 : all;
        }
        volatile uint16_t* table = km::ends(kBlock, 1, turn);
        for (uint32_t cb = 0; cb < 32; cb++) {
            table[cb] = 7;
        }
        uint32_t asked = 0;
        km::end_command(kBlock, km::kRoleReader, turn, mask, 1, [&](uint32_t cb) {
            asked |= 1u << cb;
            return 0x10000u + 100 + cb;
        });
        for (uint32_t cb = 0; cb < 32; cb++) {
            if (table[cb] != ((mask >> cb & 1) ? 100 + cb : 7)) {
                return printf("buffer %u of %x: %u\n", cb, mask, table[cb]), 1;
            }
        }
        if (asked != mask) {
            return printf("asked for %x, not %x\n", asked, mask), 1;
        }
    }
    return 0;
}
"""


@pytest.mark.parametrize("chip", ([], ["ARCH_WORMHOLE"]), ids=("blackhole", "wormhole"))
def test_the_end_counts_the_buffers_a_kernel_fills(tmp_path, chip):
    """Whatever set of them, with each chip's way of finding a bit."""
    ran(mover(tmp_path, PROGRAM, *chip))
