"""An ordered run's reader (km::look): every command of a core's own, in the order of
their numbers, however long it was busy while the ring went on."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]

PROGRAM = r"""
#define KM_RING_DEPTH_MAX 64
#include <cstdio>
#include <random>
#include <vector>
#include "komorebi/device/core/km_command.hpp"

int main() {
    std::mt19937 dice(7);
    const uint32_t depth = 64, open = 32, cores = 6;
    for (uint32_t first : {1u, 0xFFFFFF00u}) {
        km_command_t ring[depth] = {};
        std::vector<uint32_t> next(cores, first), took(cores, first), left(cores, 0);
        std::vector<std::vector<uint32_t>> want(cores), got(cores);
        uint32_t given = first;
        for (uint32_t turn = 0; turn < 200000; turn++) {
            // the oldest command some core has not passed: the window begins there
            uint32_t oldest = given;
            for (uint32_t core = 0; core < cores; core++) {
                if (left[core] != 0 && km::newer(oldest, took[core])) {
                    oldest = took[core];
                }
                for (uint32_t own : want[core]) {
                    if (got[core].size() < want[core].size() &&
                        own == want[core][got[core].size()] && km::newer(oldest, own)) {
                        oldest = own;
                    }
                }
            }
            if (given - oldest < open && dice() % 2) {
                const uint32_t from = dice() % cores;
                const uint32_t count = 1 + dice() % (cores - from);
                km_command_t line = {};
                line.sequence = line.land1 = line.land2 = line.land3 = given;
                line.hdr = km::make_hdr(1, 0, given % depth);
                line.group = km::make_group(from, count);
                ring[given % depth] = line;
                for (uint32_t core = from; core < from + count; core++) {
                    want[core].push_back(given);
                }
                given = km::sequence_after(given);
            }
            const uint32_t core = dice() % cores;
            if (left[core] != 0) {
                left[core]--;
                continue;
            }
            const km::Pass found = km::look(ring, next[core], depth, core);
            if (found.pick >= 0) {
                got[core].push_back(found.pick_sequence);
                took[core] = found.pick_sequence;
                next[core] = km::sequence_after(found.pick_sequence);
                left[core] = dice() % 50 == 0 ? 300 : dice() % 20;
            }
        }
        for (uint32_t core = 0; core < cores; core++) {
            if (got[core].size() + open < want[core].size() || got[core].size() < 500) {
                return printf("core %u stands at %zu of %zu\n", core, got[core].size(),
                              want[core].size()), 1;
            }
            for (size_t i = 0; i < got[core].size(); i++) {
                if (got[core][i] != want[core][i]) {
                    return printf("core %u took %u for %u\n", core, got[core][i],
                                  want[core][i]), 1;
                }
            }
        }
    }
    return 0;
}
"""


def test_a_busy_core_misses_no_command(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    source = tmp_path / "ordered.cpp"
    source.write_text(PROGRAM)
    include = ROOT / "src" / "komorebi_native" / "include"
    program = tmp_path / "ordered"
    subprocess.run(
        [compiler, "-std=c++17", "-O1", f"-I{include}", source, "-o", program],
        check=True,
    )
    ran = subprocess.run([program], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout
