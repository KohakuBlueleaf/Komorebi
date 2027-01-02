"""A line's last word as an X280 rank seals it (kmx_line.h, C) against the one the link
cores check it with (km_pages.hpp line_end, C++): the two folds agree on every line,
and no line of which a part is an older one's passes (no card)."""

import random
import re
import shutil
import subprocess

import pytest

from komorebi.program import thread as thread_module

NATIVE = thread_module.native.kmx_directory().parents[1]
PAGES = NATIVE / "include" / "komorebi" / "device" / "links" / "km_pages.hpp"

MAIN = r"""
#include <cstdint>
#include <cstdio>
extern "C" {
#include "kmx_line.h"
}
namespace km {
%s
}
int main() {
    uint32_t state = %du, line[16];
    for (int n = 0; n < 20000; n++) {
        for (int w = 0; w < 16; w++) {
            state = state * 1664525u + 1013904223u;
            line[w] = n %% 3 == 0 ? (state >> 28) : state;
        }
        const uint32_t number = n %% 5 == 0 ? (uint32_t)n : line[0];
        if (km::line_end(line, number) != kmx_line_end(line, number)) {
            std::printf("differ at %%d\n", n);
            return 1;
        }
    }
    // A line read as it lands over an older one: any of its four parts of 16 bytes
    // still the older one's, whose address differs from its own by its pages times a
    // power of two, as addresses of tensors do.
    for (uint32_t pages = 1; pages <= 512; pages++) {
        for (uint32_t other = 1; other <= 512; other += 1 + other / 8) {
            for (uint32_t shift = 0; shift < 22 && other != pages; shift++) {
                for (uint32_t way = 0; way < 2; way++) {
                    const uint32_t to = 0xf6adfe80u, by = (pages ^ other) << shift;
                    const uint32_t made[16] = {
                        447785u, 0xf6977e80u, 0x800u, 0u,
                        pages, 0xb000cu, to, 0x179bc0u,
                        1u, 0u, 1u, 0u,
                        0x300u, 0x1d4u, 0u, 0u
                    };
                    uint32_t old[16];
                    for (int w = 0; w < 16; w++) {
                        old[w] = made[w];
                    }
                    old[0] -= 512u;
                    old[1] -= by;
                    old[4] = other;
                    old[6] = way == 0 ? to ^ by : to - by;
                    const uint32_t end = km::line_end(made, made[0]);
                    for (int parts = 1; parts < 8; parts++) {
                        for (int w = 0; w < 16; w++) {
                            const bool is_old = w >= 4 && parts >> (w / 4 - 1) & 1;
                            line[w] = is_old ? old[w] : made[w];
                        }
                        const bool same = (parts & 1) == 0;  // the rest is alike
                        if (!same && km::line_end(line, made[0]) == end) {
                            std::printf("a torn line passes: %%u, %%u\n", other, pages);
                            return 1;
                        }
                    }
                }
            }
        }
    }
    std::printf("ok\n");
    return 0;
}
"""


def device_fold():
    """km_pages.hpp's kLineFirst / kLineLast and line_end, as the file has them."""
    text = PAGES.read_text()
    start = text.index("    constexpr uint32_t kLineFirst")
    tail = "        return check;\n    }\n"
    end = text.index(tail, start) + len(tail)
    fold = text[start:end]
    assert "inline uint32_t line_end" in fold
    return re.sub(r"#pragma GCC unroll \d+\n", "", fold)


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a C++ compiler")
def test_the_folds_agree_and_no_torn_line_passes(tmp_path):
    source = tmp_path / "fold.cpp"
    source.write_text(MAIN % (device_fold(), random.getrandbits(31)))
    exe = tmp_path / "fold"
    includes = [
        f"-I{NATIVE / 'include'}",
        f"-I{thread_module.native.kmx_directory()}",
    ]
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Werror", *includes, str(source), "-o", exe],
        check=True,
    )
    assert subprocess.run([exe], capture_output=True, text=True).stdout == "ok\n"
