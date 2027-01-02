"""The arithmetic of a command's number across its wrap, where 0 is left out, and of the
words that keep one for as long as a run lasts."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

PROGRAM = r"""
#include <cstdio>
#include <vector>
#include "komorebi/device/core/km_command.hpp"

// The numbers around the wrap by counting alone; each one's distances and its slot.
int main() {
    std::vector<uint32_t> numbers = {0xFFFFFF00u};
    while (numbers.size() < 600) {
        const uint32_t last = numbers.back();
        numbers.push_back(last == 0xFFFFFFFFu ? 1u : last + 1u);
    }
    for (size_t at = 64; at < numbers.size(); at++) {
        if (km::sequence_after(numbers[at - 1]) != numbers[at]) {
            return printf("after %u\n", numbers[at - 1]), 1;
        }
        for (uint32_t back = 1; back <= 64; back++) {
            if (km::sequence_before(numbers[at], back) != numbers[at - back]) {
                return printf("%u before %u\n", back, numbers[at]), 1;
            }
        }
    }
    for (uint32_t depth : {1u, 32u, 64u}) {
        for (size_t at = 0; at + 2 * depth < numbers.size(); at++) {
            size_t next = at + 1;
            while (numbers[next] % depth != numbers[at] % depth) {
                next++;
            }
            if (km::sequence_in_slot(numbers[at], depth) != numbers[next]) {
                return printf("%u: its slot of %u\n", numbers[at], depth), 1;
            }
        }
    }
    // a reader finds a command in a slot that no one used for more than half the count
    for (uint32_t number : {5u, 0x80000100u, 0xFFFFFFFFu}) {
        km_command_t ring[4] = {};
        km_command_t& line = ring[3];
        line.sequence = line.land1 = line.land2 = line.land3 = number;
        line.hdr = km::make_hdr(1, 0, 3);
        line.group = km::make_group(0, 1);
        uint32_t last[4] = {0, 0, 0, 3};
        if (km::scan(ring, last, 4, 0).pick != 3) {
            return printf("%u not found\n", number), 1;
        }
    }
    return 0;
}
"""

CHAIN = r"""
#include <cstdint>
#include <initializer_list>
#include <cstdio>
constexpr uint32_t kChainRecordsMax = 256;
CODE
int main() {
    for (uint32_t number : {1u, 1u << 23, 1u << 24, 0xFFFFFFFFu}) {
        for (uint32_t record : {0u, 7u, 254u}) {
            const uint32_t tag = chain_tag(number, record);
            bool wrong = chain_said(0, tag) || !chain_said(tag, tag) ||
                         !chain_said(tag + 1, tag);
            for (uint32_t ago : {1u, 100u, (1u << 22) + 1, (1u << 23) - 1}) {
                wrong |= chain_said(chain_tag(number - ago, 255), tag);
            }
            if (wrong) {
                return printf("command %u, record %u\n", number, record), 1;
            }
        }
    }
    return 0;
}
"""

# A record's marks word is a count, and none may be due: no tag's comparison.
MARKS = r"""
#include <cstdint>
#include <cstdio>
#define tt_l1_ptr
constexpr uint32_t kChainMarksDue = 0, kGaveNone = 0, kGaveLimit = 1, kGaveBadItem = 2;
constexpr uint32_t kStWriter = 0, kWhereData = 0, kWherePort = 0;
uint32_t words[3];  // the marks due of records 0 and 1, the marks that came
inline volatile uint32_t* chain_word(uint32_t at) { return words + at / 4; }
inline uint32_t chain_marks_at(uint32_t) { return 8; }
inline void invalidate_l1_cache() {}
struct Writer {
    struct Arguments { uint32_t wait_limit; };
    Arguments args() const { return {1}; }
    template <typename Ready>
    uint32_t poll_at(uint32_t, Ready ready, uint32_t) const {
        return ready() ? kGaveNone : kGaveLimit;
    }
    void gave_up(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) const {}
};
CODE
int main() {
    for (uint32_t due = 0; due < 4; due++) {
        for (uint32_t came = 0; came < 4; came++) {
            words[0] = 9, words[1] = due, words[2] = came;
            if (chain_marks_zero(Writer(), 1) != (came == due)) {
                return printf("%u marks of %u\n", came, due), 1;
            }
        }
    }
    return 0;
}
"""


def run(folder, source):
    (folder / "numbers.cpp").write_text(source)
    include = ROOT / "src" / "komorebi_native" / "include"
    build = ["g++", "-std=c++17", "-O1", f"-I{include}", str(folder / "numbers.cpp")]
    subprocess.run([*build, "-o", str(folder / "numbers")], check=True)
    return subprocess.run([folder / "numbers"], capture_output=True, text=True)


def test_numbers_around_the_wrap(tmp_path):
    ran = run(tmp_path, PROGRAM)
    assert ran.returncode == 0, ran.stdout


def test_a_chains_tags_say_nothing_of_an_older_chain(tmp_path):
    header = ROOT / "src/komorebi_native/include/komorebi/device/movement/km_chain.hpp"
    text = header.read_text()
    begin = text.index("inline uint32_t chain_tag(")
    end = text.index("}", text.index("inline bool chain_said(")) + 1
    ran = run(tmp_path, CHAIN.replace("CODE", text[begin:end]))
    assert ran.returncode == 0, ran.stdout


def test_a_record_that_waits_for_no_mark_goes_on(tmp_path):
    header = ROOT / "src/komorebi_native/include/komorebi/device/movement/km_chain.hpp"
    text = header.read_text()
    begin = text.index("template <typename Writer>\n    bool chain_marks_zero(")
    end = text.index("\n    }\n", begin) + 6
    ran = run(tmp_path, MARKS.replace("CODE", text[begin:end]))
    assert ran.returncode == 0, ran.stdout
