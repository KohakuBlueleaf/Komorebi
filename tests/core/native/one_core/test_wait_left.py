"""What a mover learns of the commands the other cores have left (km::wait_left), with
the answers of its row's first core landing late and out of order; and what one look
tells it (km::has_left)."""

import subprocess

from one_core import mover, ran

# Core 1, rows of two. Both movers wait for command 42, which not every core runs; then
# mover A for 41, which core 3 has not left. Mover B's answer ends A's first wait.
PROGRAM = r"""
#include <sys/mman.h>
#include <cstdio>
#include "metal.h"
int asks = 0;
void told();  // after every ask
void asking(uint64_t from, uint32_t to, uint32_t bytes) {
    noc_async_read(from, to, bytes);
    asks++;
    told();
}
#define noc_async_read asking
#include "komorebi/device/core/km_completion.hpp"
#undef noc_async_read
Shared* shared;
constexpr uint32_t kControl = 0x10000000u, kDepth = 32;
bool all_left_41 = false;

// The word of `sequence` in core `core`'s memory; core 1 sees its own at the address.
volatile uint32_t* word_of(uint32_t core, uint32_t sequence) {
    return at(km::left_word(kControl, sequence, kDepth) + (core ^ 1) * kApart);
}

void told() {
    if (asks == 1) {
        *word_of(1, 42) = 42;  // mover B's copy, before this answer
    }
    if (asks == 6) {
        *word_of(0, 41) = 41;
        all_left_41 = true;
    }
}

int main() {
    if (mmap((void*)(uintptr_t)kControl, 4 * kApart, PROT_READ | PROT_WRITE,
             MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == MAP_FAILED) {
        return puts("no memory at the block's address"), 77;
    }
    static Shared all;
    shared = &all;
    km::Args movers = {};
    movers.control = kControl, movers.me = 1, movers.workers = 4, movers.row = 2;
    movers.depth = kDepth, movers.dispatcher_coordinates = 3 << 16;
    for (uint32_t i = 0; i < km::kArgs; i++) {
        shared->arguments[1][i] = (&movers.control)[i];
    }
    for (uint32_t core = 0; core < 4; core++) {
        km::l1(kControl + KM_CONTROL_CORES)[core] = (core ^ 1) << 16;
        *word_of(core, 41) = 9, *word_of(core, 42) = 10;  // of the round before
    }
    *word_of(0, 42) = 42;
    const km::Core core(km::kRoleReader);
    km_command_t own = {};
    own.sequence = 43;
    if (!km::wait_left(core, own, 1) || asks != 1 || under_way.size() != 1) {
        return printf("42: %d asks, %zu under way\n", asks, under_way.size()), 1;
    }
    if (!km::wait_left(core, own, 2) || !all_left_41) {
        return printf("let in before 41 was left, after %d asks\n", asks), 1;
    }
    if (*word_of(1, 41) != 41 || *word_of(1, 42) != 42) {
        return printf("kept %u and %u\n", *word_of(1, 41), *word_of(1, 42)), 1;
    }
    return 0;
}
"""

# Instead of A's wait for 41: looks at it, the first with A's answer about 42 under way.
WAIT = "    if (!km::wait_left(core, own, 2) || !all_left_41) {"
LOOKS = r"""
    if (km::has_left(core, own, 2) || asks != 2 || !under_way.empty()) {
        return printf("41 left? %d asks, %zu under way\n", asks, under_way.size()), 1;
    }
    if (!km::has_left(core, own, 1) || asks != 2) {
        return printf("42, known here: %d asks\n", asks), 1;
    }
    *word_of(1, 40) = *word_of(0, 40) = 8;
    shared->lost = true;  // no read lands: a no, and no wait without end
    if (km::has_left(core, own, 3) || asks != 3) {
        return printf("40 left, with no answer? %d asks\n", asks), 1;
    }
    shared->lost = false;
    *word_of(0, 40) = 40;
    if (!km::has_left(core, own, 3) || asks != 4 || *word_of(1, 40) != 40) {
        return printf("40 not left? %d asks\n", asks), 1;
    }
    *word_of(0, 41) = 41;
    if (!km::has_left(core, own, 2) || asks != 5) {"""
LOOKING = PROGRAM.replace(WAIT, LOOKS)


def test_the_answer_to_another_wait_lets_no_one_in(tmp_path):
    ran(mover(tmp_path, PROGRAM, "KM_ORDERED=1"))


def test_it_would_if_its_number_were_not_looked_at(tmp_path):
    """The same without the slot's test: the answer about 42 lands last and stands for
    one about 41."""
    test = ("core/km_ordered.hpp", " == sequence || said == later")
    core = mover(tmp_path, PROGRAM, "KM_ORDERED=1", leave_out=test)
    done = subprocess.run(core, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "let in before 41 was left" in done.stdout


def test_a_look_asks_once_and_waits_for_no_one(tmp_path):
    assert LOOKING != PROGRAM
    ran(mover(tmp_path, LOOKING, "KM_ORDERED=1"))


def test_a_look_goes_by_the_number_too(tmp_path):
    test = ("core/km_ordered.hpp", "later == said || sequence == ")
    core = mover(tmp_path, LOOKING, "KM_ORDERED=1", leave_out=test)
    done = subprocess.run(core, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and "41 left?" in done.stdout
