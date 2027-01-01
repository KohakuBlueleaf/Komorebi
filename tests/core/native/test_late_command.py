"""Which of the commands in flight the dispatcher finds late (slots_late): in an ordered
run the oldest alone, by the time since it became that."""

import subprocess
from pathlib import Path

import komorebi

NATIVE = Path(komorebi.__file__).parents[1] / "komorebi_native"

# What the dispatcher's headers name of the X280 runtime; slots_late calls none of it.
RUNTIME = r"""
#include <stdint.h>
#define NOC_2M_WINDOW_STRIDE 0u
#define NOC_ORDER_POSTED 0
typedef struct { int static_vc, static_vc_class, static_vc_buddy; } noc_tlb_2m_t;
uint64_t x280_mtime(void);
void x280_fence_ir(void), x280_fence_ow(void), x280_fence_iorw(void);
int x280_hart_stop_requested(), noc_verify_tlb_2m(), noc_clear_tlb_2m();
volatile void *noc_configure_tlb_2m_mcast(), *noc_configure_tlb_2m_ext();
"""

PROGRAM = r"""
#include <stdio.h>
#include "sources/completion.h"
static kmd_t dispatcher;
static void give(uint32_t slot, uint32_t sequence, uint64_t at, uint64_t whole) {
    dispatcher.busy |= 1ull << slot;
    dispatcher.slot_sequence[slot] = sequence;
    dispatcher.slot_submitted[slot] = at;
    dispatcher.slot_deadline[slot] = at + whole;
}
static void look(uint64_t now) { printf("%u ", slots_late(&dispatcher, now)); }
static void leave(uint32_t slot) { dispatcher.busy &= ~(1ull << slot); }
int main(void) {
    for (uint32_t ordered = 0; ordered < 2; ordered++) {
        dispatcher = (kmd_t){.bound = 8, .ordered = ordered};
        give(7, 0xFFFFFFFFu, 10, 100);  // the first; behind it the count goes round
        give(1, 1, 11, 100);
        give(2, 2, 12, 100);
        look(10), look(110), look(111);
        leave(7);                       // the first ended at its last moment
        look(112), look(212), look(213);
        dispatcher.slot_deadline[1] = ~0ull;  // being given up: nobody else is late
        look(400);
        dispatcher.slot_deadline[1] = 0;      // it did not leave
        look(401);
        leave(1);
        look(402), look(502), look(503);
        dispatcher.slot_lost[2] = 1;
        give(3, 3, 404, 100);
        look(504), look(505);
        puts("");
    }
}
"""


def test_the_oldest_command_alone_is_late(tmp_path):
    (tmp_path / "rt").mkdir()
    (tmp_path / "noc.h").write_text(RUNTIME)
    for name in ("rt/x280_hw.h", "rt/x280_idle.h", "x280_address_map.h"):
        (tmp_path / name).write_text("")
    (tmp_path / "late.c").write_text(PROGRAM)
    folders = tmp_path, NATIVE / "x280" / "kernel", NATIVE / "include"
    built = [f"-I{folder}" for folder in folders] + ["-o", str(tmp_path / "late")]
    command = ["gcc", "-std=gnu11", "-O2", "-w", str(tmp_path / "late.c"), *built]
    subprocess.run(command, check=True)
    told = subprocess.run([tmp_path / "late"], capture_output=True, text=True)
    apart, ordered = (
        [int(word) for word in line.split()] for line in told.stdout.splitlines()
    )
    none = 64  # KM_RING_SLOTS
    # The looks of PROGRAM, in its order. Apart, each command by its own submit.
    assert apart == [none, none, 7, 1, 1, 1, 2, 1, 2, 2, 2, 2, 2]
    # In order: 7 from its submit; 1 from the look that found it the oldest (112);
    # nobody while 1 is given up, 1 at once; 2 from 402; and lost, at once.
    assert ordered == [none, none, 7, none, none, 1, none, 1, none, none, 2, 2, 2]
