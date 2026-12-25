"""A field of sums whose loop had no turn is zeros for what reads it after, whatever
the L1 held: the class's own compute kernel run on the host, a tile one number."""

import re
import shutil
import subprocess

import pytest
from chain_fixture import quiet
from class_reduce_arrival_fixture import tiles

import komorebi as km

STAND_IN = r"""
#include <stdint.h>
#include <stdio.h>

#include <initializer_list>
#define UNPACK(x)
struct km_command_t { uint32_t handler, rank, a3; };
struct Buffer { float page[64]; uint32_t size, read, write; };
inline Buffer buffers[32];
inline float dst[16];
inline bool adds;
inline float& page(uint32_t cb, uint32_t at) {
    return buffers[cb].page[at % buffers[cb].size];
}
inline void cb_push_back(uint32_t cb, uint32_t n);
inline void cb_pop_front(uint32_t cb, uint32_t n) { buffers[cb].read += n; }
inline void tile_regs_acquire() { for (float& tile : dst) tile = 0; }
inline void fill_tile(uint32_t at, float value) { dst[at] = value; }
inline void pack_reconfig_l1_acc(uint32_t on) { adds = on; }
inline void copy_tile(uint32_t cb, uint32_t at, uint32_t to) {
    dst[to] = page(cb, buffers[cb].read + at);
}
inline void matmul_block(uint32_t a, uint32_t b, uint32_t i, uint32_t j, uint32_t to,
                         ...) {
    dst[to] += page(a, buffers[a].read + i) * page(b, buffers[b].read + j);
}
template <bool placed = false>
inline void pack_tile(uint32_t from, uint32_t cb, uint32_t at = 0) {
    float& to = page(cb, buffers[cb].write + at);
    to = (adds ? to : 0) + dst[from];
}
template <typename... T> void nothing(T...) {}
#define compute_kernel_hw_startup nothing
#define reconfig_data_format nothing
#define reconfig_data_format_srca nothing
#define pack_reconfig_data_format nothing
#define matmul_block_init nothing
#define copy_init nothing
#define fill_tile_init nothing
#define tile_regs_commit nothing
#define tile_regs_wait nothing
#define tile_regs_release nothing
namespace km {
struct BufferPair { uint32_t mover_a, mover_b; };
struct Pattern {};
struct Arrival { uint32_t cb, pages, per; };
struct Send { bool root; };
constexpr Pattern pattern(const char*) { return {}; }
constexpr uint32_t kReduceTree = 1;
inline uint32_t handler(const km_command_t& command) { return command.handler; }
inline uint32_t first(const km_command_t&) { return 0; }
inline uint32_t block_half(BufferPair pair, Pattern, uint32_t) { return pair.mover_a; }
inline uint32_t slot_page(Arrival, uint32_t slot) { return slot; }
inline uint32_t digit_group(const km_command_t&, uint32_t me, uint32_t, uint32_t) {
    return me;
}
inline Send reduce_send(uint32_t me, uint32_t) { return {me == 0}; }
struct Compute {
    uint32_t rank;
    uint32_t me() { return rank; }
    bool wait_front(uint32_t, uint32_t) { return true; }
    bool reserve_back(uint32_t, uint32_t) { return true; }
    template <typename F> void run(F each);
};
template <typename F>  // a leaf of the tree: no arrival
bool reduce(Compute&, Arrival, uint32_t, uint32_t, F) { return true; }
}  // namespace km
"""
RUN = r"""
void cb_push_back(uint32_t cb, uint32_t n) {
    if (cb == kFieldPart) printf("%g\n", page(cb, buffers[cb].write));
    buffers[cb].write += n;
}
template <typename F> void km::Compute::run(F each) {
    for (Buffer& one : buffers) one.size = 1;
    buffers[kFieldPart].page[0] = 7;  // what the L1 held
    km_command_t command;
    while (scanf("%u %u %u", &command.handler, &command.rank, &command.a3) == 3) {
        rank = command.rank;
        for (const uint32_t cb : {kRead0.mover_a, kRead1.mover_a}) {
            buffers[cb] = {{1, 2, 3, 4, 5, 6}, 64, 0, 0};
        }
        each(command);
    }
}
int main() { kernel_main(); }
"""


class Sums(km.Program):
    part: km.L1[km.fp32, 1, 1, 32, 32]

    @km.tile_function
    def times(x, w):
        return x @ w

    @km.handler
    def written(self, x: km.Tensor, w: km.Tensor, y: km.Tensor, n: int):
        turns = self.rank * n
        for a, b in zip(
            km.Stream(x.tiles[0:1, 0:turns], block=1),
            km.Stream(w.tiles[0:turns, 0:1], block=1),
        ):
            self.part += self.times(a, b)
        y.tiles[self.rank : self.rank + 1, 0:1].write(self.part)

    @km.handler
    def reduced(self, x: km.Tensor, w: km.Tensor, y: km.Tensor, n: int):
        turns = self.rank * n
        for a, b in zip(
            km.Stream(x.tiles[0:1, 0:turns], block=1),
            km.Stream(w.tiles[0:turns, 0:1], block=1),
        ):
            self.part += self.times(a, b)
        whole = km.reduce(self.part, form="tree", group=4)
        if self.rank == self.leader:
            y.tiles[0:1, 0:1].write(whole)


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_a_sum_over_no_turn_is_zero_whatever_the_field_held(tmp_path):
    x, w, y = tiles(1, 6, 0x10000), tiles(6, 1, 0x20000), tiles(4, 1, 0x90000)
    built = Sums(l1=1 << 20, log=quiet, x=x, w=w, y=y).built.folder
    source = (built / "compute.cpp").read_text()
    for name in re.findall(r'#include "([\w/.]+/[\w.]+)"', source):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    (tmp_path / "stand_in.hpp").write_text(STAND_IN)
    (tmp_path / "run.cpp").write_text(source + RUN)
    (tmp_path / "sums.h").write_text((built / "sums.h").read_text())
    command = ["g++", "-std=c++20", "-include", "stand_in.hpp", "-I.", "run.cpp"]
    subprocess.run([*command, "-o", "run"], cwd=tmp_path, check=True)
    written, reduced = 1, 2
    cases = {  # (handler, rank, tiles a rank): the sum of the squares of 1 .. turns
        (written, 1, 0): 0,
        (written, 1, 2): 5,
        (reduced, 1, 0): 0,
        (reduced, 3, 1): 14,
        (written, 3, 0): 0,
        (reduced, 3, 2): 91,
        (reduced, 3, 0): 0,
    }
    text = "\n".join(" ".join(map(str, case)) for case in cases)
    ran = subprocess.run(
        ["./run"], cwd=tmp_path, input=text, capture_output=True, text=True, check=True
    )
    assert [float(line) for line in ran.stdout.split()] == list(cases.values())
