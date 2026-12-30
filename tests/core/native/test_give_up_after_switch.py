"""A command given up after the group changed its program: the compute kernel leaves it,
takes the next load and runs again. The real compute kernel of a run of programs, its
three CPUs as threads, over a small stand-in for tt-metal's buffers and mailboxes."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "src" / "komorebi_native"

# What the kernel takes from tt-metal; `shared` is the core's memory that all CPUs see.
METAL = r"""
#pragma once
#include <stdint.h>
#include <atomic>
#include <thread>
#include <type_traits>
typedef unsigned int uint;
#define tt_l1_ptr
#define tt_reg_ptr
#define FORCE_INLINE inline
#define NUM_CIRCULAR_BUFFERS 32
#define RISCV_DEBUG_REG_WALL_CLOCK_L 0x10080000u
struct LocalCBInterface {
    uint32_t fifo_size, fifo_limit, fifo_page_size, fifo_num_pages;
    uint32_t fifo_rd_ptr, fifo_wr_ptr;
    union {
        uint32_t tiles_acked_received_init;
        struct {
            uint16_t tiles_acked, tiles_received;
        };
    };
};
struct Shared {
    std::atomic<uint32_t> got[32], freed[32];  // the counters of the buffers
    std::atomic<uint32_t> mail[3][3][4], sent[3][3], read[3][3];
};
extern "C" Shared* shared;
inline LocalCBInterface interfaces[32];
inline LocalCBInterface& get_local_cb_interface(uint32_t cb) { return interfaces[cb]; }
inline volatile uint32_t* get_cb_tiles_received_ptr(uint32_t cb) {
    return reinterpret_cast<volatile uint32_t*>(&shared->got[cb]);
}
inline volatile uint32_t* get_cb_tiles_acked_ptr(uint32_t cb) {
    return reinterpret_cast<volatile uint32_t*>(&shared->freed[cb]);
}
inline void invalidate_l1_cache() { std::this_thread::yield(); }
template <class T> T get_arg_val(int i) {
    constexpr uint32_t given[] = {0x10000000u, 0, 2000, 0};  // block, core, wait, idle
    return given[i];
}
inline void cb_wait_front(uint32_t, uint32_t) {}
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline void cb_pop_front(uint32_t cb, uint32_t pages) {
#if defined(TRISC_UNPACK)
    interfaces[cb].tiles_acked += pages;
    shared->freed[cb] = interfaces[cb].tiles_acked;
#endif
}
template <bool read, bool write, bool tile, bool shift = true>
void setup_local_cb_read_write_interfaces(uint32_t* words, uint32_t, uint32_t mask) {
    for (uint32_t cb = 0; cb < 32; cb++) {
        const uint32_t* at = words + 4 * cb;
        if (mask >> cb & 1) {
            interfaces[cb] = {at[1], at[0] + at[1], at[3], at[2], at[0], at[0], {0}};
        }
    }
}
inline uint32_t unp_cfg_context, pack_sync_tile_dst_ptr, math_sync_tile_dst_index;
inline uint32_t gl_alu_format_spec_reg;
namespace ckernel {
    inline volatile uint32_t *pc_buf_base, *regfile, *mailbox_base[4];
    namespace math {
        inline void _invalidate_src_zero_flag_state_() {}
    }
    enum ThreadId { UnpackThreadId, MathThreadId, PackThreadId };
    inline uint32_t reg_read(uint32_t at) {
        return *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(at));
    }
    inline void mailbox_write(uint32_t to, uint32_t word) {
        shared->mail[CPU][to][shared->sent[CPU][to] % 4] = word;
        shared->sent[CPU][to]++;
    }
    inline uint32_t mailbox_read(uint32_t from) {
        while (shared->sent[from][CPU] == shared->read[from][CPU]) {
            std::this_thread::yield();
        }
        return shared->mail[from][CPU][shared->read[from][CPU]++ % 4];
    }
    inline uint32_t get_tile_l1_byte_address(uint32_t, uint32_t) { return 0x10070000u; }
}
#define UNPACK(x)
#define MATH(x)
#define PACK(x)
#if CPU == 0
#undef UNPACK
#define UNPACK(x) x
#elif CPU == 1
#undef MATH
#define MATH(x) x
#else
#undef PACK
#define PACK(x) x
#endif
"""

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
#include <cstdio>
#include "komorebi/device/overlays/km_overlay.hpp"
using namespace km;
constexpr uint32_t kBlock = 0x10000000u;
Shared* shared;
uint32_t sequence = 0, filled = 0;

uint32_t live(uint32_t word) { return l1(kBlock + KM_CONTROL_LIVE)[word]; }

template <class Ready>
bool within(Ready ready) {  // a second at most
    for (int i = 0; i < 10000 && !ready(); i++) {
        usleep(100);
    }
    return ready();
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
        std::thread([&, kernel = (void (*)())dlsym(library, "kernel_main")] {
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
    usleep(5000);
    if (live(kLvWhere + kRoleUnpack) != kWhereCInput) {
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
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    folder = tmp_path_factory.mktemp("core")
    for name in (
        "api/compute/cb_api.h",
        "api/compute/common.h",
        "api/compute/compute_kernel_api.h",
        "api/compute/compute_kernel_hw_startup.h",
        "api/dataflow/dataflow_api.h",
        "internal/circular_buffer_init.h",
        "cmath_common.h",
    ):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text('#include "metal.h"\n')
    (folder / "metal.h").write_text(METAL)
    include = folder / "include" / "komorebi"
    shutil.copytree(NATIVE / "include" / "komorebi", include)
    (include / "device" / "overlays" / "km_overlay.hpp").write_text(OVERLAY)
    (folder / "main.cpp").write_text(MAIN)
    flags = [compiler, "-std=c++17", "-O1", "-w", "-fpermissive", "-pthread"]
    flags += ["-DKM_PROGRAM_SWITCH"]
    flags += [f"-I{folder}", f"-I{folder / 'include'}"]
    cpus = []
    for cpu, name in enumerate(("UNPACK", "MATH", "PACK")):
        cpus.append(folder / f"{name.lower()}.so")
        kernel = folder / f"{name.lower()}.cpp"
        kernel.write_text(
            '#include "metal.h"\n#define SEEN __attribute__((visibility("default")))\n'
            'extern "C" {\nSEEN Shared* shared;\nSEEN void kernel_main();\n}\n'
            f'#include "{NATIVE / "kernels" / "program" / "compute.cpp"}"\n'
        )
        here = [
            f"-DCPU={cpu}",
            f"-DCOMPILE_FOR_TRISC={cpu}",
            f"-DTRISC_{name}",
            "-shared",
            "-fPIC",
        ]
        here += ["-Wl,-Bsymbolic", "-fvisibility=hidden", "-fvisibility-inlines-hidden"]
        subprocess.run([*flags, *here, kernel, "-o", cpus[-1]], check=True)
    program = folder / "core"
    here = ["-DCPU=0", "-DCOMPILE_FOR_TRISC=0", "-DTRISC_UNPACK", "-ldl"]
    subprocess.run([*flags, folder / "main.cpp", "-o", program, *here], check=True)
    return [program, *cpus]


def ran(core, *more):
    done = subprocess.run([*core, *more], capture_output=True, text=True, timeout=60)
    if done.returncode == 77:
        pytest.skip(done.stdout)
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_command_given_up_after_a_switch_is_left(core):
    """The first program's buffers are no part of what is cleared for the second's."""
    ran(core)


def test_every_cpu_ends_when_the_clear_gives_up(core):
    """Unpack alone clears: math and pack, which wait for its word, are told."""
    ran(core, "dead")


def test_every_cpu_ends_a_load_that_never_goes(core):
    """The reader waits for a buffer to be empty: a stop ends those parked behind it."""
    ran(core, "dead", "parked")
