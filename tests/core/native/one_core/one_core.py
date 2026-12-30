"""One Tensix core on the host: a run's real kernels, each CPU's a library and a thread,
over a small stand-in for what they take from tt-metal (buffers, mailboxes, the NoC)."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
NATIVE = ROOT / "src" / "komorebi_native"

# `shared` is what all see beside L1; CPU 0 to 2 compute, 3 and 4 the movers. A write
# lands at once; a read at its CPU's next look for its reads, the latest first.
METAL = r"""
#pragma once
#include <stdint.h>
#include <atomic>
#include <thread>
#include <type_traits>
#include <vector>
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
    uint32_t arguments[2][32];  // compute's, the movers'
    uint32_t tokens[2][4];      // buffers 29 and 30: address, bytes, pages, page bytes
    std::atomic<bool> lost;     // no read lands: DRAM that does not answer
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
template <class T> T get_arg_val(int i) { return shared->arguments[CPU > 2][i]; }
inline void set_up(uint32_t cb, const uint32_t* at) {
    interfaces[cb] = {at[1], at[0] + at[1], at[3], at[2], at[0], at[0], {0}};
}
inline void moved(uint32_t cb, uint32_t& pointer, uint32_t pages) {
    pointer += pages * interfaces[cb].fifo_page_size;
    pointer -= pointer >= interfaces[cb].fifo_limit ? interfaces[cb].fifo_size : 0;
}
inline uint16_t held(uint32_t cb) { return shared->got[cb] - shared->freed[cb]; }
inline void cb_wait_front(uint32_t, uint32_t) {}  // after the runtime's timed wait
inline void cb_reserve_back(uint32_t, uint32_t) {}
inline void cb_pop_front(uint32_t cb, uint32_t pages) {
#if CPU == 0
    interfaces[cb].tiles_acked += pages;
    moved(cb, interfaces[cb].fifo_rd_ptr, pages);
    shared->freed[cb] = interfaces[cb].tiles_acked;
#elif CPU > 2
    moved(cb, interfaces[cb].fifo_rd_ptr, pages);
    shared->freed[cb] += pages;
#endif
}
inline void cb_push_back(uint32_t cb, uint32_t pages) {
#if CPU == 2
    interfaces[cb].tiles_received += pages;
    moved(cb, interfaces[cb].fifo_wr_ptr, pages);
    shared->got[cb] = interfaces[cb].tiles_received;
#elif CPU > 2
    moved(cb, interfaces[cb].fifo_wr_ptr, pages);
    shared->got[cb] += pages;
#endif
}
template <bool read, bool write, bool tile, bool shift = true>
void setup_local_cb_read_write_interfaces(uint32_t* words, uint32_t, uint32_t mask) {
    for (uint32_t cb = 0; cb < 32; cb++) {
        if (mask >> cb & 1) {
            set_up(cb, words + 4 * cb);
        }
    }
}
#if CPU > 2
#define NUM_NOCS 2
#define MEM_L1_SIZE (1536 * 1024)
inline uint32_t noc_reads_num_issued[NUM_NOCS], noc_posted_writes_num_issued[NUM_NOCS];
inline uint32_t noc_nonposted_writes_num_issued[NUM_NOCS];
inline uint32_t noc_nonposted_writes_acked[NUM_NOCS];
inline uint32_t noc_nonposted_atomics_acked[NUM_NOCS];
#define TENSIX_CFG_BASE 0x100A0000u
#define RISCV_IC_INVALIDATE_InvalidateAll_ADDR32 0
inline bool cb_pages_available_at_front(uint32_t cb, uint32_t pages) {
    return held(cb) >= pages;
}
inline bool cb_pages_reservable_at_back(uint32_t cb, uint32_t pages) {
    return interfaces[cb].fifo_num_pages - held(cb) >= pages;
}
inline uint32_t get_write_ptr(uint32_t cb) { return interfaces[cb].fifo_wr_ptr; }
inline uint32_t get_read_ptr(uint32_t cb) { return interfaces[cb].fifo_rd_ptr; }
inline volatile uint32_t* at(uint64_t address) { return (volatile uint32_t*)address; }
constexpr uint64_t kApart = 0x200000;  // from one core's memory to the next, by its y
inline uint64_t get_noc_addr(uint32_t, uint32_t y, uint32_t address) {
    return address + y * kApart;
}
template <bool> uint64_t get_noc_addr_from_bank_id(uint32_t, uint32_t address) {
    return address;
}
template <bool> struct InterleavedAddrGen {
    uint32_t bank_base_address, page_size;
    uint64_t get_noc_addr(uint32_t page) const {
        return bank_base_address + page * page_size;
    }
};
struct Read {
    uint64_t from;
    uint32_t to, bytes;
};
inline std::vector<Read> under_way;  // this CPU's
inline void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    under_way.push_back({from, to, bytes});
}
inline void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    for (uint32_t i = bytes; i > 0; i -= 4) {  // an acknowledgement's word 0 last
        *at(to + i - 4) = *at(from + i - 4);
    }
}
inline uint32_t added(uint64_t to, uint32_t one) {
    return reinterpret_cast<std::atomic<uint32_t>*>(to)->fetch_add(one);
}
inline void noc_semaphore_inc(uint64_t to, uint32_t one) { added(to, one); }
constexpr uint8_t noc_index = 0, DM_DYNAMIC_NOC = 1, noc_mode = 0;
constexpr uint32_t write_at_cmd_buf = 0, NOC_UNICAST_WRITE_VC = 0, NOC_NODE_ID = 0;
constexpr uint32_t NOC_NODE_ID_MASK = 0, NOC_ADDR_NODE_ID_BITS = 6, NOC_RET_ADDR_LO = 0;
constexpr uint32_t MEM_NOC_ATOMIC_RET_VAL_ADDR = 4;
template <uint8_t, bool>
void noc_fast_atomic_increment(uint32_t, uint32_t, uint64_t to, uint32_t, uint32_t one,
                               uint32_t, bool, bool, uint32_t before) {
    *at(before) = added(to, one);
}
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) { return true; }
inline uint32_t NOC_CMD_BUF_READ_REG(uint32_t, uint32_t, uint32_t) { return 0; }
inline void NOC_CMD_BUF_WRITE_REG(uint32_t, uint32_t, uint32_t, uint32_t) {}
inline uint64_t NOC_XY_ADDR(uint32_t, uint32_t, uint32_t address) { return address; }
#define LANDED(name) inline bool name(uint32_t) { return true; }
inline bool ncrisc_noc_reads_flushed(uint32_t) {
    if (shared->lost) {
        return false;
    }
    if (!under_way.empty()) {
        const Read read = under_way.back();
        under_way.pop_back();
        for (uint32_t i = 0; i < read.bytes; i += 4) {
            *at(read.to + i) = *at(read.from + i);
        }
    }
    return under_way.empty();
}
inline void noc_async_read_barrier() {
    while (!ncrisc_noc_reads_flushed(0)) {
        std::this_thread::yield();
    }
}
LANDED(ncrisc_noc_nonposted_writes_sent)
LANDED(ncrisc_noc_nonposted_writes_flushed)
LANDED(ncrisc_noc_nonposted_atomics_flushed)
LANDED(ncrisc_dynamic_noc_reads_flushed)
LANDED(ncrisc_dynamic_noc_nonposted_writes_sent)
LANDED(ncrisc_dynamic_noc_nonposted_writes_flushed)
LANDED(ncrisc_dynamic_noc_nonposted_atomics_flushed)
#else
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
        while (shared->sent[CPU][to] - shared->read[CPU][to] >= 4) {  // full: it waits
            std::this_thread::yield();
        }
        shared->mail[CPU][to][shared->sent[CPU][to] % 4] = word;
        shared->sent[CPU][to]++;
    }
    inline uint32_t mailbox_read(uint32_t from) {
        while (shared->sent[from][CPU] == shared->read[from][CPU]) {
            std::this_thread::yield();
        }
        const uint32_t word = shared->mail[from][CPU][shared->read[from][CPU] % 4];
        shared->read[from][CPU]++;  // after the word is out: its place is free then
        return word;
    }
    inline uint32_t get_tile_l1_byte_address(uint32_t cb, uint32_t) {
        return interfaces[cb].fifo_rd_ptr;
    }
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
#endif
"""

NAMES = ("UNPACK", "MATH", "PACK", "reader", "writer")
ROLES = ("COMPILE_FOR_BRISC", "COMPILE_FOR_NCRISC")  # the movers' CPUs


def stood_in(folder):
    """`folder` with the stand-in for tt-metal's headers and a copy of Komorebi's, which
    it returns with the compiler."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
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
    return compiler, include


def mover(folder, source, *defines, leave_out=None):
    """[the program `source`]: C++ with main(), built as mover A's code with Komorebi's
    device headers (`leave_out` as in built); it sets `shared` itself."""
    compiler, include = stood_in(folder)
    if leave_out is not None:
        without(include, *leave_out)
    (folder / "main.cpp").write_text(source)
    flags = ["-std=c++17", "-O1", "-w", "-fpermissive", "-pthread", "-DCPU=3"]
    flags += ["-DCOMPILE_FOR_BRISC", *(f"-D{define}" for define in defines)]
    flags += [f"-I{folder}", f"-I{folder / 'include'}"]
    program = folder / "mover"
    subprocess.run([compiler, *flags, folder / "main.cpp", "-o", program], check=True)
    return [program]


def without(include, header, text):
    """Takes `text`, which `header` holds once, out of the copy in `include`: a test of
    what the kernels do without it."""
    path = include / "device" / header
    source = path.read_text()
    assert source.count(text) == 1, f"{header}: {text}"
    path.write_text(source.replace(text, ""))


def built(folder, overlay, main, cpus, defines=(), leave_out=None):
    """[the program `main`, a library a CPU of the first `cpus`]: a run's kernels, with
    `overlay` (C++) in the place of the overlays' header; `leave_out`: (header, text)
    for without()."""
    compiler, include = stood_in(folder)
    if leave_out is not None:
        without(include, *leave_out)
    (include / "device" / "overlays" / "km_overlay.hpp").write_text(overlay)
    (folder / "main.cpp").write_text(main)
    flags = [compiler, "-std=c++17", "-O1", "-w", "-fpermissive", "-pthread"]
    flags += [f"-D{define}" for define in ("KM_PROGRAM_SWITCH", *defines)]
    flags += [f"-I{folder}", f"-I{folder / 'include'}"]
    libraries = []
    for cpu, name in enumerate(NAMES[:cpus]):
        kernel = "compute" if cpu < 3 else name
        (folder / f"{name}.cpp").write_text(
            '#include "metal.h"\n#define SEEN __attribute__((visibility("default")))\n'
            'extern "C" {\nSEEN Shared* shared;\nSEEN void begin();\n}\n'
            f'#include "{NATIVE / "kernels" / "program" / f"{kernel}.cpp"}"\n'
            "void begin() {\n    set_up(29, shared->tokens[0]);\n"
            "    set_up(30, shared->tokens[1]);\n    kernel_main();\n}\n"
        )
        role = [f"-DCOMPILE_FOR_TRISC={cpu}", f"-DTRISC_{name}"]
        role = role if cpu < 3 else [f"-D{ROLES[cpu - 3]}"]
        here = [f"-DCPU={cpu}", *role, "-shared", "-fPIC", "-Wl,-Bsymbolic"]
        here += ["-fvisibility=hidden", "-fvisibility-inlines-hidden"]
        libraries.append(folder / f"{name}.so")
        command = [*flags, *here, folder / f"{name}.cpp", "-o", libraries[-1]]
        subprocess.run(command, check=True)
    here = ["-DCPU=0", "-DCOMPILE_FOR_TRISC=0", "-DTRISC_UNPACK", "-ldl"]
    here += [f"-I{NATIVE / 'x280' / 'kernel'}"]
    program = folder / "core"
    subprocess.run([*flags, folder / "main.cpp", "-o", program, *here], check=True)
    return [program, *libraries]


def ran(core, *more):
    done = subprocess.run([*core, *more], capture_output=True, text=True, timeout=60)
    if done.returncode == 77:
        pytest.skip(done.stdout)
    assert done.returncode == 0, done.stdout + done.stderr
