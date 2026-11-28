"""A part whose header functions the persistent kernel also defines, built with the
cores' toolchain: the plain link binds its calls to the kernel's copies (refused as
calls out of the part); with link_symbols the part's own copies take them, and a
header's constant table the part holds read-only with the kernel's bytes passes."""

import subprocess

import pytest

from komorebi import _env
from komorebi.device import native
from komorebi.errors import ProgramError
from komorebi.program import overlay

FLAGS = ("-mcpu=tt-wh", "-mabi=ilp32")
HEADER = """
static constexpr unsigned kTable[4] = {3, 1, 4, 1};
#define ONCE __attribute__((noinline))
inline ONCE unsigned twice(unsigned x) { return 2 * x + kTable[x & 3]; }
ONCE unsigned thrice(unsigned x) { return 3 * x + kTable[x & 3]; }
"""
KERNEL = """
#include "header.hpp"
volatile unsigned sink;
int main() { sink = twice(sink) + thrice(sink); return 0; }
"""
PART = """
#include "header.hpp"
extern "C" __attribute__((section(".km_overlay_entry"), used))
unsigned km_overlay_entry(unsigned* p) { return twice(*p) + thrice(p[1]); }
"""


def recipe(tmp_path):
    """A writer's Recipe at Os for a stand-in kernel that holds the header's functions
    and table, in its text at Wormhole's NCRISC code address."""
    try:
        tree = native.metal_tree()
    except Exception:  # noqa: BLE001 (no tree: the test is skipped)
        pytest.skip("needs TT_METAL_HOME")
    gpp = _env.sfpi_bin(tree) / "riscv-tt-elf-g++"
    if not gpp.is_file():
        pytest.skip(f"needs {gpp.name}")
    (tmp_path / "header.hpp").write_text(HEADER)
    (tmp_path / "kernel.cpp").write_text(KERNEL)
    elf = tmp_path / "kernel.elf"
    subprocess.run(
        [str(gpp), *FLAGS, "-Os", "-nostdlib", "-std=c++17"]
        + ["-Wl,-Ttext=0xffc00000", "-Wl,-e,main", str(tmp_path / "kernel.cpp")]
        + ["-o", str(elf)],
        check=True,
    )
    cflags = (*FLAGS, "-flto", "-fno-exceptions", "-fno-rtti", "-std=c++17")
    lflags = (*FLAGS, "-flto", "-nostdlib")
    return overlay.Recipe(
        "ncrisc", elf, (str(gpp),), "Os", cflags, (f"-I{tmp_path}",), lflags, "Os", ()
    )


def links(made, obj, folder, symbols):
    """The part linked at its two bases, against the kernel's symbols from `symbols`
    (link_symbols') or the kernel's own."""
    folder.mkdir()
    out = []
    for base in (overlay.LINK_BASE, overlay.LINK_BASE + overlay.ALIGN):
        script, elf = folder / f"part-{base:x}.ld", folder / f"part-{base:x}.elf"
        script.write_text(overlay.SCRIPT.format(base=base, length=overlay.LINK_LENGTH))
        overlay.run(made.link_command(obj, script, elf, None, symbols))
        out.append(overlay.linked_facts(made, elf, base, ()))
    return out


@pytest.mark.tree
def test_a_part_calls_its_own_copies_of_the_kernel_s_header_functions(tmp_path):
    made = recipe(tmp_path)
    (tmp_path / "part.cpp").write_text(PART)
    obj = tmp_path / "part.o"
    overlay.run(made.compile_command(tmp_path / "part.cpp", obj, {}))
    kernel = overlay.elf_symbols(made, made.elf)
    own = overlay.own_functions(made, obj, kernel)
    assert own == ["_Z5twicej", "_Z6thricej"]
    plain = links(made, obj, tmp_path / "plain", None)
    assert "_Z6thricej" in {name for name, _ in plain[0].calls}
    with pytest.raises(ProgramError, match="outside the part"):
        overlay.check("own", "writer", *plain, overlay.persistent_facts(made))
    made_own = links(
        made, obj, tmp_path / "own", overlay.link_symbols(made, own, tmp_path)
    )
    assert made_own[0].calls == ()
    table = "_ZL6kTable"
    assert table in made_own[0].constants
    persistent = overlay.persistent_facts(made, made_own[0].constants)
    assert persistent.constants[table] == made_own[0].constants[table]
    overlay.check("own", "writer", *made_own, persistent)
