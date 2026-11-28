"""The overlay builder's checks (each refusal once, on made-up link facts), the host
declaration of overlays and slots, and the overlay area and budget the session writes.
No card and no compiler."""

import dataclasses
import re
import types
from pathlib import Path

import numpy as np
import pytest

from komorebi import OverlayError, Program, SlowCodeError
from komorebi.program import overlay
from komorebi.session import kernels as session_kernels

BASE = overlay.LINK_BASE
PERSISTENT = overlay.Persistent(
    text=(0x4000, 0x6000),
    symbols={
        "helper": (0x4100, "FUNC", "GLOBAL"),
        "noc_reads_num_issued": (0x9000, "OBJECT", "GLOBAL"),
        overlay.RESETS[0]: (0x9100, "OBJECT", "LOCAL"),
    },
)


def linked(base=BASE, **changes):
    """A part's link that passes every check, with `changes`."""
    made = overlay.Linked(
        base=base,
        entry=base,
        relocations=(),
        symbols={"km_overlay_entry": (base, "FUNC", "GLOBAL")},
        undefined=("noc_reads_num_issued",),
        extent=192,
        image=bytes(range(128)),
    )
    return dataclasses.replace(made, **changes)


def check(first=None, second=None, slot_bytes=256):
    first = first or linked()
    second = second or linked(BASE + overlay.ALIGN)
    overlay.check("mix", "reader", first, second, PERSISTENT, slot_bytes)


def test_a_good_part_passes():
    check()


def test_a_part_without_entry_is_refused():
    with pytest.raises(OverlayError, match="no entry km_overlay_entry"):
        check(linked(entry=None))


def test_a_part_with_relocations_is_refused():
    with pytest.raises(OverlayError, match="relocations left"):
        check(linked(relocations=(".rela.text",)))


def test_a_call_into_the_persistent_text_is_refused():
    with pytest.raises(OverlayError, match=r"calls \['helper'\]"):
        check(linked(undefined=("helper",)))


def test_a_call_to_a_memory_function_the_part_has_its_own_copy_of_passes():
    """A clear the compiler made a call to memset, in the kernel's text, takes the
    part's own copy (part_memory's names); a call to the kernel's helper is refused."""
    memset = {"memset": (0x4200, "FUNC", "GLOBAL")}
    persistent = dataclasses.replace(PERSISTENT, symbols=PERSISTENT.symbols | memset)
    names = ["U", "memset", "U", "helper"]  # gcc-nm -u's words
    memory = (("memcpy", "memset"), Path("libkm_part_memory.a"))
    assert overlay.undefined_outside(names, memory) == ["helper"]
    assert overlay.undefined_outside(names, None) == ["memset", "helper"]
    own = overlay.undefined_outside(["U", "memset"], memory)
    first, second = linked(undefined=own), linked(BASE + overlay.ALIGN, undefined=own)
    overlay.check("mix", "pack", first, second, persistent)
    refused = linked(undefined=overlay.undefined_outside(names, memory))
    with pytest.raises(OverlayError, match=r"calls \['helper'\] in the persistent"):
        overlay.check("mix", "pack", refused, second, persistent)


def test_a_call_out_of_the_linked_part_is_refused_naming_its_callee():
    """A call the compiler made at the link (a struct copy's memcpy), which the
    object's undefined names do not list."""
    with pytest.raises(OverlayError, match=r"calls \['memcpy at 0xffc02180'\] outside"):
        check(linked(calls=(("memcpy", 0xFFC02180),)))


DISASSEMBLY = """\
  100040:\t018000ef          \tjal\t100058 <__wrap_memcpy>
  100044:\tffb01097          \tauipc\tra,0xffb01
  100048:\tf7c080e7          \tjalr\t-132(ra) # ffc02180 <memcpy>
  10004c:\t37c006b7          \tlui\ta3,0x37c00
  100050:\t00c68067          \tjr\t12(a3) # 37c0000c <__tt_zone_meta_end+0x1c>
"""


def test_only_pc_relative_calls_out_of_the_part_are_its_calls(monkeypatch):
    """An auipc pair's call to memcpy leaves the part; a jump through an address set
    whole (lui) is the same at every link; a call inside the part stays."""
    monkeypatch.setattr(overlay, "run", lambda command: DISASSEMBLY)
    tools = types.SimpleNamespace(tool=lambda name: name)
    calls = overlay.calls_out(tools, "part.elf", BASE, BASE + 0x100)
    assert calls == (("memcpy", 0xFFC02180),)


def test_a_second_copy_of_runtime_state_is_refused():
    copy = {"noc_reads_num_issued": (BASE + 64, "OBJECT", "LOCAL")}
    with pytest.raises(OverlayError, match="its own copy of the runtime's state"):
        check(linked(symbols=linked().symbols | copy))


def test_a_reset_copy_of_library_state_passes():
    reset = {overlay.RESETS[0]: (BASE + 64, "OBJECT", "LOCAL")}
    check(linked(symbols=linked().symbols | reset))


TABLE = "_ZN6headerL6kStepsE"  # a header's constexpr table, in the part and the kernel


def constant_copy(part_bytes, kernel_bytes, read_only=True):
    """A part holding its own copy of the kernel's LOCAL table (read-only: in its
    .rodata, Linked.constants) and the kernel holding `kernel_bytes` of it."""
    copy = {TABLE: (BASE + 64, "OBJECT", "LOCAL")}
    held = {TABLE: part_bytes} if read_only else {}
    first, second = (
        linked(base, symbols=linked(base).symbols | copy, constants=held)
        for base in (BASE, BASE + overlay.ALIGN)
    )
    kernel = {TABLE: (0xFFB00900, "OBJECT", "LOCAL")}  # its .data: the runtime's script
    persistent = dataclasses.replace(
        PERSISTENT,
        symbols=PERSISTENT.symbols | kernel,
        constants={TABLE: kernel_bytes},
    )
    return first, second, persistent


def test_a_read_only_copy_of_the_kernel_s_bytes_is_not_state():
    overlay.check(
        "mix", "pack", *constant_copy(b"\1\0\0\0\3\0\0\0", b"\1\0\0\0\3\0\0\0")
    )


def test_a_read_only_copy_of_other_bytes_is_refused_saying_so():
    copy = constant_copy(b"\1\0\0\0\3\0\0\0", b"\1\0\0\0\4\0\0\0")
    with pytest.raises(OverlayError, match=rf"state \['{TABLE}'\].*bytes differ"):
        overlay.check("mix", "pack", *copy)


def test_a_writable_copy_is_refused_though_its_bytes_are_the_kernel_s():
    copy = constant_copy(b"\1\0\0\0", b"\1\0\0\0", read_only=False)
    with pytest.raises(OverlayError, match="its own copy of the runtime's state") as e:
        overlay.check("mix", "pack", *copy)
    assert "bytes differ" not in str(e.value)


def elf_sections(*sections):
    """A 32-bit ELF's header and section table, sections (type, flags, address,
    offset, size): as much as progbits reads."""
    data = bytearray(0x34 + 40 * len(sections))
    data[0x20:0x24] = (0x34).to_bytes(4, "little")  # e_shoff
    data[0x2E:0x32] = (40).to_bytes(2, "little") + len(sections).to_bytes(2, "little")
    for index, (kind, flags, address, offset, size) in enumerate(sections):
        words = np.array([0, kind, flags, address, offset, size], np.uint32)
        data[0x34 + 40 * index : 0x34 + 40 * index + 24] = words.tobytes()
    return bytes(data)


def test_a_read_only_section_is_loaded_and_not_writable():
    """.rodata (A) is read-only; .data and .got (WA) and .debug (no A) are not."""
    data = elf_sections(
        (1, 0x6, BASE, 0x100, 64),  # .text, AX
        (1, 0x2, BASE + 64, 0x140, 16),  # .rodata, A
        (1, 0x3, BASE + 80, 0x150, 8),  # .data, WA
        (8, 0x3, BASE + 88, 0x158, 4),  # .bss, NOBITS
        (1, 0x0, 0, 0x160, 32),  # .debug_info
    )
    assert overlay.progbits(data, read_only=True) == [
        (BASE, 0x100, 64),
        (BASE + 64, 0x140, 16),
    ]
    assert len(overlay.progbits(data)) == 4


NM = """\
00000000 T km_overlay_entry
00000000 T _ZN7ckernel6packer4stepEv
00000000 W _ZN7ckernel6packer5stallEv
00000000 t _ZL5local
00000000 W _ZN7ckernel11throttle_ptrE
00000000 T _Z9own_helperv
00000000 R _ZN6headerL6kStepsE
"""


def test_own_functions_are_the_part_s_functions_the_kernel_has_as_functions(
    monkeypatch,
):
    """A part's strong and weak copies of the kernel's global or weak functions; never
    a data name (gcc-nm prints W for a weak variable too), a function only the part
    defines, or one the kernel holds local."""
    kernel = {
        "_ZN7ckernel6packer4stepEv": (0x8000, "FUNC", "GLOBAL"),
        "_ZN7ckernel6packer5stallEv": (0x8100, "FUNC", "WEAK"),
        "_ZL5local": (0x8200, "FUNC", "LOCAL"),
        "_ZN7ckernel11throttle_ptrE": (0xFFB00010, "OBJECT", "WEAK"),
        "_ZN6headerL6kStepsE": (0xFFB00900, "OBJECT", "LOCAL"),
    }
    monkeypatch.setattr(overlay, "run", lambda command: NM)
    tools = types.SimpleNamespace(tool=lambda name: name)
    assert overlay.own_functions(tools, "part.o", kernel) == [
        "_ZN7ckernel6packer4stepEv",
        "_ZN7ckernel6packer5stallEv",
    ]


def test_with_no_own_functions_the_link_is_the_one_before(tmp_path):
    """No name: no copy of the kernel's symbols, and the link reads the kernel's own
    ELF, word for word as before; with a copy, only its --just-symbols changes."""
    recipe = overlay.Recipe(
        "trisc2",
        Path("/k/trisc2.elf"),
        ("riscv-tt-elf-g++",),
        "O3",
        (),
        (),
        ("-flto", "-Tkernel_trisc2.ld", "-Wl,--emit-relocs"),
        "O3",
        (),
    )
    assert overlay.link_symbols(recipe, [], tmp_path) is None
    memory = (("memset",), Path("libkm_part_memory.a"))
    before = [
        "riscv-tt-elf-g++",
        "-O3",
        "-flto",
        "-Tpart.ld",
        "-Wl,--just-symbols=/k/trisc2.elf",
        "-Wl,--wrap=memset",
        "part.o",
        "libkm_part_memory.a",
        "-o",
        "part.elf",
    ]
    assert recipe.link_command("part.o", "part.ld", "part.elf", memory) == before
    assert recipe.link_command("part.o", "part.ld", "part.elf", memory, None) == before
    copy = recipe.link_command("part.o", "part.ld", "part.elf", memory, "s.elf")
    assert copy == [w.replace("/k/trisc2.elf", "s.elf") for w in before]


def test_a_part_larger_than_its_slot_is_refused():
    with pytest.raises(OverlayError, match="do not fit its slot of 128 bytes"):
        check(slot_bytes=128)


def test_two_links_that_differ_are_refused():
    moved = linked(BASE + overlay.ALIGN, image=bytes(range(1, 129)))
    with pytest.raises(OverlayError, match="not position-independent"):
        check(second=moved)


DEVICE = Path(__file__).parents[4] / "src/komorebi_native/include/komorebi/device"


def test_the_device_headers_clear_the_put_structs_a_field_at_a_time():
    """A block clear of PutRings or PutRun (`rings{}`, `= {}`) may compile to a
    memset call: a jal to the firmware's memset, whose offset differs at each link
    of an overlay part (a split card's page-link code took one: `not
    position-independent`). put_rings_clear and put_run_clear clear them instead."""
    block = re.compile(r"\bPut(Rings|Run)\s+\w+\s*(=\s*)?\{\s*\}")
    found = [
        f"{path.name}:{number}"
        for path in sorted(DEVICE.rglob("*.hpp"))
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if block.search(line.split("//")[0])
    ]
    assert found == []


@pytest.fixture
def kernels(tmp_path):
    """A program folder: three kernels of the kernel form, a header with handler and
    overlay numbers, and two overlays (one with reader and compute parts)."""
    for name in ("reader", "writer", "compute"):
        (tmp_path / f"{name}.cpp").write_text("")
    (tmp_path / "parts.h").write_text(
        "constexpr uint32_t kHandlerRun = 1;\n"
        "constexpr uint32_t kOverlayMix = 1;\n"
        "constexpr uint32_t kOverlayScaleTiles = 2;\n"
    )
    for name, parts in (("mix", ("reader",)), ("scale", ("reader", "compute"))):
        (tmp_path / name).mkdir()
        for part in parts:
            (tmp_path / name / f"{part}.cpp").write_text("")
    return tmp_path


def test_an_overlay_takes_its_number_from_the_header(kernels):
    program = Program("p", kernels=kernels, handlers=kernels / "parts.h")
    program.overlay("mix", kernels / "mix").overlay("scale_tiles", kernels / "scale")
    assert program.overlays["mix"].number == 1
    assert program.overlays["scale_tiles"].number == 2
    assert program.overlays["scale_tiles"].parts() == [
        ("reader", "reader"),
        ("compute", "unpack"),
        ("compute", "math"),
        ("compute", "pack"),
    ]


def test_an_overlay_without_number_or_with_a_taken_one_is_refused(kernels):
    program = Program("p", kernels=kernels, handlers=kernels / "parts.h")
    with pytest.raises(ValueError, match="no kOverlay constant"):
        program.overlay("other", kernels / "mix")
    program.overlay("mix", kernels / "mix")
    with pytest.raises(ValueError, match="number 1 is taken by mix"):
        program.overlay("again", kernels / "scale", number=1)
    with pytest.raises(ValueError, match="not in 1.."):
        program.overlay("big", kernels / "scale", number=64)
    with pytest.raises(FileNotFoundError, match="holds no reader.cpp"):
        program.overlay("none", kernels / "nowhere", number=3)


def test_slots_default_to_one_per_overlay_and_are_checked(kernels):
    overlays = [
        overlay.declare("mix", kernels / "mix", 1),
        overlay.declare("scale", kernels / "scale", 2),
    ]
    assert overlay.Slots().of("reader", overlays) == (2, None)
    assert overlay.Slots().of("compute", overlays) == (1, None)
    assert overlay.Slots(1, {"reader": 512}).of("reader", overlays) == (1, 512)
    assert overlay.Slots(5).of("reader", overlays) == (5, None)  # the L1 decides
    with pytest.raises(ValueError, match="slots: 0"):
        overlay.Slots(0).of("reader", overlays)
    with pytest.raises(ValueError, match="a multiple of 64"):
        overlay.Slots(1, 100).of("reader", overlays)


def test_the_area_holds_the_table_and_the_slots():
    c = overlay.constants()
    built = overlay.Built(
        images={(1, "reader"): bytes(128), (2, "reader"): bytes(256)},
        slots={"reader": (2, 256)},
    )
    rows, placed = overlay.dram_rows(built, 0, 8)
    assert rows.shape == (2 * c["kOverlayBanks"], 64)
    words = overlay.area_words(built, placed, 0x1000, 1024, 0x20000)
    assert words[c["kOverlayCount"]] == 3
    assert words[c["kOverlayBase"]] == 0x20000
    assert words[c["kOverlaySlots"]] == 2
    assert words[c["kOverlaySlotBytes"]] == 256
    entry = (c["kOverlayTable"] + 8 * c["kOverlayParts"] * 2) // 4
    # image 1's copies are pages 8 to 15: one page into each bank
    assert list(words[entry : entry + 2]) == [0x1000 + 1024, 256]
    assert np.count_nonzero(words[c["kOverlayBase"] + 1 : c["kOverlayBase"] + 5]) == 0
    second = (c["kOverlayRecords"] + 16) // 4  # the reader's slot 1: its address
    assert words[second + c["kOverlayAddress"]] == 0x20000 + 256


def test_the_budget_table_says_whether_it_fits():
    table, fits = overlay.budget(1000, [("slots: reader, 2 x 256 B", 512)])
    assert fits and "512 B of 1,000 B" in table
    assert not overlay.budget(500, [("slots", 512)])[1]


def test_slots_are_the_first_buffer_and_end_below_the_line():
    line = session_kernels.L1_FAST_CODE
    used = {0, 1, 2, 30}
    assert session_kernels.slot_area(0x1B480, 4801, used, False) == (0x1B480, 4864, 29)
    with pytest.raises(SlowCodeError):
        session_kernels.slot_area(line - 4800, 4801, used, False)
    assert session_kernels.slot_area(line - 4800, 4801, used, True)[1] == 4864
    # a base 32 bytes past a line (a Wormhole's): the buffers above start on a line
    assert session_kernels.slot_area(105824, 4801, used, False)[:2] == (105824, 4832)
