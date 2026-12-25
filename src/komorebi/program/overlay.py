"""Overlays, the host side: a program's overlays and slots, the builder that compiles a
part with the runtime's own commands as position-independent code and checks it, and
the overlay area and DRAM image the session writes. The device side is km_overlay.hpp.
"""

import functools
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from komorebi import _env, abi
from komorebi.errors import ProgramError

KERNELS = ("reader", "writer", "compute")
# The five parts of an overlay, in the order of the area's tables, by kernel and by
# the runtime's build target of each core.
PARTS = ("reader", "writer", "unpack", "math", "pack")
KERNEL_PARTS = {
    "reader": ("reader",),
    "writer": ("writer",),
    "compute": ("unpack", "math", "pack"),
}
TARGETS = {
    "brisc": "reader",
    "ncrisc": "writer",
    "trisc0": "unpack",
    "trisc1": "math",
    "trisc2": "pack",
}
KERNEL_CLASSES = {
    "reader": "km::Reader",
    "writer": "km::Writer",
    "compute": "km::Compute",
}
FUNCTION = "km_overlay"  # the part's function: (kernel object, const argument&)
PROGRAM_FUNCTION = "km_program_part"  # a program's part: its km_program (entry hpp)
MESSAGE_FUNCTION = "km_message_part"  # a handler's part: its km_message (entry hpp)
COMPILE_ARGS = "-DKERNEL_COMPILE_TIME_ARGS="  # a program's part gives its own
OVERLAY = re.compile(
    r"constexpr\s+uint32_t\s+kOverlay(\w+)\s*=\s*(0x[0-9A-Fa-f]+|\d+)u?;"
)
ALIGN = 64  # slots, images and DRAM copies are whole 64-byte lines
# The service overlay's slot a class's build reserves on a one-island session: its
# largest reader part built, in whole KiB (host_checks/session/service_slot.py).
SERVICE_SLOT_MOST = 10240
# On an island session (KM_PAGE_LINKS): its largest piece, the reduces (22,336 B on two
# cards), and what a load of more islands adds to them: 24 KiB.
ISLAND_SERVICE_SLOT_MOST = 24576
LINK_BASE = 0x100000  # the first of the two links; the second is one line above
LINK_LENGTH = 1 << 20
# the programs a part's build runs, beside its compiler (toolchain)
TOOLS = ("g++", "as", "ld", "ar", "nm", "gcc-nm", "objcopy", "objdump", "readelf")
# How a part's link binds a function its object and the persistent kernel both define
# (link_symbols); part of its folder's key, so that a link made before is made again.
OWN_FUNCTIONS = "the part's functions its own, the kernel's of those names made local"
# the part's own copies of the calls a compiler emits for a copy or a clear: each a
# member of part_memory's archive, under the define that compiles it
MEMORY = {"memcpy": "KM_PART_MEMCPY", "memset": "KM_PART_MEMSET"}
# a disassembly's instruction: its mnemonic and operands ("jal 100058 <f>", "jalr
# -132(ra) # ffc02180 <memcpy>"), and the target address and name a jump names
INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)\s*(.*)$", re.M)
TARGET = re.compile(r"\b([0-9a-f]+) <(.+)>$")
ENTRY = "km_overlay_entry"
COLD_ENTRY = "_ZN2km10cold_entryE"  # km::cold_entry: a writer with its paths in L1
INCLUDED = re.compile(r'^# \d+ "([^"<]+)"', re.M)  # a preprocessed file's line markers
# File-static state of the math library that a part keeps its own copy of: the entry
# marks it unknown (km_overlay_entry.hpp), so a copy is not a second runtime state.
RESETS = (
    "_ZN7ckernel4mathL16src_zero_flag_hwE",
    "_ZN7ckernel4mathL22src_zero_flag_srca_fmtE",
    "_ZN7ckernel4mathL22src_zero_flag_srcb_fmtE",
)
# matmul.h's file-static name of the programmed matmul MOP: a math part that defines it
# is built again with KM_OVERLAY_MOP_STATUS (its copy and the resident's set unknown).
MOP_STATUS = "_ZN7ckernelL20throttled_mop_statusE"
# The build's constant tables of the buffers (genfiles.cpp, `constexpr`): a part built
# against the kernel has the same bytes (check compares them), a copy that is not state.
TABLE_NAMES = ("src_format", "dst_format", "tile_num_faces", "partial_face")
TABLE_NAMES += ("tile_face_r_dim", "narrow_tile", "tile_r_dim", "tile_c_dim")
TABLE_NAMES += ("tile_size", "num_faces_r_dim", "num_faces_c_dim")
TABLES = tuple(
    f"_ZL{len(name)}{name}"
    for name in (
        f"{unit}_{table}" for unit in ("unpack", "pack") for table in TABLE_NAMES
    )
)
DROPPED_COMPILE = ("-MMD",)
# the ring bound a launch's kernels are built for (sizes.ring_define): a part takes its
# kernel's from the recipe, as the reader object's size depends on it
RING_DEFINE = "KM_RING_DEPTH_MAX"
DROPPED_DEFINE = "-DFULL_KERNEL_NAME="
DROPPED_LINK = ("-T", "-Wl,--just-symbols=", "-Wl,--emit-relocs")
# A part compiled without the link-time step (the pack core's with vector code) keeps
# every function its headers define: a section each, and the link drops the unreached.
NO_LTO = "-fno-lto"
SECTIONS = ("-ffunction-sections", "-fdata-sections")
SCRIPT = """\
OUTPUT_ARCH(riscv)
ENTRY(km_overlay_entry)
MEMORY {{ SLOT (rwx) : ORIGIN = {base:#x}, LENGTH = {length:#x} }}
SECTIONS
{{
  .text : {{ KEEP(*(.km_overlay_entry)) *(.text .text.*) }} > SLOT
  .rodata : {{ *(.rodata .rodata.* .srodata .srodata.*) }} > SLOT
  .got : {{ *(.got .got.*) }} > SLOT
  .data : {{ *(.data .data.* .sdata .sdata.*) . = ALIGN(4); }} > SLOT
  .bss (NOLOAD) : {{
    __km_overlay_bss_start = .;
    *(.bss .bss.* .sbss .sbss.* COMMON)
    . = ALIGN(4);
    __km_overlay_bss_end = .;
  }} > SLOT
  /DISCARD/ : {{ *(.eh_frame*) *(.note*) *(.init_array*) *(.fini_array*) }}
}}
"""
WRAPPER = """\
// Generated by the overlay builder: part {part} of overlay {name}.
#include "komorebi/device/overlays/km_overlay_part.hpp"
{worker}#include "{source}"
#include "komorebi/device/overlays/km_overlay_entry.hpp"
"""
# A handler's part: its source includes km_messages.hpp alone; the entry's kernel
# class is km_worker's (km_messages includes the overlay's core headers only).
MESSAGE_WORKER = '#include "komorebi/device/km_worker.hpp"\n'


def wrapper_text(overlay, part, source):
    """The wrapper source of `overlay`'s part `part` over `source` (WRAPPER): a
    handler's part includes km_worker.hpp first. Every builder of a part uses it."""
    worker = MESSAGE_WORKER if overlay.message else ""
    return WRAPPER.format(part=part, name=overlay.name, source=source, worker=worker)


class OverlayError(ProgramError):
    """An overlay part the builder refuses: it would not run as built. Nothing was
    loaded."""


@functools.cache
def constants():
    """The overlay area's constants (km_overlay_records.hpp, km_overlay_core.hpp)."""
    folder = _env.include_directory() / "komorebi/device/overlays"
    paths = [folder / "km_overlay_records.hpp", folder / "km_overlay_core.hpp"]
    return abi.constants(*paths, known=abi.headers().constants)


def slot_records(most):
    """Bytes of the records of slots 4 and up after the overlay area, for kernels
    built with `most` slots of a part at most (KM_OVERLAY_SLOTS)."""
    c = constants()
    return 16 * c["kOverlayParts"] * max(most - c["kOverlaySlotsFixed"], 0)


def area_bytes(most):
    """A core's overlay area with the records of its slots past the first 4."""
    return constants()["kOverlayAreaBytes"] + slot_records(most)


def slots_define(most):
    """The kernels' define of `most` slots of a part, given only over the 4 the
    area's block holds, so that a program with up to 4 keeps its text."""
    return [("KM_OVERLAY_SLOTS", str(most))] if slot_records(most) else []


def home_number():
    """The overlay at home in a load with slots(home=True): its first program's part."""
    return constants()["kOverlayService"] - 1


def home_define(declared):
    """The kernels' define of the overlay at home, given only where slots() asks."""
    return [("KM_OVERLAY_HOME", str(home_number()))] if declared.home else []


def service(recipes=None):
    """The runtime's service overlay: the reader part that serves PUSH, PULL and COPY,
    in every run under the last number; a core loads it on its first such command.
    With a writer part when the writer of `recipes` calls one (writer_cold)."""
    include = _env.include_directory()
    if include is None:
        raise FileNotFoundError("the native kernels are not beside the package")
    kernels = include.parent / "kernels" / "program"
    sources = {"reader": kernels / "service_reader.cpp"}
    if recipes is not None and writer_cold(recipes):
        sources["writer"] = kernels / "service_writer.cpp"
    return Overlay("service", constants()["kOverlayService"], sources)


# The service overlay's pieces on joined islands, by their kService* number: one for
# what the host's transfers ask, and the rare ones, built for size.
SERVICE_PIECES = ("host", "copy", "gather", "reduce")
PIECES = 0  # the number whose row of the table they take: it names no overlay


@dataclass(frozen=True)
class Piece:
    """A piece of the service overlay: `number` of SERVICE_PIECES."""

    number: int

    @property
    def key(self):
        """Its place among a Built's images: the table's row PIECES, its number on."""
        return PIECES, PARTS[self.number]

    def build(self, whole, recipe, cache):
        """Its Linked, of the service overlay `whole`."""
        name = f"service-{SERVICE_PIECES[self.number]}"
        defines = {**whole.defines, "KM_SERVICE_PIECE": str(self.number)}
        made = replace(whole, name=name, defines=defines)
        recipe = recipe.at("Os") if self.number else recipe
        return build_part(recipe, made, "reader", "reader", cache)


def joined(recipes):
    """Whether the kernels of `recipes` are of islands with links (KM_PAGE_LINKS)."""
    return any(
        "KM_PAGE_LINKS" in define
        for recipe in recipes.values()
        for define in recipe.defines
    )


def writer_cold(recipes):
    """Whether the writer of `recipes` ({target: Recipe}) runs its after-the-work paths
    from the service overlay's writer part (KM_WRITER_COLD: it holds COLD_ENTRY)."""
    recipe = recipes.get("ncrisc")
    return recipe is not None and defines_symbol(recipe.elf, COLD_ENTRY)


def defines_symbol(elf, name):
    """Whether a 32-bit ELF's symbol table defines `name`."""
    return any(found == name for found, _, _ in symbol_table(elf))


def symbol_table(elf):
    """(name, value, whether local) of each symbol a 32-bit ELF's symbol table
    defines, read here: what every load asks of its kernels takes no program."""
    data = Path(elf).read_bytes()
    (table,) = np.frombuffer(data, "<u4", 1, 0x20)
    count = int(np.frombuffer(data, "<u2", 1, 0x30)[0])
    sections = np.frombuffer(data, "<u4", 10 * count, int(table)).reshape(count, 10)
    for section in sections[sections[:, 1] == 2]:  # SHT_SYMTAB
        offset, size, link = (int(section[i]) for i in (4, 5, 6))
        symbols = np.frombuffer(data, "<u4", size // 4, offset).reshape(-1, 4)
        names = int(sections[link][4])
        for name, value, _, info in symbols[symbols[:, 3] >> 16 != 0].tolist():
            start = names + name
            found = data[start : data.index(0, start)].decode()
            yield found, value, info >> 4 & 15 == 0


def overlays_from_header(path):
    """`constexpr uint32_t kOverlayName = n;` lines of a header as {"name": n}."""
    found = {}
    for name, value in OVERLAY.findall(Path(path).read_text()):
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
        found[snake] = int(value, 0)
    return found


@dataclass(frozen=True)
class Overlay:
    """An overlay of a program: its number (1 to 63) and a source per kernel that has a
    part ("reader", "writer", "compute"); `defines` go to its parts' builds only. A
    program's overlay (`program`) calls km_program with its own `compile_args`; a
    dynamic handler's (`message`, a compute part) calls km_message."""

    name: str
    number: int
    sources: dict
    defines: dict = field(default_factory=dict)
    program: bool = False
    compile_args: dict = field(default_factory=dict)  # kernel -> [words]
    message: bool = False

    def __post_init__(self):
        most = constants()["kOverlaysMax"] - 1
        if not 1 <= self.number <= most:
            raise ValueError(f"overlay {self.name} = {self.number}: not in 1..{most}")
        unknown = set(self.sources) - set(KERNELS)
        if unknown or not self.sources:
            raise ValueError(
                f"overlay {self.name}: parts for {sorted(self.sources)}; a part is "
                f"one of {KERNELS}"
            )
        missing = [str(p) for p in self.sources.values() if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(f"overlay {self.name}: no source {missing}")
        if self.message and set(self.sources) != {"compute"}:
            raise ValueError(f"handler {self.name}: its body is one compute part")

    def parts(self):
        """[(kernel, part)] of the overlay, in the area's part order."""
        return [
            (kernel, part)
            for kernel in KERNELS
            if kernel in self.sources
            for part in KERNEL_PARTS[kernel]
        ]


def declare(name, parts, number, defines=None):
    """An Overlay from `parts`: a folder holding reader.cpp, writer.cpp, compute.cpp
    (any of them), or a dict {kernel: source}."""
    if isinstance(parts, dict):
        sources = {kernel: Path(path) for kernel, path in parts.items()}
    else:
        folder = Path(parts)
        sources = {
            kernel: folder / f"{kernel}.cpp"
            for kernel in KERNELS
            if (folder / f"{kernel}.cpp").is_file()
        }
        if not sources:
            raise FileNotFoundError(
                f"overlay {name}: {folder} holds no reader.cpp, writer.cpp, compute.cpp"
            )
    return Overlay(name, int(number), sources, dict(defines or {}))


@dataclass(frozen=True)
class Recipe:
    """One core's build of a persistent kernel, as the runtime ran it: its ELF, the
    compiler, levels, flags, include and define arguments (Launch.recipes())."""

    target: str
    elf: Path
    compiler: tuple
    opt: str
    cflags: tuple
    includes: tuple
    lflags: tuple
    link_opt: str
    defines: tuple

    @classmethod
    def from_native(cls, row):
        target, elf, gpp, opt, cflags, includes, lflags, link_opt, *defines = row
        compiler = [word for word in shlex.split(gpp) if word.endswith("g++")]
        if len(compiler) != 1:
            raise OverlayError(f"{target}: no compiler in the runtime's {gpp!r}")
        return cls(
            target,
            Path(elf),
            tuple(compiler),
            opt,
            tuple(shlex.split(cflags)),
            tuple(shlex.split(includes)),
            tuple(shlex.split(lflags)),
            link_opt,
            tuple(defines),
        )

    def at(self, level):
        """This recipe compiled and linked at `level` (O2, Os, ...)."""
        return replace(self, opt=level, link_opt=level)

    def provided(self):
        """The PROVIDE lines of the kernel's link script: symbols such as the
        instruction buffer, which the kernel's ELF lacks when it never used them."""
        scripts = [Path(word[2:]) for word in self.lflags if word.startswith("-T")]
        lines = []
        for script in scripts:
            if not script.is_absolute():
                script = self.elf.parent / script
            lines += [
                line.strip()
                for line in script.read_text().splitlines()
                if line.strip().startswith("PROVIDE(")
            ]
        return "".join(f"{line}\n" for line in lines)

    def tool(self, name):
        """A binutils program beside the compiler (readelf, objcopy, gcc-nm)."""
        return self.compiler[0][: -len("g++")] + name

    def compile_command(self, source, out, defines, action="-c", compile_args=None):
        """The runtime's compile of this core, position-independent, with `defines`
        ({name: value}); `action` -c or -E; `compile_args` (a list) in place of the
        kernel's. Include folders relative to the ELF's folder are made absolute."""
        folder = self.elf.parent
        includes = []
        for word in self.includes:
            path = word[2:] if word.startswith("-I") else None
            if path is not None and not Path(path).is_absolute():
                word = f"-I{(folder / path).resolve()}"
            includes.append(word)
        dropped = (
            (DROPPED_DEFINE,)
            if compile_args is None
            else (DROPPED_DEFINE, COMPILE_ARGS)
        )
        own = (
            []
            if not compile_args
            else [COMPILE_ARGS + ",".join(map(str, compile_args))]
        )
        return [
            *self.compiler,
            f"-{self.opt}",
            *(word for word in self.cflags if word not in DROPPED_COMPILE),
            *includes,
            *(word for word in self.defines if not word.startswith(dropped)),
            *own,
            "-fpie",
            "-fvisibility=hidden",
            *(SECTIONS if NO_LTO in self.cflags else ()),
            *(f"-D{name}={value}" for name, value in defines.items()),
            action,
            str(source),
            "-o",
            str(out),
        ]

    def link_command(self, obj, script, out, memory=None, symbols=None):
        """The runtime's link of this core with the builder's script, against the
        kernel's symbols (from link_symbols()'s ELF `symbols`, else the kernel's own);
        `memory`: part_memory's (names, archive), whose copies its calls take."""
        wraps, own = memory_words(memory)
        return [
            *self.compiler,
            f"-{self.link_opt}",
            *(word for word in self.lflags if not word.startswith(DROPPED_LINK)),
            f"-T{script}",
            f"-Wl,--just-symbols={symbols or self.elf}",
            *(("-Wl,--gc-sections",) if NO_LTO in self.cflags else ()),
            *wraps,
            str(obj),
            *own,
            "-o",
            str(out),
        ]


@dataclass(frozen=True)
class Linked:
    """What the checks read of one link of a part: its base, the entry symbol's address
    (None: none), relocation sections left, the symbols it defines {name: (value, kind,
    binding)}, the names its object refers to outside it (undefined_outside()), its
    extent and image, the TABLES it defines and its calls out of the part as linked."""

    base: int
    entry: int | None
    relocations: tuple
    symbols: dict
    undefined: tuple
    extent: int
    image: bytes
    tables: dict = field(default_factory=dict)  # TABLES it defines: {name: bytes}
    calls: tuple = ()  # ((name, address), ...): its calls and jumps out of the part
    # its LOCAL objects in its read-only sections (its .rodata): {name: bytes}
    constants: dict = field(default_factory=dict)
    # its first link's ELF and the kernel's it is called from: for the stack's count
    elf: str = field(default="", compare=False)
    kernel: str = field(default="", compare=False)


@dataclass(frozen=True)
class Persistent:
    """The persistent kernel a part links against: its .text range, its defined
    symbols {name: (value, kind, binding)}, the bytes of the TABLES it defines and of
    its objects a part holds read-only (`constants`)."""

    text: tuple
    symbols: dict
    tables: dict = field(default_factory=dict)
    constants: dict = field(default_factory=dict)


def check(name, part, first, second, persistent, slot_bytes=None, resets=()):
    """Refuses a part (OverlayError) with no entry at its first byte, relocations left,
    a call into the kernel's text (undefined_outside()'s names) or out of the part, its
    own copy of the runtime's state (but RESETS, `resets`, TABLES and read-only copies
    of the kernel's bytes), two links that differ, or more bytes than its slot holds."""
    where = f"overlay {name}, {part} part"
    if first.entry != first.base:
        raise OverlayError(f"{where}: no entry {ENTRY} at its first byte")
    if first.relocations:
        raise OverlayError(f"{where}: relocations left {list(first.relocations)}")
    low, high = persistent.text
    calls = [
        symbol
        for symbol in first.undefined
        if symbol in persistent.symbols and low <= persistent.symbols[symbol][0] < high
    ]
    if calls:
        raise OverlayError(
            f"{where}: calls {calls[:4]} in the persistent kernel's text, which the "
            "runtime places elsewhere at run time; compile the call in instead"
        )
    if first.calls:  # as linked: a call the compiler made (a copy's memcpy) too
        named = [f"{name} at {at:#x}" for name, at in first.calls[:4]]
        raise OverlayError(
            f"{where}: calls {named} outside the part (the persistent kernel's text "
            "or the firmware's), whose offset changes with the part's address; "
            "compile the call in instead"
        )
    copies = [
        symbol
        for symbol, (_, kind, _) in first.symbols.items()
        if kind == "OBJECT"
        and symbol in persistent.symbols
        and not (
            persistent.symbols[symbol][2] == "LOCAL"
            and symbol in RESETS + TABLES + tuple(resets)
        )
        and not (  # a constant: read-only in the part, the kernel's bytes
            symbol in first.constants
            and first.constants[symbol] == persistent.constants.get(symbol)
        )
    ]
    if copies:
        differ = [
            s for s in copies if s in first.constants and s in persistent.constants
        ]
        raise OverlayError(
            f"{where}: its own copy of the runtime's state {copies[:4]}; the "
            "persistent kernel's is the one that counts"
            + (f" (read-only, but bytes differ: {differ[:4]})" if differ else "")
        )
    differing = [
        symbol
        for symbol in TABLES
        if symbol in first.symbols
        and symbol in persistent.symbols
        and first.tables.get(symbol) != persistent.tables.get(symbol)
    ]
    if differing:
        raise OverlayError(
            f"{where}: its table {differing[0]} differs from the persistent kernel's "
            "(the part was built against other buffers); build it with the kernel's"
        )
    if first.image != second.image:
        raise OverlayError(
            f"{where}: not position-independent: linked at {first.base:#x} and "
            f"{second.base:#x} its images differ"
        )
    if slot_bytes is not None and first.extent > slot_bytes:
        raise OverlayError(
            f"{where}: {first.extent} bytes (code, data and .bss) do not fit its "
            f"slot of {slot_bytes} bytes"
        )


def run(command, cwd=None):
    """Runs a build step; its failure is an OverlayError with the step's output."""
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise OverlayError(
            f"{Path(command[0]).name} failed: {shlex.join(command)}\n"
            f"{done.stdout}{done.stderr}"
        )
    return done.stdout


def run_into(out, command_of, cwd=None):
    """Runs the build step command_of(path) into a temporary name beside `out`, moved
    to `out` only when it returned 0: a stopped step never leaves a partial `out`."""
    temporary = out.with_name(
        f".{out.stem}-{os.getpid()}-{threading.get_ident()}{out.suffix}"
    )
    try:
        run(command_of(temporary), cwd=cwd)
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)


def text_key(text):
    """What a wrapper's name says of its text: a build of another tree beside this one
    writes a file of its own, and never replaces this one's before it is compiled."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def write_into(out, text):
    """Writes `text` to `out` as run_into writes a step's output: under a temporary
    name, then moved, so that a build beside this one never reads it half written."""
    temporary = out.with_name(
        f".{out.stem}-{os.getpid()}-{threading.get_ident()}{out.suffix}"
    )
    try:
        temporary.write_text(text)
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)


def elf_symbols(recipe, elf, own=False):
    """{name: (value, kind, binding)} of an ELF's defined symbols; `own`: only those
    in its own sections (not the absolute ones another ELF's symbols gave it)."""
    found = {}
    for line in run([recipe.tool("readelf"), "-sW", str(elf)]).splitlines():
        words = line.split()
        defined = len(words) == 8 and words[0][:-1].isdigit() and words[6] != "UND"
        if defined and not (own and words[6] == "ABS"):
            found[words[7]] = (int(words[1], 16), words[3], words[4])
    return found


def persistent_facts(recipe, constants=()):
    """The persistent kernel's .text range and symbols, and the bytes of its objects
    named in `constants` (a part's read-only copies: Linked.constants)."""
    sections = run([recipe.tool("readelf"), "-SW", str(recipe.elf)])
    for line in sections.splitlines():
        words = line.replace("[ ", "[").split()
        if len(words) > 5 and words[1] == ".text":
            at, size = int(words[3], 16), int(words[5], 16)
            symbols = elf_symbols(recipe, recipe.elf)
            tables = table_bytes(recipe, recipe.elf, symbols)
            held = table_bytes(recipe, recipe.elf, symbols, tuple(constants))
            return Persistent((at, at + size), symbols, tables, held)
    raise OverlayError(f"{recipe.elf}: no .text")


def linked_facts(recipe, elf, base, undefined):
    """The Linked facts of a part linked at `base`."""
    text = run([recipe.tool("readelf"), "-hlSW", str(elf)])
    relocations = tuple(re.findall(r"\]\s+(\.rela?\S*|\.dynamic)\s", text))
    symbols = elf_symbols(recipe, elf, own=True)
    loads = re.findall(
        r"LOAD\s+0x[0-9a-f]+ (0x[0-9a-f]+) 0x[0-9a-f]+ (0x[0-9a-f]+) (0x[0-9a-f]+)",
        text,
    )
    end = extent = base
    for vaddr, file_bytes, memory_bytes in loads:
        at = int(vaddr, 16)
        end = max(end, at + int(file_bytes, 16))
        extent = max(extent, at + int(memory_bytes, 16))
    extent = max(extent, symbols.get("__km_overlay_bss_end", (base,))[0])
    binary = elf.with_suffix(".bin")
    run_into(
        binary,
        lambda path: [recipe.tool("objcopy"), "-O", "binary", str(elf), str(path)],
    )
    image = binary.read_bytes()[: end - base]
    image += bytes(-len(image) % ALIGN)
    entry = symbols.get(ENTRY, (None,))[0]
    return Linked(
        base,
        entry,
        relocations,
        symbols,
        tuple(undefined),
        extent - base,
        image,
        table_bytes(recipe, elf, symbols),
        calls_out(recipe, elf, base, extent),
        constant_bytes(recipe, elf),
    )


def calls_out(recipe, elf, base, end):
    """((name, address), ...) of a linked part's PC-relative calls and jumps (jal, j;
    jalr or jr after an auipc of its register) whose target is outside [base, end),
    as the disassembly names them, in address order. A jump through an address set
    whole (lui) is the same at every link of the part."""
    out, before = {}, ("", "")
    for mnemonic, operands in INSTRUCTION.findall(
        run([recipe.tool("objdump"), "-d", str(elf)])
    ):
        relative = mnemonic in ("jal", "j")
        if mnemonic in ("jalr", "jr") and before[0] == "auipc":
            register = re.search(r"\((\w+)\)", operands)
            relative = bool(register) and before[1].startswith(register[1] + ",")
        target = TARGET.search(operands)
        if relative and target and not base <= int(target[1], 16) < end:
            out[int(target[1], 16)] = target[2].split("+")[0]
        before = (mnemonic, operands)
    return tuple((name, at) for at, name in sorted(out.items()))


def undefined_outside(names, memory):
    """The names a part's object refers to outside itself, from `names` (gcc-nm -u's
    words): all but those part_memory's (names, archive) `memory` gives it its own copy
    of, as the link sends every call to those (the compiler's too) to that copy."""
    own = () if memory is None else memory[0]
    return [name for name in names if name != "U" and name not in own]


def own_functions(recipe, obj, kernel):
    """The names of the functions `obj` defines (gcc-nm: T, W, t, w) that the kernel's
    symbols `kernel` (elf_symbols') have as a global or weak function: the part has its
    own copy of each (an inline or header function). Data is never among them."""
    defined = run([recipe.tool("gcc-nm"), "--defined-only", str(obj)]).splitlines()
    names = {w[2] for w in map(str.split, defined) if len(w) == 3 and w[1] in "TWtw"}
    return sorted(
        name
        for name in names
        if name in kernel and kernel[name][1:] in (("FUNC", "GLOBAL"), ("FUNC", "WEAK"))
    )


def link_symbols(recipe, names, work):
    """The ELF a part's link reads the kernel's symbols from: None (the kernel's own)
    when `names` (own_functions') is empty, else a copy kept in `work` with those names
    local, which a link does not bind to: the part's calls take its own copies."""
    if not names:
        return None
    out = work / "kernel-symbols.elf"
    if out.is_file():  # the folder's key holds the kernel and the part's source
        return out
    listing = work / "own-functions.txt"
    write_into(listing, "".join(f"{name}\n" for name in names))
    run_into(
        out,
        lambda path: [
            recipe.tool("objcopy"),
            f"--localize-symbols={listing}",
            *("-R", ".rela*", "-R", ".debug*"),  # not read by the link
            str(recipe.elf),
            str(path),
        ],
    )
    return out


def memory_words(memory):
    """The link's words for part_memory's (names, archive): a --wrap a name before
    the objects, the archive after them; none for None."""
    if memory is None:
        return (), ()
    names, library = memory
    return tuple(f"-Wl,--wrap={name}" for name in names), (str(library),)


def memory_source():
    """part_memory.cpp, the source of a part's own memcpy and memset."""
    include = _env.include_directory()
    if include is None:
        raise FileNotFoundError("the native kernels are not beside the package")
    return include.parent / "kernels" / "program" / "part_memory.cpp"


def part_memory(recipe, cache):
    """(names, archive) of the part's own copies of the MEMORY functions the
    persistent kernel defines (a member each, linked only when called), built once
    under `cache`; None when it defines none (a part links the library's own)."""
    defined = elf_symbols(recipe, recipe.elf)
    names = tuple(name for name in MEMORY if name in defined)
    if not names:
        return None
    source = memory_source()
    digest = hashlib.sha256(repr((recipe, builder_key(recipe))).encode())
    work = Path(cache) / f"memory-{digest.hexdigest()[:16]}"
    library = work / "libkm_part_memory.a"
    if library.is_file():
        return names, library
    work.mkdir(parents=True, exist_ok=True)
    members = []
    for name, define in MEMORY.items():
        obj = work / f"{name}.o"
        if not obj.is_file():
            run_into(obj, lambda path, d=define: no_lto(recipe, source, path, d), work)
        members.append(str(obj))
    run_into(library, lambda path: [recipe.tool("ar"), "rcs", str(path), *members])
    return names, library


def no_lto(recipe, source, out, define):
    """The runtime's compile of `source` under `define`, to machine code (no LTO): an
    archive member the linker takes as it is."""
    command = recipe.compile_command(source, out, {define: 1})
    command[-4:-4] = ["-fno-lto"]
    return command


def table_bytes(recipe, elf, symbols, names=TABLES):
    """{name: bytes} of the TABLES (or other `names`) an ELF defines (`symbols`:
    elf_symbols'), read from its sections; {} when it defines none (nothing read)."""
    if not any(symbol in symbols for symbol in names):
        return {}
    sizes = {}
    for line in run([recipe.tool("readelf"), "-sW", str(elf)]).splitlines():
        words = line.split()
        if len(words) == 8 and words[7] in names and words[6] != "UND":
            sizes[words[7]] = (int(words[1], 16), int(words[2]))
    data = Path(elf).read_bytes()
    found = {}
    for name, (value, size) in sizes.items():
        for address, offset, length in progbits(data):
            if address <= value and value + size <= address + length:
                found[name] = data[
                    offset + value - address : offset + value - address + size
                ]
    return found


def constant_bytes(recipe, elf):
    """{name: bytes} of an ELF's LOCAL objects that lie in its read-only sections (a
    linked part's .rodata), read from them; {} when it has none (nothing read)."""
    sizes = {}
    for line in run([recipe.tool("readelf"), "-sW", str(elf)]).splitlines():
        words = line.split()
        defined = len(words) == 8 and words[0][:-1].isdigit() and words[6].isdigit()
        if defined and words[3] == "OBJECT" and words[4] == "LOCAL":
            sizes[words[7]] = (int(words[1], 16), int(words[2]))
    if not sizes:
        return {}
    data = Path(elf).read_bytes()
    found = {}
    for name, (value, size) in sizes.items():
        for address, offset, length in progbits(data, read_only=True):
            if address <= value and value + size <= address + length:
                found[name] = data[
                    offset + value - address : offset + value - address + size
                ]
    return found


def progbits(data, read_only=False):
    """(address, file offset, size) of each PROGBITS section of a 32-bit ELF;
    `read_only`: only those loaded and not writable."""
    (table,) = np.frombuffer(data, "<u4", 1, 0x20)
    entry, count = np.frombuffer(data, "<u2", 2, 0x2E)
    out = []
    for index in range(int(count)):
        words = np.frombuffer(data, "<u4", 6, int(table) + index * int(entry))
        constant = words[2] & 3 == 2  # SHF_ALLOC without SHF_WRITE
        if words[1] == 1 and words[5] and (constant or not read_only):  # SHT_PROGBITS
            out.append((int(words[3]), int(words[4]), int(words[5])))
    return out


def part_defines(overlay, kernel):
    """The defines of one part's build, and its compile arguments (None: the
    kernel's; a program's own overlay may carry the program's)."""
    function = FUNCTION
    if overlay.program:
        function = PROGRAM_FUNCTION
    elif overlay.message:
        function = MESSAGE_FUNCTION
    defines = {
        "KM_OVERLAY_PART": 1,
        "KM_OVERLAY_KERNEL": KERNEL_CLASSES[kernel],
        "KM_OVERLAY_FUNCTION": function,
        **({"KM_PROGRAM_PART": 1} if overlay.program else {}),
        **({"KM_MESSAGE_PART": 1, "KM_MESSAGE_PARTS": 1} if overlay.message else {}),
        **overlay.defines,
    }
    given = overlay.program or overlay.compile_args
    compile_args = overlay.compile_args.get(kernel, []) if given else None
    return defines, compile_args


# build_part's, since a load's line or an addon's (addon.code._builds) read it
PARTS_BUILT = {"found": 0, "compiled": 0}


def mop_defines(part, linked, persistent):
    """The defines a part is built again with when it is a math part that defines
    MOP_STATUS: its copy set unknown at entry, and the resident's (by its address)
    after the call, when the kernel defines one; {} for every other part."""
    if part != "math" or MOP_STATUS not in linked.symbols:
        return {}
    defines = {"KM_OVERLAY_MOP_STATUS": 1}
    if MOP_STATUS in persistent.symbols:
        address = persistent.symbols[MOP_STATUS][0]
        defines["KM_OVERLAY_RESIDENT_MOP_STATUS"] = f"{address:#x}"
    return defines


def check_ring(name, part, recipe, defines):
    """Refuses a part whose own defines set another ring bound than its kernel's build
    (the recipe's): the kernel object it is handed would differ in size."""
    prefix = f"-D{RING_DEFINE}="
    kernel = next(
        (w[len(prefix) :] for w in recipe.defines if w.startswith(prefix)), None
    )
    if RING_DEFINE in defines and str(defines[RING_DEFINE]) != kernel:
        raise OverlayError(
            f"overlay {name}, {part} part: {RING_DEFINE}={defines[RING_DEFINE]} where "
            f"its kernel is built with {kernel or 'none (the whole ring)'}: a part "
            "takes its kernel's ring bound"
        )


def build_part(recipe, overlay, kernel, part, cache, slot_bytes=None):
    """One part of `overlay`, found built or built and checked: its first link's
    Linked."""
    linked, _, hit = build_part_cached(recipe, overlay, kernel, part, cache, slot_bytes)
    PARTS_BUILT["found"] += hit
    return linked


def compile_part(recipe, overlay, kernel, part, cache, slot_bytes, index, more=None):
    """Builds and checks one part: compiled with the runtime's commands, position-
    independent, linked at two bases, its files under `cache` by a hash of its
    preprocessed source, the recipe, the builder and the persistent ELF. Returns the
    first link's Linked, kept with the files it includes in `index` (built())."""
    stem = f"{re.sub(r'[^\w.-]', '_', overlay.name)}-{part}"
    scratch = Path(cache) / "sources"
    scratch.mkdir(parents=True, exist_ok=True)
    defines, compile_args = part_defines(overlay, kernel)
    defines = {**defines, **(more or {})}
    check_ring(overlay.name, part, recipe, defines)
    recipe_key = hashlib.sha256(
        repr((recipe, defines, compile_args, builder_key(recipe))).encode()
    ).hexdigest()[:16]
    source = Path(overlay.sources[kernel]).resolve()
    text = wrapper_text(overlay, part, source)
    wrapper = scratch / f"{stem}-{recipe_key}-{text_key(text)}.cpp"
    write_into(wrapper, text)
    preprocessed = wrapper.with_suffix(".ii")
    run_into(
        preprocessed,
        lambda path: recipe.compile_command(wrapper, path, defines, "-E", compile_args),
        cwd=scratch,
    )
    digest = hashlib.sha256(preprocessed.read_bytes() + recipe_key.encode())
    provided = recipe.provided()
    digest.update(recipe.elf.read_bytes() + (SCRIPT + provided).encode())
    digest.update(OWN_FUNCTIONS.encode())
    work = Path(cache) / f"{stem}-{digest.hexdigest()[:16]}"
    work.mkdir(exist_ok=True)
    obj = work / "part.o"
    made = not (obj.is_file() and (work / f"part-{LINK_BASE:x}.elf").is_file())
    PARTS_BUILT["compiled" if made else "found"] += 1
    if not obj.is_file():
        run_into(
            obj,
            lambda path: recipe.compile_command(
                wrapper, path, defines, compile_args=compile_args
            ),
            cwd=work,
        )
    # the link reads the object twice (ld, then lto-wrapper): from a name of its own,
    # as a build beside this one may replace part.o with its own copy in between
    pinned = work / f".part-{os.getpid()}-{threading.get_ident()}.o"
    pinned.unlink(missing_ok=True)
    os.link(obj, pinned)
    try:
        names = run([recipe.tool("gcc-nm"), "-u", str(pinned)]).split()
        memory = part_memory(recipe, cache)
        outside = undefined_outside(names, memory)
        own = own_functions(recipe, pinned, elf_symbols(recipe, recipe.elf))
        symbols = link_symbols(recipe, own, work)

        def link(base):
            script, elf = work / f"part-{base:x}.ld", work / f"part-{base:x}.elf"
            write_into(script, SCRIPT.format(base=base, length=LINK_LENGTH) + provided)
            if not elf.is_file():
                run_into(
                    elf,
                    lambda path: recipe.link_command(
                        pinned, script, path, memory, symbols
                    ),
                    work,
                )
            return linked_facts(recipe, elf, base, outside)

        with ThreadPoolExecutor(2) as side_by_side:  # each link is a whole LTO step
            links = list(side_by_side.map(link, (LINK_BASE, LINK_BASE + ALIGN)))
    finally:
        pinned.unlink(missing_ok=True)
    persistent = persistent_facts(recipe, links[0].constants)
    again = mop_defines(part, links[0], persistent)
    if again and more is None:
        return compile_part(
            recipe, overlay, kernel, part, cache, slot_bytes, index, again
        )
    resets = (MOP_STATUS,) if more else ()
    check(overlay.name, part, *links, persistent, slot_bytes, resets)
    elf = work / f"part-{LINK_BASE:x}.elf"
    first = replace(links[0], elf=str(elf), kernel=str(recipe.elf))
    keep(index, first, preprocessed, elf)
    return first


def included(preprocessed):
    """The files a preprocessed source was made of (its line markers), that exist."""
    folder = Path(preprocessed).parent  # where the preprocessor ran
    found = set(INCLUDED.findall(Path(preprocessed).read_text(errors="replace")))
    paths = {str((folder / path).resolve()) for path in found}
    return sorted(path for path in paths if Path(path).is_file())


def file_digest(path):
    """The sha256 of a file, hashed once a process while its size and time stay (the
    parts of a load include the same headers)."""
    found = os.stat(path)
    return _digest(str(path), found.st_size, found.st_mtime_ns, found.st_ctime_ns)


@functools.cache
def _digest(path, *stamp):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.cache
def toolchain(compiler):
    """(path, size, time) of each program a part's build runs: `compiler` (a g++), the
    binutils beside it and the compiler's own passes (libexec/gcc)."""
    path = Path(compiler)
    prefix = path.name[: -len("g++")]
    found = []
    for one in [
        *(path.parent / f"{prefix}{name}" for name in TOOLS),
        *sorted((path.parent.parent / "libexec" / "gcc").rglob("*")),
    ]:
        if one.is_file():
            stat = one.stat()
            found.append((str(one), stat.st_size, stat.st_mtime_ns))
    return tuple(found)


def builder_key(recipe):
    """What a part is built by, besides its own sources and its kernel: the builder's
    and the checks' code, part_memory.cpp and the programs run."""
    return checks_key(), file_digest(memory_source()), toolchain(recipe.compiler[0])


def built_key(recipe, overlay, kernel):
    """The key of a part in the cache of built parts: its source file, its defines and
    compile arguments, the recipe, the persistent kernel's ELF, the link script and
    the builder (builder_key)."""
    # not seen: a new header earlier on the include path than one a part includes
    defines, compile_args = part_defines(overlay, kernel)
    digest = hashlib.sha256(
        repr(
            (
                str(Path(overlay.sources[kernel]).resolve()),
                recipe,
                defines,
                compile_args,
                SCRIPT + recipe.provided(),
                builder_key(recipe),
            )
        ).encode()
    )
    digest.update(recipe.elf.read_bytes())
    return digest.hexdigest()[:32]


def checks_key():
    """The code that builds and checks a part (the builder, the part checks, the
    instruction check): a part kept in the cache is built and checked again once it
    changes, as it is not checked again when found."""
    return _env.code_key("program/overlay.py", "program/checks/instructions.py")


def keep(index, linked, preprocessed, elf, *more):
    """Writes a built part's index: its Linked, its ELF, every file its preprocessed
    sources (`preprocessed`, and `more` of a part of several units) include, with its
    digest."""
    record = {
        "linked": {
            "base": linked.base,
            "entry": linked.entry,
            "relocations": list(linked.relocations),
            "symbols": {k: list(v) for k, v in linked.symbols.items()},
            "undefined": list(linked.undefined),
            "extent": linked.extent,
            "image": linked.image.hex(),
            "calls": [list(call) for call in linked.calls],
            "kernel": linked.kernel,
        },
        "elf": str(elf),
        "files": {
            path: file_digest(path)
            for one in (preprocessed, *more)
            for path in included(one)
        },
    }
    index.parent.mkdir(parents=True, exist_ok=True)
    temporary = index.with_name(f".{index.name}-{os.getpid()}")
    temporary.write_text(json.dumps(record))
    os.replace(temporary, index)


def built(index):
    """(Linked, ELF) of a part's index whose ELF is there and whose included files are
    unchanged, else None: nothing is compiled, linked or read with the toolchain."""
    if not index.is_file():
        return None
    record = json.loads(index.read_text())
    if not Path(record["elf"]).is_file():
        return None
    for path, digest in record["files"].items():
        if not Path(path).is_file() or file_digest(path) != digest:
            return None
    saved = record["linked"]
    linked = Linked(
        saved["base"],
        saved["entry"],
        tuple(saved["relocations"]),
        {k: tuple(v) for k, v in saved["symbols"].items()},
        tuple(saved["undefined"]),
        saved["extent"],
        bytes.fromhex(saved["image"]),
        calls=tuple(tuple(call) for call in saved.get("calls", ())),
        elf=record["elf"],
        kernel=saved.get("kernel", ""),
    )
    return linked, Path(record["elf"])


def build_part_cached(recipe, overlay, kernel, part, cache, slot_bytes=None):
    """compile_part behind the cache of built parts: (Linked, ELF, whether it was in
    the cache)."""
    check_ring(overlay.name, part, recipe, part_defines(overlay, kernel)[0])
    return kept_part(
        cache,
        built_key(recipe, overlay, kernel),
        overlay.name,
        part,
        slot_bytes,
        lambda index: compile_part(
            recipe, overlay, kernel, part, cache, slot_bytes, index
        ),
    )


def kept_part(cache, key, name, part, slot_bytes, make):
    """(Linked, ELF, whether it was found) of the part kept under `key` (`cache`/built):
    one whose key and included files are unchanged is not built again, else
    make(its index) builds and keeps it. A part larger than `slot_bytes` is refused
    either way."""
    index = Path(cache) / "built" / f"{key}-{part}.json"
    found = built(index)
    if found is None:
        linked = make(index)
        return linked, Path(linked.elf), False
    linked, elf = found
    if slot_bytes is not None and linked.extent > slot_bytes:
        raise OverlayError(
            f"overlay {name}, {part} part: {linked.extent} bytes (code, data and "
            f".bss) do not fit its slot of {slot_bytes} bytes"
        )
    return linked, elf, True


@dataclass(frozen=True)
class Slots:
    """Slots per kernel: `count` (1 or more; None: one an overlay with a part there,
    as many as the L1 left holds) and `bytes` each (None: the largest part the
    kernel's overlays have), each an int for every kernel or a {kernel: value}. With
    `home` the loaded program's own part has a slot of its size besides these."""

    count: object = None
    bytes: object = None
    service: object = None  # "own", "shared" or None: the load chooses
    home: bool = False

    def of(self, kernel, overlays, most=None):
        """(count, bytes or None) of `kernel` for `overlays` (with a part there); an
        undeclared count at most `most`, the slots the kernels are built for."""
        count = self.count.get(kernel) if isinstance(self.count, dict) else self.count
        size = self.bytes.get(kernel) if isinstance(self.bytes, dict) else self.bytes
        if count is None:
            count = max(sum(kernel in o.sources for o in overlays), 1)
            count = count if most is None else min(count, most)
        if count < 1 or (most is not None and count > most):
            raise ValueError(f"{kernel} slots: {count}, not in 1..{most or 'its L1'}")
        if size is not None and (size <= 0 or size % ALIGN):
            raise ValueError(f"{kernel} slot bytes {size}: a multiple of {ALIGN}")
        return count, size

    def reserved(self, kernel):
        """Whether `kernel` has slots though no overlay has a part there: its `bytes`
        are named, for code added to the live run (run.addon)."""
        size = self.bytes.get(kernel) if isinstance(self.bytes, dict) else self.bytes
        return size is not None


@dataclass(frozen=True)
class Built:
    """A program's overlays built: images by (number, part), the programs' slots by
    part {part: (count, bytes)}, the service overlay's own reader slot (its bytes, 0:
    it shares the reader's), its part's bytes, why, every slot's bytes in L1 a core;
    the home slots {part: bytes} besides `slots` (None: a load with no overlay home)."""

    images: dict
    slots: dict
    service: int = 0
    service_part: int = 0
    why: str = ""
    parts: dict = field(default_factory=dict)  # {kernel ELF: [part ELFs]} (the stack)
    home: dict = None

    @property
    def slot_bytes(self):
        shared = sum(count * size for count, size in self.slots.values())
        return self.service + sum((self.home or {}).values()) + shared


def build(program, recipes, cache, log=lambda message: None):
    """Builds every part of the program's overlays against `recipes` ({target:
    Recipe} of its persistent kernels) and sizes the slots: a Built."""
    overlays = list(program.overlays.values())
    return build_overlays(overlays, program.overlay_slots, recipes, cache, log)


def build_overlays(
    overlays, declared_slots, recipes, cache, log=lambda message: None, most=None
):
    """Builds every part of `overlays` against `recipes` ({target: Recipe} of the
    persistent kernels) and sizes the slots as `declared_slots` (Slots) says: a Built.
    `most`: the slots of a part the kernels are built for (None: the header's)."""
    most_slots = constants()["kOverlaySlotsMax"] if most is None else most
    most_slots -= declared_slots.home
    at_home = home_number() if declared_slots.home else None
    by_part = {TARGETS[target]: recipe for target, recipe in recipes.items()}
    island = joined(recipes)
    most, named = (
        (ISLAND_SERVICE_SLOT_MOST, "ISLAND_SERVICE_SLOT_MOST")
        if island
        else (SERVICE_SLOT_MOST, "SERVICE_SLOT_MOST")
    )
    declared, images, extents, service, parts = {}, {}, {}, 0, {}
    number = constants()["kOverlayService"]
    own = [overlay for overlay in overlays if overlay.number not in (number, at_home)]
    for kernel in KERNELS:
        if declared_slots.reserved(kernel) or any(
            kernel in overlay.sources for overlay in own
        ):
            declared[kernel] = declared_slots.of(kernel, own, most_slots)
            wanted = declared_slots.of(kernel, own)[0]
            if wanted > declared[kernel][0]:  # more than the load counted before
                log(
                    f"slots: {most_slots} a {kernel} where the overlays would take "
                    f"{wanted}: the kernels are built for {most_slots}; "
                    f"slots(count={wanted}) on the first program builds them for more"
                )
    wanted_parts = []  # (overlay, kernel, part, slot bytes or None, the writer's own)
    for overlay in overlays:
        for kernel, part in overlay.parts():
            # the service part sizes its own slot; a program's part meets its slots
            cold = overlay.number == number and part == "writer"
            if cold:  # its writer part: a writer slot it keeps for the load
                count, size = declared.get(kernel, (0, None))
                declared[kernel] = (min(count + 1, most_slots), size)
            sized = cold or overlay.number not in (number, at_home)
            size = declared[kernel][1] if sized else None
            wanted_parts.append((overlay, kernel, part, size, cold))

    def made(job):
        if isinstance(job, Piece):
            return job.build(whole, by_part["reader"], cache)
        overlay, kernel, part, size, _ = job
        builder = getattr(overlay, "build_part", None)  # a part of several units
        if builder is not None:
            return builder(by_part[part], kernel, part, cache, size)
        return build_part(by_part[part], overlay, kernel, part, cache, size)

    whole = next((each for each in overlays if each.number == number), None)
    pieces = []
    if island and whole is not None:  # its reader part is piece 0
        wanted_parts = [
            job for job in wanted_parts if job[0] is not whole or job[2] != "reader"
        ]
        pieces = [Piece(index) for index in range(len(SERVICE_PIECES))]
    linked_parts = built_side_by_side(made, [*wanted_parts, *pieces])
    for piece, linked in zip(pieces, linked_parts[len(wanted_parts) :]):
        images[piece.key] = linked.image
        if piece.number == 0:  # what the table names until another piece is asked
            images[number, "reader"] = linked.image
        service = max(service, -(-linked.extent // ALIGN) * ALIGN)
        if linked.elf and linked.kernel:
            parts.setdefault(linked.kernel, []).append(linked.elf)
        name = SERVICE_PIECES[piece.number]
        log(f"overlay service, {name}: reader part {len(linked.image)} B")
    if pieces and service > most:
        log(
            f"the service overlay's largest piece takes {service:,} B, over {named} "
            f"({most:,} B): a class built with session= reserved less than this load "
            "takes"
        )
    home = None if at_home is None else {}
    for (overlay, _, part, _, cold), linked in zip(wanted_parts, linked_parts):
        images[overlay.number, part] = linked.image
        if linked.elf and linked.kernel:
            parts.setdefault(linked.kernel, []).append(linked.elf)
        if overlay.number == at_home:
            home[part] = -(-linked.extent // ALIGN) * ALIGN
            log(f"overlay {overlay.name}: {part} part {len(linked.image)} B, at home")
            continue
        if overlay.number != number or cold:
            extents.setdefault(part, []).append(linked.extent)
            log(f"overlay {overlay.name}: {part} part {len(linked.image)} B")
            continue
        service = -(-linked.extent // ALIGN) * ALIGN
        log(f"overlay {overlay.name}: {part} part {len(linked.image)} B, own slot")
        if linked.extent > most:  # the load's L1 table decides
            log(
                f"the service overlay's {part} part takes {linked.extent:,} "
                f"B, over {named} ({most:,} B): a class built with session= "
                "reserved less than this load takes"
            )
    slots = {}
    for kernel, (count, size) in declared.items():
        for part in KERNEL_PARTS[kernel]:
            largest = -(-max(extents.get(part, [ALIGN])) // ALIGN) * ALIGN
            slots[part] = (count, size if size is not None else largest)
    return Built(images, slots, service, service, parts=parts, home=home)


def built_side_by_side(make, jobs):
    """make(job) of each job, in threads, in order. When parts are compiled (not found
    built), stderr says so first, then how many are ready."""
    before, started, told = PARTS_BUILT["compiled"], time.perf_counter(), False
    with ThreadPoolExecutor(min(len(jobs), os.cpu_count() or 1, 8) or 1) as pool:
        futures = [pool.submit(make, job) for job in jobs]
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            if PARTS_BUILT["compiled"] == before:
                continue
            if not told:
                said(f"compiling {len(jobs)} kernel parts, once for these sources")
                told = True
            if done:
                ready = len(jobs) - len(pending)
                seconds = time.perf_counter() - started
                said(f"{ready} of {len(jobs)} kernel parts ready ({seconds:.0f} s)")
    return [future.result() for future in futures]


def said(line):
    """A line of a build the user waits for, on stderr."""
    print(f"komorebi: {line}", file=sys.stderr, flush=True)


def fitted(built, declared_slots, room, log=lambda message: None, level=False):
    """`built` with the slots of each kernel whose count was not declared lowered, one
    slot at a time from the largest (`level`: from the part with the most slots, the
    largest of those), until they take at most `room` bytes (or each is at 1)."""
    slots = dict(built.slots)
    wanted = {part: count for part, (count, _) in slots.items()}

    def free(part):
        kernel = next(k for k, parts in KERNEL_PARTS.items() if part in parts)
        count = declared_slots.count
        asked = count.get(kernel) if isinstance(count, dict) else count
        return asked is None and slots[part][0] > 1

    while replace(built, slots=slots).slot_bytes > room:
        lowered = [part for part in slots if free(part)]
        if not lowered:
            break
        part = max(lowered, key=lambda each: (level * slots[each][0], slots[each][1]))
        slots[part] = (slots[part][0] - 1, slots[part][1])
    for part, (count, _) in slots.items():
        if count < wanted[part]:
            log(
                f"slots: {count} a {part} where the program's overlays would take "
                f"{wanted[part]}: L1 left {room:,} B"
            )
    return replace(built, slots=slots)


def shared(built):
    """`built` with the service overlay in the reader's slots (as large as its part
    at least, one at least) instead of a slot of its own."""
    slots = dict(built.slots)
    count, size = slots.get("reader", (1, 0))
    slots["reader"] = (count, max(size, built.service_part))
    return replace(built, slots=slots, service=0)


def held(built, alone):
    """The program parts `built`'s slots hold at once: its slots' count (a reader slot
    there only for the service, `alone`, holds none)."""
    return sum(count for count, _ in built.slots.values()) - alone


def choose(built, declared_slots, room, log=lambda message: None, level=False):
    """The service overlay's slot: its own (one more record) or the reader's shared,
    as `declared_slots.service` says, else as the L1 left (`room`) chooses; each
    fitted to the room, with why."""
    if not built.service_part:
        return fitted(built, declared_slots, room, log, level)
    alone = "reader" not in built.slots
    quiet = lambda message: None  # noqa: E731
    own = fitted(
        replace(built, service=built.service_part), declared_slots, room, quiet, level
    )
    common = fitted(shared(built), declared_slots, room, quiet, level)
    asked = declared_slots.service
    if asked not in (None, "own", "shared"):
        raise ValueError(f"service slot {asked!r}: 'own' or 'shared'")
    largest = max((size for _, size in built.slots.values()), default=0)
    if asked is not None:
        pick, why = asked, "as slots() asks"
    elif own.slot_bytes <= room and own.slots == built.slots:
        pick, why = "own", "the L1 left has the room"
    elif held(common, alone) != held(own, False):
        more = held(common, alone) > held(own, False)
        pick = "shared" if more else "own"
        why = f"it holds {max(held(common, alone), held(own, False))} program slots"
        why += f", not {min(held(common, alone), held(own, False))}"
    elif room - common.slot_bytes != room - own.slot_bytes:
        pick = "shared" if common.slot_bytes < own.slot_bytes else "own"
        why = f"it leaves {abs(common.slot_bytes - own.slot_bytes):,} B more of L1"
    else:
        pick = "own" if built.service_part > largest else "shared"
        why = "its part is the largest" if pick == "own" else "no slot is larger"
    chosen = (
        replace(built, service=built.service_part) if pick == "own" else shared(built)
    )
    made = fitted(chosen, declared_slots, room, log, level)  # its lowering logged
    log(f"service overlay: {'its own slot' if pick == 'own' else 'the reader slots'}"
        f" ({why})")  # fmt: skip
    return replace(made, why=why)


def dram_rows(built, reserve, device_banks):
    """The DRAM image, as uint32 rows of an interleaved tensor (page p in bank p % B,
    B = `device_banks`): every part's image in B pages, its copies in banks 0 to 7
    (core i reads bank i % 8); and {(number, part): (row of its first copy, bytes)}.
    `reserve`: bytes of room after them in each bank, for parts added later (zeros)."""
    copies = copies_in(device_banks)
    width = max(len(image) for image in built.images.values())
    rooms = -(-reserve // width)
    rows = np.zeros((device_banks * (len(built.images) + rooms), width // 4), np.uint32)
    placed = {}
    for index, (key, image) in enumerate(sorted(built.images.items())):
        words = np.frombuffer(image, np.uint32)
        rows[device_banks * index : device_banks * index + copies, : len(words)] = words
        placed[key] = (index, len(image))
    return rows, placed


def copies_in(device_banks):
    """The copies of a page the cores read (kOverlayBanks: core i reads bank i % 8);
    refused on a device with fewer DRAM banks than that."""
    copies = constants()["kOverlayBanks"]
    if device_banks < copies:
        raise ValueError(
            f"a device of {device_banks} DRAM banks: the overlays' images take a copy "
            f"in each of {copies} banks (kOverlayBanks)"
        )
    return copies


def area_words(built, placed, image_address, image_page_bytes, slot_base, most=None):
    """The overlay area's words as the host writes them at load: the header (table
    entries, each part's first slot, slots and slot bytes) and the table; after it the
    records of slots 4 and up, for kernels built with `most` slots of a part."""
    c = constants()
    most = c["kOverlaySlotsMax"] if most is None else most
    fixed, more = c["kOverlaySlotsFixed"], max(most - c["kOverlaySlotsFixed"], 0)
    words = np.zeros(area_bytes(most) // 4, np.uint32)
    numbers = [number for number, _ in built.images]
    words[c["kOverlayCount"]] = max(numbers) + 1 if numbers else 0
    words[c["kOverlayServiceSlot"] // 4] = built.service
    at = slot_base
    if built.service:  # its own slot first, its record one more than the reader's
        words[c["kOverlayServiceRecord"] // 4 + c["kOverlayAddress"]] = at
        at += built.service
    for index, part in enumerate(PARTS):
        count, size = built.slots.get(part, (0, 0))
        sizes = [size] * count
        if built.home is not None:  # slot 0 is the home part's alone
            sizes = [built.home.get(part, 0), *sizes]
        words[c["kOverlayBase"] + index] = at if sizes else 0
        words[c["kOverlaySlots"] + index] = len(sizes)
        words[c["kOverlaySlotBytes"] + index] = size
        for slot, taken in enumerate(sizes):  # each record's slot address
            record = (
                c["kOverlayRecords"] + 16 * (fixed * index + slot)
                if slot < fixed
                else c["kOverlayMoreRecords"] + 16 * (more * index + slot - fixed)
            )
            words[record // 4 + c["kOverlayAddress"]] = at
            at += taken
    for (number, part), (row, size) in placed.items():
        entry = (
            c["kOverlayTable"] + 8 * (c["kOverlayParts"] * number + PARTS.index(part))
        ) // 4
        words[entry] = image_address + row * image_page_bytes
        words[entry + 1] = size
    return words


def budget(free, rows):
    """The L1 budget table of a core as text, and whether `rows` ([(name, bytes)])
    fit the `free` bytes the runtime leaves for buffers."""
    used = sum(size for _, size in rows)
    lines = [f"  {name:<40} {size:>9,} B" for name, size in rows]
    over = f", {used - free:,} B too many" if used > free else ""
    lines.append(f"  {'total':<40} {used:>9,} B of {free:,} B{over}")
    return "\n".join(lines), used <= free
