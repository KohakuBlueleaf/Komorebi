"""A class added to a live run (run.addon(program)): one more program of a run loaded
as a dict, its parts built against the loaded kernels on its own format tables, its
record in DRAM; run.load gives a group its buffers, in the switch area the load keeps
(by default what its L1 table leaves, less KEEP; session.load(buffers=N) states it)."""

import dataclasses
import hashlib
import json
import re
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from komorebi import abi, formats
from komorebi.device import native
from komorebi.errors import KomorebiError, ProgramError
from komorebi.program import overlay
from komorebi.program import several as programs
from komorebi.program.addon import code as added
from komorebi.program.checks import near
from komorebi.program.description import Program, check_families

# Bytes of the L1 left that the switch area does not take: L1 tensors the session
# makes while the run is live (placed from the top of L1 down).
KEEP = 64 * 1024
# The build's tables a buffer's format sets (tt-metal's chlkc_descriptors.h), one entry
# a buffer index: the four format tables, then the two tile sizes.
TABLES = (
    "unpack_src_format",
    "unpack_dst_format",
    "pack_src_format",
    "pack_dst_format",
)
SIZES = ("unpack_tile_size", "pack_tile_size")
DESCRIPTORS = "chlkc_descriptors.h"
# The file's line of the products' fidelity, a number tt-metal gives each name.
FIDELITY = re.compile(r"(MATH_FIDELITY = static_cast<ckernel::MathFidelity>\()\d+")
FIDELITIES = {"LoFi": 0, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
# Its line of the Dst register's mode: two halves in turn, or one whole.
DST_MODE = re.compile(r"(#define DST_SYNC_MODE DstSync::Sync)\w+")
# Parts of tt-metal's data-movement builds: their tables take its default options (no
# fp32 Dst, no unpack to Dst) whatever the compute's (kernel.cpp, set_build_options)
MOVERS = ("reader", "writer")


def spare_fields(placed):
    """The program fields an added class may take in a run loaded as a dict: every
    field after the loaded ones whose overlay number stays above the programs' own
    overlays (field p is overlay kOverlayService - 1 - p), each a record row."""
    service = overlay.constants()["kOverlayService"]
    return range(len(placed.programs), service - 1 - _own_end(placed))


def _own_end(placed):
    """The highest overlay number the load's programs' own overlays take, and those of
    the classes named ahead (numbered after them, in order: ahead_programs)."""
    last = placed.programs[-1]
    shift = last.overlay_shift + max(
        (each.number for each in last.overlays.values()), default=0
    )
    for other in _ahead_of(placed):
        shift += max((each.number for each in other.overlays.values()), default=0)
    return shift


def buffers_given(buffers):
    """session.load's `buffers=`: None (the area grows into the L1 left) or bytes."""
    if buffers is not None and (not isinstance(buffers, int) or buffers < 0):
        raise ValueError(f"buffers={buffers!r}: bytes, 0 or more, or None")
    return buffers


def ahead_programs(placed):
    """The programs a load's programs named ahead (Program.ahead(program)), each given
    the program field it takes when added, after the loaded ones."""
    out = _ahead_of(placed)
    last = placed.programs[-1]
    shift = last.overlay_shift + max(
        (each.number for each in last.overlays.values()), default=0
    )
    for field, other in enumerate(out, start=len(placed.programs)):
        other.program_field, other.overlay_shift, other.args_at = field, shift, 0
        other.added_own_shift = shift  # its own overlays' numbers, kept by the add
        shift += max((each.number for each in other.overlays.values()), default=0)
    return out


def ahead_own_kernels(placed):
    """The kernels where a class named ahead has a part of an own overlay (the load
    gives them a slot more: pay for use)."""
    return {
        kernel
        for other in _ahead_of(placed)
        for each in other.overlays.values()
        for kernel in each.sources
    }


def ahead_parts(placed):
    """The parts of the classes named ahead, their own overlays' too: the rows the
    load's room keeps for them (each within a row: the load built them, so the row,
    its widest image, holds any one); 0 for a load naming none."""
    return sum(
        len(made.parts())
        for other in _ahead_of(placed)
        for made in [programs.program_overlay(other, True), *own_overlays(other)]
    )


def _ahead_of(placed):
    out = []
    for program in placed.programs:
        for other in getattr(program, "added_ahead_programs", ()):
            if other not in out and other not in placed.programs:
                out.append(other)
    return out


def own_overlays(program):
    """An added class's own overlays as the run numbers them (programs.own_overlays),
    with the defines its parts read their args from L1 by when it has args."""
    given = {
        name: program.defines[name]
        for name in ("KM_ARGS_L1", "KM_ARGS_WRITER", "KM_ARGS_COMPUTE")
        if name in program.defines
    }
    return [
        dataclasses.replace(each, defines={**each.defines, **given})
        for each in programs.own_overlays(program)
    ]


def args_defines(program, cores):
    """Gives an added class with per-core args (a rectangle, a broadcast, self.x) the
    defines its parts read them from L1 by (KM_ARGS_L1: the record word that holds the
    row's address, from the control block; the writer's and compute's offsets in the
    row) and returns ([row words a core], row bytes); ([], 0) without args."""
    if program.args is None:
        return [], 0
    rows = [program.core_args(core) for core in range(cores)]
    widths = [max((len(row[k]) for row in rows), default=0) for k in range(3)]
    c = overlay.constants()
    program.defines = {
        **program.defines,
        "KM_ARGS_L1": str(
            c["kOverlayArea"] + c["kOverlayRecord"] + 4 * c["kRecordArgsL1"]
        ),
        "KM_ARGS_WRITER": str(widths[0]),
        "KM_ARGS_COMPUTE": str(widths[0] + widths[1]),
    }
    words = [
        [*r, *[0] * (widths[0] - len(r)), *w, *[0] * (widths[1] - len(w)), *k]
        for r, w, k in rows
    ]
    row_bytes = -(-4 * max(sum(widths), 1) // programs.CB_ALIGN) * programs.CB_ALIGN
    return words, row_bytes


def layout_of(backend, program):
    """({index: four words}, end) of `program`'s buffers in the switch area."""
    ordered = sorted(program.buffers, key=lambda buffer: buffer.index)
    start = backend.switch_start + backend.switch_shift
    return programs.buffer_layout(
        programs.program_cbs(ordered), start, backend.card.cb_align
    )


def pad_reserve(backend, placed, reserve):
    """The end of a switch run's buffers: the largest program's, or one named ahead's,
    then one alignment more, so every group has the area's buffer (switch_pad, one
    index on every group) that grow_area resizes."""
    ahead = ahead_programs(placed)
    used = {b.index for p in [*placed.programs, *ahead] for b in p.buffers}
    used |= {cb[0] for cb in backend._runtime_cbs()}
    # the highest free index: a class made later takes the low ones first
    backend.switch_pad = max(set(range(programs.OUTPUT_BUFFERS * 2)) - used)
    backend.switch_loaded = len(placed.programs)
    backend.added_own = set()  # the overlay numbers added classes' own overlays took
    # the entry command's code in the service overlay, for a class ahead with its own
    backend.added_entry = bool(ahead_own_kernels(placed))
    # the load command's row read is built only for a class named ahead with args
    backend.switch_args = any(other.args is not None for other in ahead)
    for other in ahead:
        backend.card.hand_nocs(other)
        _, row_bytes = args_defines(other, placed.cores)
        reserve = max(reserve, _args_at(layout_of(backend, other)[1]) + row_bytes)
    align = programs.CB_ALIGN
    return -(-reserve // align) * align + align


def _args_at(end):
    """Where an added class's per-core row goes: after its buffers, aligned."""
    return -(-end // programs.CB_ALIGN) * programs.CB_ALIGN


def ahead_overlays(backend, placed, number, recipes):
    """The parts of the classes named ahead, built with group 0's kernels and each
    class's own format tables (own_recipes), so the slots are sized by them too."""
    if not placed.switch or number != 0:
        return []
    run = SimpleNamespace(backend=backend, programs=list(placed.programs))
    by_part = {overlay.TARGETS[target]: recipe for target, recipe in recipes.items()}
    out = []
    for other in ahead_programs(placed):
        mine = own_recipes(run, other, by_part)
        made = [programs.program_overlay(other, True), *own_overlays(other)]
        out += [_Own(each, mine) for each in made]
    return out


def home_overlays(placed, number, recipes):
    """Every program's own overlays for group `number` of a switching run: those of a
    program another group holds are built with that group's recipes ({target: Recipe}
    by group), so its buffers' format tables and Dst mode are its own, as its part's."""
    home = {i: at for at, group in enumerate(placed.groups) for i in group.programs}
    out = []
    for index, owner in enumerate(placed.programs):
        at = home.get(index, number)
        made = programs.own_overlays(owner)
        if at == number:
            out += made
            continue
        by_part = {overlay.TARGETS[target]: r for target, r in recipes[at].items()}
        out += [_Own(each, by_part) for each in made]
    return out


class _Own:
    """A class's overlay whose parts are built with its own recipes (build_overlays
    calls build_part when an overlay has one)."""

    def __init__(self, made, recipes):
        self.made, self.recipes = made, recipes

    def __getattr__(self, name):
        return getattr(self.made, name)

    def build_part(self, recipe, kernel, part, cache, size):
        own = self.recipes.get(part, recipe)
        return overlay.build_part_cached(own, self.made, kernel, part, cache, size)[0]


def build_ahead(card, backend, room, placed):
    """At a load: the parts of the classes named ahead built against group 0's kernels
    and fitted slots into the parts' cache, so the add finds them built."""
    run = SimpleNamespace(backend=backend, programs=list(placed.programs))
    for other in ahead_programs(placed) if room is not None else ():
        started = time.perf_counter()
        group = _own_group(run, other, room.groups[0])
        hits = [
            hit
            for made in [programs.program_overlay(other, True), *own_overlays(other)]
            for _, _, _, hit in added._parts(card, group, made)
        ]
        card.log(
            f"ahead {other.name}: {len(hits)} parts in "
            f"{time.perf_counter() - started:.2f} s ({sum(hits)} built before)"
        )


def _own_group(run, program, group):
    """Group `group` with the added class's own recipes (own_recipes)."""
    return dataclasses.replace(group, recipes=own_recipes(run, program, group.recipes))


def _table(text, name):
    """The values of every table `name` in a descriptors file (each copy alike)."""
    found = re.findall(rf"\b{name}\[(\d+)\] = \{{\s*([\d,\s]*?)\s*\}};", text)
    return [int(value) for value in found[0][1].split(",")] if found else None


def _with_table(text, name, values):
    pattern = rf"(\b{name}\[\d+\] = \{{\s*)([\d,\s]*?)(\s*\}};)"
    joined = ",".join(str(value) for value in values)
    return re.sub(pattern, lambda m: m.group(1) + joined + m.group(3), text)


def _descriptors(recipe):
    """The folder of the kernel build's descriptors file among `recipe`'s includes."""
    words = list(recipe.includes)
    for index, word in enumerate(words):
        folder = word[2:] if word.startswith("-I") and len(word) > 2 else None
        if word == "-I" and index + 1 < len(words):
            folder = words[index + 1]
        if folder and not Path(folder).is_absolute():  # as compile_command reads it
            folder = (recipe.elf.parent / folder).resolve()
        if folder and (Path(folder) / DESCRIPTORS).is_file():
            return Path(folder)
    return None


def _loaded_formats(run):
    """([format or "" a buffer index], {index: unpack mode}) of the load's buffers: the
    runtime's, the slots', the area's and the loaded programs' (an added one's are in
    no kernel build)."""
    backend = run.backend
    names = [""] * len(_format_indices(run))
    for index, fmt, *_ in backend._runtime_cbs():
        names[index] = fmt
    names[backend.slot_index] = names[backend.switch_pad] = "uint32"
    for program in run.programs[: backend.switch_loaded]:
        for buffer in program.buffers:
            names[buffer.index] = buffer.format
    modes = dict(run.programs[0].compute.get("unpack_to_dest_mode", {}))
    return names, modes


def _format_indices(run):
    """The buffer indices of the load's chip (Device.buffer_indices: 64 on Blackhole,
    32 on Wormhole), each with its format in the tables."""
    return range(run.backend.card.device.buffer_indices())


def own_recipes(run, program, recipes):
    """{part: Recipe}: `recipes` compiling with a copy of the kernel's descriptors file
    with the class's formats and unpack modes at its indices, its Dst mode and its
    products' fidelity (first among the includes). Refused when the load's tables are
    not made alike, or its formats change another index's entry."""
    module = run.backend.card.module
    arch = run.backend.card.device.arch()  # the open device's, not the runtime's
    compute = run.programs[0].compute
    flags = (
        bool(compute.get("fp32_dest_acc_en")),
        bool(compute.get("bfp8_pack_precise")),
    )
    names, modes = _loaded_formats(run)
    mine, own = list(names), dict(modes)
    given, pad = program.compute.get("unpack_to_dest_mode", {}), run.backend.switch_pad
    # the resident kernels read no buffer by its format: a part reads its own entries
    for buffer in program.buffers:
        if buffer.index == pad and buffer.format != names[pad]:
            raise added.AddError(
                f"{program.name}: buffer {pad} is {buffer.format} and it is the switch "
                f"area's own index ({names[pad]})"
            )
        mine[buffer.index] = buffer.format
        own[buffer.index] = given.get(buffer.index, "Default")

    def tables(buffers, unpack, mover):
        listed = [unpack.get(index, "Default") for index in _format_indices(run)]
        fp32, bfp8 = (False, False) if mover else flags
        made = module.format_tables(buffers, fp32, listed, bfp8, arch)
        return dict(zip(TABLES, made, strict=True))

    base = {mover: tables(names, {} if mover else modes, mover) for mover in (0, 1)}
    wanted = {mover: tables(mine, {} if mover else own, mover) for mover in (0, 1)}
    indices = {buffer.index for buffer in program.buffers}
    out, cache = dict(recipes), native.cache_directory() / "descriptors"
    for part, recipe in recipes.items():
        folder, mover = _descriptors(recipe), int(part in MOVERS)
        if mover and near.DEFINE in program.defines:  # one island's alone
            recipe = out[part] = near.movers(recipe)
        if folder is None:
            continue
        text = (folder / DESCRIPTORS).read_text()
        for name in TABLES:
            have = _table(text, name)
            if have is None:
                continue
            if have != list(base[mover][name]):
                raise added.AddError(
                    f"{program.name}: the loaded kernels' {name} ({part}) is not the "
                    "one the load's buffers give; the added class's tables cannot be "
                    "made beside it"
                )
            if any(
                wanted[mover][name][i] != have[i]
                for i in _format_indices(run)
                if i not in indices
            ):
                raise added.AddError(
                    f"{program.name}: its formats change the loaded kernels' {name} "
                    "(the shared Dst format): load it at the start"
                )
            text = _with_table(text, name, wanted[mover][name])
        for name in SIZES:
            have = _table(text, name)
            if have is not None:
                raw = getattr(program, "raw_indices", set())
                for buffer in program.buffers:
                    have[buffer.index] = (  # a raw field's: its page's bytes
                        buffer.page_bytes
                        if buffer.index in raw
                        else formats.tile_bytes(buffer.format)
                    )
                text = _with_table(text, name, have)
        fidelity = program.compute.get("math_fidelity") or "HiFi4"  # tt-metal's own
        text = FIDELITY.sub(rf"\g<1>{FIDELITIES[fidelity]}", text)
        whole = program.compute.get("dst_full_sync_en")  # its start-up sets it
        text, set_ = DST_MODE.subn(rf"\g<1>{'Full' if whole else 'Half'}", text)
        if whole and not mover and not set_:
            raise added.AddError(
                f"{program.name}: the loaded kernels' descriptors ({part}) name no Dst "
                "mode, and the class needs the whole Dst"
            )
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        made = cache / digest
        made.mkdir(parents=True, exist_ok=True)
        if not (made / DESCRIPTORS).is_file():
            overlay.write_into(made / DESCRIPTORS, text)
        out[part] = dataclasses.replace(
            recipe, includes=(f"-I{made}", *recipe.includes)
        )
    return out


def _check_included(recipe, made, kernel, part):
    """The part was compiled with the copy of the descriptors file given it."""
    folder = _descriptors(recipe)
    if folder is None:
        return
    index = native.cache_directory() / "overlays" / "built"
    index = index / f"{overlay.built_key(recipe, made, kernel)}-{part}.json"
    files = json.loads(index.read_text())["files"]
    if str((folder / DESCRIPTORS).resolve()) not in files:
        raise added.AddError(
            f"{made.name}: its {part} part was not compiled with its own format tables"
        )


def grow_area(backend, descriptor, rows, placed):
    """The switch area grown to `buffers=` bytes from its start, or by default into
    the L1 the table `rows` leaves, less KEEP; rows' first row says the new size."""
    given = getattr(backend, "added_buffers", None)
    if given == 0:
        return
    align = programs.CB_ALIGN
    free = backend.card.l1()[1]
    left = free - sum(size for _, size in rows)
    have = backend.switch_base + backend.switch_reserve - backend.switch_start
    if given is None:
        extra = max(0, left - KEEP) // align * align
    else:
        extra = -(-max(0, given - have) // align) * align
        if extra > left:
            raise ProgramError(
                f"buffers={given:,}: the switch area for added programs would take "
                f"{extra:,} B more and the load's L1 leaves {left:,} B"
            )
    if extra:
        descriptor.grow_cb(backend.switch_pad, extra)
        backend.switch_reserve += extra
    rows[0] = ("circular buffers (programs, added ones' area)", backend.switch_reserve)
    backend.card.log(
        f"switch area for added programs: {have + extra:,} B from the runtime's "
        f"buffers ({'buffers=' if given is not None else 'the L1 left'}"
        f"{given if given is not None else f' less {KEEP:,} B'})"
    )


def _kernel_wide(compute):
    """{option: value} of the compute options that are one a kernel (all but the
    unpack modes, the fidelity and Dst's mode, which a part has of its own:
    own_recipes), unset ones left out."""
    flags = programs.compute_config(compute)["flags"]
    own = programs.OWN_OPTIONS
    return {name: value for name, value in flags if value and name not in own}


def refused(run, program, island=False):
    """Why `program` cannot be added to `run`, by name; "" when it can (`island`: the
    run is one island's, added by IslandRun.addon on every island)."""
    loaded = run.programs[0]
    if not isinstance(program, Program) or program.form() != "program":
        return (
            f"{getattr(program, 'name', program)}: a class added to a live run is "
            'made in the runtime\'s form (form="runtime")'
        )
    if program in run.programs and run.programs.index(program) not in run._removed:
        return f"{program.name}: a program of this run already"
    try:
        programs.check(program, run.cores)
    except ProgramError as error:
        return str(error)
    if run._switch is None or not hasattr(run.backend, "switch_start"):
        return (
            f"{program.name}: the run was not loaded as a dict ({{program: group}}): "
            "only a run whose groups switch program has the load command and the "
            "switch area an added program takes"
        )
    if getattr(run.backend, "split", None) is not None:
        return (
            f"{program.name}: a card split into islands (one launch, its programs in "
            "the kernel form)"
        )
    if run.island_ranks != run._workers and not island:
        return (
            f"{program.name}: one island's run of an island run: add it through the "
            "run session.load returned (its addon adds it on every island)"
        )
    if getattr(run.backend, "trace_cap", 0):
        return f"{program.name}: a traced run (the trace buffer is placed at launch)"
    if getattr(program, "merged_sources", None) is not None:
        return f"{program.name}: a merged program (merge its sources with the load's)"
    kernel_wide = _kernel_wide(program.compute)
    for name, value in _kernel_wide(loaded.compute).items():
        if kernel_wide.get(name) != value:
            return (
                f"{program.name}: compute option {name} is {kernel_wide.get(name)} "
                f"and the loaded kernels' {value}: one a compute kernel, built at "
                "the load"
            )
    if set(kernel_wide) - set(_kernel_wide(loaded.compute)):
        name = sorted(set(kernel_wide) - set(_kernel_wide(loaded.compute)))[0]
        return (
            f"{program.name}: compute option {name} is {kernel_wide[name]} and the "
            "loaded kernels' None: one a compute kernel, built at the load"
        )
    if program.opt != loaded.opt:
        return f"{program.name}: opt levels {program.opt} and the load's {loaded.opt}"
    if (program.kernel_noc("reader"), program.kernel_noc("writer")) != (
        loaded.kernel_noc("reader"),
        loaded.kernel_noc("writer"),
    ):
        return f"{program.name}: other NoCs than the loaded kernels'"
    if program.args is not None and not getattr(run.backend, "switch_args", False):
        return (
            f"{program.name}: per-core args (a rectangle, a broadcast, self.x) need "
            "the load command's row read, built only when a class with them is named "
            "with Program.ahead(...) before the load"
        )
    room = getattr(run.backend, "room", None)
    entered = getattr(run.backend, "added_entry", False) or (room and room.entered)
    if program.overlays and not entered:
        return (
            f"{program.name}: overlays of its own need the entry command's code, built "
            "only when a class with them is named with Program.ahead(...) before the "
            "load (or the program names slot bytes)"
        )
    if program.messages is not None:
        return (
            f"{program.name}: a dynamic handler (its queues and tables are set at the "
            "launch)"
        )
    if programs.runs_chains(program):
        return programs.chain_switch_refusal(program)
    if programs.shared_indices(program):
        return programs.shared_refusal(program, "an added")
    runtime = {cb[0] for cb in run.backend._runtime_cbs()} | {run.backend.slot_index}
    clash = sorted({b.index for b in program.buffers} & runtime)
    high = [b for b in program.buffers if b.index >= programs.SWITCH_BUFFERS]
    if clash or high:
        named = ", ".join(map(programs.buffer_named, high))
        which = clash or f"from {programs.SWITCH_BUFFERS}"
        return (
            f"{program.name}: buffer indices {which}: the "
            f"runtime's own (a switch run's programs take 0 to "
            f"{programs.SWITCH_BUFFERS - 1}, not {sorted(runtime)})"
            + (f"; above them: {named}" if high else "")
        )
    try:
        check_families(
            program.name,
            [*program.buffers, *(b for p in run.programs for b in p.buffers)],
            program.compute,
        )
    except ProgramError as error:
        return f"{error} (the loaded programs' buffers and the added one's)"
    return ""


def add(run, program):
    """run.addon(program): `program` one more program of the live run; returns its
    program field. Nothing is written to the card when it is refused."""
    return _commit(run, program, _prepared(run, program, _shift_of(run, program)))


def add_islands(runs, program, defines):
    """IslandRun.addon(program): `program` (or a list, one an island) one more program
    of every island's run (`runs`), all or none: each island's checks and parts (built
    with its `defines`, one an island) first, then its record, rows, parts, entries; one
    program field and one overlay numbering on every island. Returns the field."""
    each = one_an_island(program, len(runs))
    program = each[0]
    fields = sorted({next_field(run) for run in runs})
    if len(fields) != 1:
        raise added.AddError(
            f"{program.name}: the islands' runs give it the fields {fields}: an added "
            "class takes the same field on every island"
        )
    own = {id(one): (one, one.defines) for one in each}
    names = {name for each_defines in defines for name in each_defines}
    for one, given in zip(each, defines):
        one.defines = {**own[id(one)][1], **given}
    try:
        shift = _shift_of(runs, program)
        prepared, fields = [], []
        for step in ("prepare", "commit"):
            for island, run in enumerate(runs):
                try:
                    if step == "prepare":
                        prepared.append(_prepared(run, each[island], shift, True))
                    else:
                        fields.append(_commit(run, each[island], prepared[island]))
                except KomorebiError as error:  # a device's refusal too
                    error.added_island = island  # IslandRun names it
                    error.added_step = step  # "commit": earlier islands took it
                    raise
        return fields[0]
    finally:
        for one, kept in own.values():  # the island's off again, the add's own kept
            made = {n: v for n, v in one.defines.items() if n not in names}
            one.defines = {**kept, **made}


def one_an_island(program, islands):
    """[the program of each island]: `program` on every one, or a list given so."""
    if not isinstance(program, list | tuple):
        return [program] * islands
    if len(program) != islands:
        raise added.AddError(
            f"{len(program)} programs for {islands} islands: one an island, or one "
            "program for all"
        )
    return list(program)


def next_field(run):
    """The program field the next added class takes: a removed one's, else a new one."""
    return min(run._removed, default=len(run.programs))


def _shift_of(runs, program):
    """The own overlays' shift: the one the load gave a class named ahead, else the
    lowest free on every run of `runs` (a run, or each island's)."""
    runs = list(runs) if isinstance(runs, list | tuple) else [runs]
    field = next_field(runs[0])
    shift = getattr(program, "added_own_shift", None)
    if shift is None or program.program_field != field:
        shift = _ahead_twin_shift(runs, program, field)
    if shift is None:
        shift = _own_shift(runs, program, field)
    return shift


def _ahead_twin_shift(runs, program, field):
    """The own overlays' shift the load gave a class of the same kind named ahead
    (Program.ahead), not added itself, for this `field`: an instance made later (its
    tensors made after the load) then builds its parts as the load built the named
    one's, so they fit the slots kept for it. None when there is no such class."""
    for loaded in runs[0].programs:
        for other in getattr(loaded, "added_ahead_programs", ()):
            if (
                other is not program
                and type(other) is type(program)
                and other.name == program.name
                and not getattr(other, "added_live", False)
                and getattr(other, "program_field", None) == field
            ):
                return getattr(other, "added_own_shift", None)
    return None


def _prepared(run, program, shift, island=False):
    """Everything of an add that writes nothing to the card: the checks, the field,
    the rows, the layout and the parts built; a namespace for _commit."""
    why = refused(run, program, island)
    if why:
        raise added.AddError(why)
    run._check_alive()
    field = next_field(run)
    if field not in run._switch.get("spare", {}):
        raise added.RoomError(
            f"{program.name}: the run holds {field} programs, as many as its command "
            "words can name beside its overlays: remove an added class "
            "(run.remove(program))"
        )
    backend, started = run.backend, time.perf_counter()
    card = backend.card
    service = overlay.constants()["kOverlayService"]
    if service - 1 - field in backend.added_own:
        raise added.AddError(
            f"{program.name}: field {field}'s overlay number {service - 1 - field} is "
            "an added class's own overlay; fewer or lower own overlays"
        )
    program.program_field, program.overlay_shift, program.args_at = field, shift, 0
    card.hand_nocs(program)
    rows, row_bytes = args_defines(program, run.cores)
    layout, end = layout_of(backend, program)
    at, end = _args_at(end), _args_at(end) + row_bytes
    start = backend.switch_start + backend.switch_shift
    if end - start > area(backend):
        raise added.AddError(
            f"{program.name}: its buffers take {end - start:,} B and the switch area "
            f"holds {area(backend):,} B{largest(program)}: give smaller blocks or "
            "fields, or a larger area at the load (session.load(..., buffers=N), or "
            "Program.ahead(program))"
        )
    made = programs.program_overlay(program, True)
    room = backend.room
    if room is None:
        raise added.AddError(
            f"{program.name}: the load reserved no room for added code (reserve=0)"
        )
    images, cached = {}, True
    group = _own_group(run, program, room.groups[0])
    for kernel, part, linked, hit in added._parts(card, group, made):
        _check_included(group.recipes[part], made, kernel, part)
        images[part], cached = linked.image, cached and hit
    own = _own_parts(run, program, group)
    _check_room(room, program, [images, *(each for _, _, each in own)])
    return SimpleNamespace(
        field=field, rows=rows, row_bytes=row_bytes, layout=layout, at=at, end=end,
        start=start, made=made, images=images, cached=cached, own=own,
        started=started, built_s=time.perf_counter() - started,
    )  # fmt: skip


def area(backend):
    """The bytes of a core's L1 an added class's buffers and rows may take."""
    return backend.switch_end() - backend.switch_start - backend.switch_shift


def largest(program):
    """The largest buffers of a class, each with the line that holds it, for the refusal
    of one that does not fit; "" for a program without a build's report."""
    report = getattr(getattr(program, "built", None), "report", [])
    sizes = [re.fullmatch(r"  (k\w+) \(.* (\d+) B; (.*)", line) for line in report]
    sizes = sorted((m for m in sizes if m), key=lambda m: -int(m[2]))[:2]
    each = [f"{m[1]} {int(m[2]):,} B ({m[3]})" for m in sizes]
    return f", the largest {'; '.join(each)}" if each else ""


def args_rows(rows, cores, row_bytes, device_banks):
    """The per-core rows as an interleaved tensor's pages: core i reads bank i % 8 at
    its row i // 8 (km_overlay_core.hpp), page (i // 8) * B + i % 8 of B banks."""
    copies = overlay.copies_in(device_banks)
    page = [core // copies * device_banks + core % copies for core in range(cores)]
    table = np.zeros((page[-1] + 1, row_bytes // 4), np.uint32)  # B = 8: a row a core
    for core, row in enumerate(rows):
        table[page[core], : len(row)] = row
    return table


def _commit(run, program, p):
    """The add's writes to the card (its parts placed, its rows, its record, its own
    overlays' entries) and the run's tables; returns the field."""
    backend, card, field = run.backend, run.backend.card, p.field
    placed = added._place(run, p.made, [p.images])[0]
    table = [placed.get(part, (0, 0)) for part in overlay.PARTS]
    words = programs.record_words(field, p.layout, table)
    # the classes removed before it: a core that has not seen so many empties the slots
    # where parts of the field's class before may be (program_switch)
    words[overlay.constants()["kRecordField"]] |= run._switch.get("removals", 0) << 8
    tensors = []
    if (
        p.rows
    ):  # the per-core rows: a DRAM page a core, copied by the load (kRecordArgs)
        c = overlay.constants()
        table = args_rows(p.rows, run.cores, p.row_bytes, card.dram_banks)
        rows_tensor = programs.words_tensor(card, table)
        backend.io.append(rows_tensor)
        tensors.append(rows_tensor)
        if rows_tensor.aligned_page_bytes != p.row_bytes:
            raise added.AddError(
                f"{program.name}: rows of {p.row_bytes} B are not pages"
            )
        words[c["kRecordArgs"]] = rows_tensor.address
        words[c["kRecordArgsBytes"]] = p.row_bytes
        words[c["kRecordArgsL1"]] = p.at
    address, row = run._switch["spare"].pop(field)
    _write_record(run, row, words)
    backend.switch_layouts[field] = p.layout
    run._switch["records"][field] = address
    entries_s, own = _own_entries(run, p.own)
    if field < len(run.programs):
        run.programs[field] = program
        run._removed.discard(field)
    else:
        run.programs.append(program)
        if run._holds is not None:  # over the cores the loaded programs' holds cover
            cores = len(run._holds[0]) if run._holds else run.cores
            run._holds.append(np.zeros(cores, bool))
    program.added_live = True  # a refusal naming the class's programs tells it
    # of the memory the run's programs share, what its buffers and rows take
    program.added_bytes = p.end - p.start
    parts = [placed, *own]
    run._switch.setdefault("held", {})[field] = SimpleNamespace(
        row=row,
        tensors=tensors,
        offsets={
            a - backend.room.address(0) for each in parts for a, _ in each.values()
        },
        numbers={number for number, _, _ in p.own},
    )
    for thread in run.threads.values():  # kmx_load reaches it
        thread.write_records(run._switch)
    card.log(
        f"added program {program.name} as field {field}: parts "
        f"{ {part: len(i) for part, i in p.images.items()} } built in "
        f"{p.built_s * 1e3:.1f} ms{' (cached)' if p.cached else ''}; buffers "
        f"{p.end - p.start:,} B in the switch area; "
        f"{time.perf_counter() - p.started:.2f} s"
        + (
            f"; own overlays {sorted(number for number, _, _ in p.own)}, their entries "
            f"sent to every core in {entries_s * 1e3:.1f} ms"
            if p.own
            else ""
        )
    )
    return field


def _write_record(run, row, words):
    """A program's record into its row: a copy in each bank a core reads, as loaded."""
    card, tensor = run.backend.card, run._switch["tensor"]
    page = np.zeros((overlay.copies_in(card.dram_banks), tensor.page_bytes), np.uint8)
    page[:, : words.nbytes] = np.frombuffer(words.tobytes(), np.uint8)
    card.write(tensor, page, first=card.dram_banks * row)


def remove(run, program):
    """run.remove(program): takes an added class out of the live run once the run's
    commands have ended. Its field, its parts' room and its own overlays' numbers go to
    the next one; a load of it, by a thread's or a graph's old words, gives up."""
    field = run.program_field(program)
    if field not in run._switch.get("held", {}):
        raise added.AddError(
            f"{program.name}: loaded with the run; run.remove takes out a class added "
            "by run.addon"
        )
    getattr(run, "stands_in", run).drain(threads=False)  # a prebuild's own run
    backend, held = run.backend, run._switch["held"].pop(field)
    c = overlay.constants()
    words = np.zeros(c["kRecordBytes"] // 4, np.uint32)
    words[c["kRecordField"]] = 0xFF  # no field: a load of the record gives up
    _write_record(run, held.row, words)
    run._switch["spare"][field] = (run._switch["records"][field], held.row)
    run._switch["removals"] = run._switch.get("removals", 0) + 1
    for offset in held.offsets:
        del backend.room.taken[offset]
    for group in backend.room.groups:
        group.numbers -= held.numbers
    backend.added_own -= held.numbers
    for tensor in held.tensors:
        backend.io.remove(tensor)
        tensor.free()
    if run._holds is not None:
        run._holds[field][:] = False
    run._removed.add(field)
    program.added_live = False
    backend.card.log(
        f"removed program {program.name}, field {field}: {backend.room.left():,} B of "
        f"{backend.room.bytes:,} of the room are free"
    )


def _check_room(room, program, builds):
    """Refuses, before anything is written, an add whose parts (the class's, then its
    own overlays', as they are placed) do not fit the room the load reserved."""
    trial = dataclasses.replace(room, taken=dict(room.taken))
    for images in builds:
        places = added._places(trial, program, [images])
        trial.taken |= {at: len(image) for image, at in places.items()}


def _own_shift(runs, program, field):
    """The shift of an added class's own overlays (each declared number + shift): the
    lowest that leaves every number free (the run's overlays, added code, earlier added
    classes' own) on every run of `runs` (a run, or each island's) and below every
    program field's overlay up to `field` and the last one given."""
    if not program.overlays:
        return 0
    service = overlay.constants()["kOverlayService"]
    taken = set()
    for run in runs if isinstance(runs, list | tuple) else [runs]:
        backend, room = run.backend, run.backend.room
        taken |= set(backend.added_own) | {
            n for each in (room.groups if room else ()) for n in each.numbers
        }
        taken |= {each.number for each in (room.added.values() if room else ())}
    first = runs[0] if isinstance(runs, list | tuple) else runs
    # field p is overlay service - 1 - p
    lowest = service - 1 - max(field, len(first.programs) - 1)
    numbers = [each.number for each in program.overlays.values()]
    for shift in range(lowest):
        mine = {number + shift for number in numbers}
        if max(mine) < lowest and not mine & taken:
            return shift
    raise added.AddError(
        f"{program.name}: no overlay numbers left for its own overlays "
        f"{sorted(numbers)} below its field's {lowest}"
    )


def _own_parts(run, program, group):
    """[(number, name, {part: image})] of an added class's own overlays, built against
    `group` (its own recipes); refused by name where a kernel has one slot (a part of
    the class runs from one while it loads its own overlay into another)."""
    out = []
    for made in own_overlays(program):
        images = {}
        for kernel, part in made.parts():
            count = group.slots.get(part, (0, 0))[0]
            if count == 1:
                raise added.AddError(
                    f"{program.name}: its own overlay {made.name} has a {kernel} part "
                    f"and the load gave the {kernel} one slot; name the class with "
                    "Program.ahead(...) before the load, or Program.slots(count=2)"
                )
        for kernel, part, linked, _ in added._parts(run.backend.card, group, made):
            _check_included(group.recipes[part], made, kernel, part)
            images[part] = linked.image
        out.append((made.number, made.name, images))
    return out


def _own_entries(run, own):
    """Places an added class's own overlays' parts into the room and sends each group
    the entry command of each (the service overlay writes the table entry, each part's
    bank address and bytes, in every core's overlay area); returns its seconds and
    where the parts are."""
    where = []
    if not own:
        return 0.0, where
    backend, started = run.backend, time.perf_counter()
    entry = abi.headers()["KM_HANDLER_ENTRY"]
    sender = getattr(run, "stands_in", run)  # a prebuild's: the mock run
    for number, name, images in own:
        made = SimpleNamespace(name=name, number=number)
        placed = added._place(run, made, [images])[0]
        where.append(placed)
        words = added.entry_words(number, False, placed)
        part = run._flag_part if run.island_ranks != run._workers else 0
        handles = [  # the groups in flat ranks; an island's run sends its part only
            sender._queue_command(
                entry, (each.first + run.island_first, each.count), words, False, part
            )
            for each in backend.room.groups
        ]
        for handle in handles:
            event = sender.wait(handle, 30.0)
            if event.kind != "done":
                raise added.AddError(
                    f"{name}: the entry command of its own overlay {number} ended "
                    f"{event.kind}: {event}"
                )
        for each in backend.room.groups:
            added._mirror(run, each, number, words)
            each.numbers.add(number)
        backend.added_own.add(number)
    return time.perf_counter() - started, where
