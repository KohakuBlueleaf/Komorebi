"""The program of a class's pinned threads: a class of one handler whose files are the
lists' readers, one case an operation the threads' lines use."""

import inspect
from pathlib import Path

from komorebi.dsl.compile.checks import formats_held
from komorebi.dsl.compile.tiles.functions import traced_results
from komorebi.dsl.files import camel
from komorebi.dsl.front import front
from komorebi.dsl.threads.pinned.place import (
    ENTRY_WORDS,
    GIVE,
    OUT_WORDS,
    READ_WORDS,
    RING,
    TAKE,
)
from komorebi.dsl.tile import trace
from komorebi.dsl.tile.emit import emit
from komorebi.dsl.tile.ir import (
    F32,
    HANDLER_WAYS,
    KernelIR,
    PlanError,
    TensorParam,
    reason_of,
    way_of,
)
from komorebi.dsl.tile.lower import unit_program
from komorebi.dsl.tile.unit import UnitError
from komorebi.errors import ProgramError

DST = 4  # float32 tiles of a half of DST
FORMATS = {made.dtype: name for name, made in front.FORMATS.items()}

PROGRAM = '''"""{title}, made by komorebi.dsl.threads from {file}."""

import komorebi as km


class {name}(
    km.Program,
    compute={{"math_fidelity": "{fidelity}"}},
    startup=km.Startup("values", "values", "values"),
):
    """The lists of steps of each core's threads, followed by its movers and compute."""

    values: km.L1[km.fp32, {slots}, 32, 32] = km.own(push=None)
    flags: km.L1[km.u32, {flags}, 4] = km.own(push=None, raw=True)
    came: km.L1[km.u32, {flags}, 4] = km.own(push="mover_a", raw=True)
    token: km.L1[km.u32, {tokens}, 4] = km.own(push="pack", raw=True)
    ready: km.L1[km.u32, 16, 4] = km.own(push="pack", raw=True)
    out: km.L1[km.fp32, {out}, 32, 32] = km.own(push="pack")
{rings}

    @km.handler(
        km.kernel(
            reader="reader.hpp",
            writer="writer.hpp",
            compute="compute.hpp",
            entry="{space}::threads",
        )
    )
    def threads(self, {tensors}, plan: int, mark: int):
        """Each core's part of the threads."""
'''

READER = """// {title}: mover A's reads and arrivals for each core's threads.
#pragma once

#include "komorebi/device/movement/km_pinned.hpp"

namespace {space} {{

    constexpr uint32_t kRings[][2] = {{{ring_table}}};

    template <{types}>
    inline bool threads_reader(
        km::Movement& mover,
        const km_command_t& command,
        {takes},
        uint32_t plan,
        uint32_t mark
    ) {{
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* words = km::l1(plan);
        const volatile tt_l1_ptr uint32_t* read = words + words[1];
        {unused}
        km::PinnedReads reads(kRings);
        for (uint32_t at = 0; at < words[0]; at++, read += {read_words}) {{
            bool ok = true;
            switch (read[0]) {{
                case 0:
                    reads.land();
                    ok = km::pinned_arrived(
                        mover, command, kFieldFlags, kFieldCame, read[1], mark
                    );
                    break;
{reads}
                default:
                    break;
            }}
            if (!ok) {{
                return false;
            }}
        }}
        reads.land();
        return true;
    }}

}}  // namespace {space}
"""

WRITER = """// {title}: mover B's sends and writes for each core's threads.
#pragma once

#include "komorebi/device/movement/km_pinned.hpp"

namespace {space} {{

    template <{types}>
    inline bool threads_writer(
        km::Movement& mover,
        const km_command_t& command,
        {takes},
        uint32_t plan,
        uint32_t mark
    ) {{
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* words = km::l1(plan);
        const volatile tt_l1_ptr uint32_t* out = words + words[5];
        *km::l1(km::pinned_base(kFieldFlags)) = mark;
        {unused}
        for (uint32_t at = 0; at < words[4]; at++, out += {out_words}) {{
            const uint32_t cb = out[5] == 0 ? kFieldOut : kFieldReady;
            const uint32_t pages = out[5] == 0 ? {item} : 1;
            if (!mover.wait_front(cb, pages)) {{
                return false;
            }}
            const uint32_t from = km::pinned_from(kFieldValues, kFieldOut, out[5]);
            bool ok = true;
            switch (out[0]) {{
                case 0:
                    ok = km::pinned_send(
                        mover, command, kFieldValues, kFieldFlags, from, out
                    );
                    break;
{outs}
                default:
                    break;
            }}
            if (!ok) {{
                return false;
            }}
            noc_async_write_barrier();
            cb_pop_front(cb, pages);
        }}
        return true;
    }}

}}  // namespace {space}
"""

COMPUTE = """// {title}: what compute does for each core's threads.
#pragma once

#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "komorebi/device/core/km_pack_format.hpp"
{includes}

namespace {space} {{

    // `tiles` DST tiles from 0 into slots `slot` .. of the core's values.
    inline void packed(uint32_t tiles, uint32_t slot) {{
        for (uint32_t tile = 0; tile < tiles; tile++) {{
            pack_tile<true>(tile, kFieldValues, slot + tile);
        }}
    }}

    inline void threads_compute(
        km::Compute& compute, const km_command_t& command, uint32_t plan, uint32_t mark
    ) {{
        static_cast<void>(command), static_cast<void>(mark);
        invalidate_l1_cache();
        const volatile tt_l1_ptr uint32_t* words = km::l1(plan);
        const volatile tt_l1_ptr uint32_t* entry = words + words[3];
        for (uint32_t at = 0; at < words[2]; at++, entry += {entry_words}) {{
            const uint32_t what = entry[0], to = entry[1], tiles = entry[2];
            const uint32_t added = entry[3];
            if (what & {take}) {{  // a value the entry reads is packed
                if (!compute.wait_front<false>(kFieldToken, 1)) {{
                    return;
                }}
                cb_pop_front(kFieldToken, 1);
            }}
            switch (what & 0xffff) {{
{cases}
                default:
                    break;
            }}
            if (what & {give}) {{
                if (!compute.reserve_back(kFieldToken, 1)) {{
                    return;
                }}
                cb_push_back(kFieldToken, 1);
            }}
        }}
    }}

}}  // namespace {space}
"""

CAME = """
if (!compute.wait_front<false>(kFieldCame, 1)) {
    return;
}
cb_pop_front(kFieldCame, 1);
"""
READY = """
if (!compute.reserve_back(kFieldReady, 1)) {
    return;
}
cb_push_back(kFieldReady, 1);  // pack's: every value before it is in its slots
"""
ZERO = f"""
km::pack_format<kFieldValues>();
fill_tile_init();
for (uint32_t tile = 0; tile < tiles; tile += {DST}) {{
    const uint32_t some = tiles - tile < {DST} ? tiles - tile : {DST};
    tile_regs_acquire();
    for (uint32_t dst = 0; dst < some; dst++) {{
        fill_tile(dst, 0.0f);
    }}
    tile_regs_commit();
    tile_regs_wait();
    packed(some, to + tile);
    tile_regs_release();
}}
"""
ADD = f"""
reconfig_data_format_srca({{buffer}});
copy_init({{buffer}});
km::pack_format<kFieldValues>();
pack_reconfig_l1_acc(added);
for (uint32_t tile = 0; tile < tiles; tile += {DST}) {{{{
    const uint32_t some = tiles - tile < {DST} ? tiles - tile : {DST};
    tile_regs_acquire();
    for (uint32_t dst = 0; dst < some; dst++) {{{{
        copy_tile({{buffer}}, entry[4] + tile + dst, dst);
    }}}}
    tile_regs_commit();
    tile_regs_wait();
    packed(some, to + tile);
    tile_regs_release();
}}}}
pack_reconfig_l1_acc(0);
"""
OUT = f"""
if (!compute.reserve_back(kFieldOut, {{item}})) {{{{
    return;
}}}}
reconfig_data_format_srca({{buffer}});
copy_init({{buffer}});
km::pack_format<kFieldOut>();
for (uint32_t tile = 0; tile < tiles; tile += {DST}) {{{{
    const uint32_t some = tiles - tile < {DST} ? tiles - tile : {DST};
    tile_regs_acquire();
    for (uint32_t dst = 0; dst < some; dst++) {{{{
        copy_tile({{buffer}}, entry[4] + tile + dst, dst);
    }}}}
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t dst = 0; dst < some; dst++) {{{{
        pack_tile<true>(dst, kFieldOut, tile + dst);
    }}}}
    tile_regs_release();
}}}}
cb_push_back(kFieldOut, {{item}});
"""
TILE = """
reconfig_data_format_srca({first});
copy_init({first});
MATH((km_tile::{name}_init()));
km::pack_format<kFieldValues>();
for (uint32_t tile = 0; tile < tiles; tile++) {{
    tile_regs_acquire();
{copies}
    MATH((km_tile::{name}(0)));
    tile_regs_commit();
    tile_regs_wait();
    packed(1, to + tile);
    tile_regs_release();
}}
"""
PRODUCT = """
reconfig_data_format({right}, {left});
km::pack_format<kFieldValues>();
pack_reconfig_l1_acc(added);
{parts}
pack_reconfig_l1_acc(0);
"""
PART = """
matmul_block_init({left}, {right}, 0, {wide}, 1, {turns});
tile_regs_acquire();
for (uint32_t k = 0; k < entry[6]; k++) {{
    matmul_block(
        {left}, {right}, k, k * {columns} + {column}, 0, 0, {wide}, 1, {turns}
    );
}}
tile_regs_commit();
tile_regs_wait();
packed({wide}, to + {column});
tile_regs_release();
"""


def field(name):
    """The name of a state or a tensor argument in the program, none of its own."""
    return f"of_{name}"


def indented(text, by):
    return "\n".join(" " * by + line if line else line for line in text.split("\n"))


class Source:
    """The files of the program for `placed`, the lists' words, of class `owner`."""

    def __init__(self, owner, placed, names, slots, file):
        self.placed, self.names = placed, [field(name) for name in names]
        self.name = f"{owner.cls.__name__}Threads"
        self.space = f"{owner.cls.__name__.lower()}_threads"
        self.units = {}  # a tile function's key: (its C++ name, its unit program)
        self.formats = {"kFieldValues": "float32", "kFieldOut": "float32"} | {
            f"kFieldRing{n}": ring.dtype for n, ring in enumerate(placed.rings)
        }
        self.title = f"{owner.cls.__name__}'s pinned threads"
        most = max(len(core.arrivals) for core in placed.cores.values())
        tokens = max(core.tokens for core in placed.cores.values())
        compute = self.compute()  # first: it traces the tile functions
        rings = [
            f"    ring{n}: km.L1[km.{FORMATS[ring.dtype]}, {RING * ring.tiles}, 32, 32]"
            ' = km.own(push="mover_a")'
            for n, ring in enumerate(placed.rings)
        ]
        program = PROGRAM.format(
            title=self.title,
            file=file,
            name=self.name,
            space=self.space,
            fidelity=self.fidelity(),
            slots=slots,
            flags=rounded(most + 1),
            tokens=rounded(tokens + 1),
            out=2 * max(placed.most_out, 1),
            rings="\n".join(rings),
            tensors=", ".join(f"{name}: km.Tensor" for name in self.names),
        )
        self.files = {
            "threads.py": program,
            **self.movement(),
            "compute.hpp": compute,
            **{f"tile_{name}.hpp": emit(unit) for name, unit in self.units.values()},
        }

    def fidelity(self):
        """The products' one fidelity ("HiFi4" when none says)."""
        said = {
            self.placed.functions[case.function].fidelity or "HiFi4"
            for case in self.placed.cases
            if case.kind == "product"
        }
        if len(said) > 1:
            raise ProgramError(
                f"{self.title}: products at {' and '.join(sorted(said))}: a program "
                "has one fidelity; give every product's tile function the same"
            )
        return said.pop() if said else "HiFi4"

    def movement(self):
        placed, item = self.placed, max(self.placed.most_out, 1)
        reads = [
            f"case {n}:\n    ok = reads.ask(\n        mover, command, {field(name)}, "
            f"{ring}, read\n    );\n    break;"
            for n, (name, ring) in enumerate(placed.sources, 1)
        ]
        outs = [
            f"case {n}:\n    ok = km::write_pages(\n        mover, command, "
            f"{field(name)}, out[1], out[2], from\n    );\n    break;"
            for n, name in enumerate(placed.sinks, 1)
        ]
        kinds = [camel(name) for name in self.names]
        given = dict(
            title=self.title,
            space=self.space,
            types=", ".join(f"typename {kind}" for kind in kinds),
            takes=",\n        ".join(
                f"const {kind}& {name}" for kind, name in zip(kinds, self.names)
            ),
            ring_table=", ".join(
                f"{{kFieldRing{n}, {ring.tiles}}}"
                for n, ring in enumerate(placed.rings)
            )
            or "{0, 0}",
            unused=" ".join(f"static_cast<void>({name});" for name in self.names),
            reads=indented("\n".join(reads), 16),
            outs=indented("\n".join(outs), 16),
            read_words=READ_WORDS,
            out_words=OUT_WORDS,
            item=item,
        )
        return {
            "reader.hpp": READER.format(**given),
            "writer.hpp": WRITER.format(**given),
        }

    def compute(self):
        cases = []
        for number, case in enumerate(self.placed.cases):
            text = self.case(case).strip("\n")
            packs = text.replace("packed(", "pack_tile(0, kFieldValues, ")
            formats_held.checked_part(self.title, packs, self.formats)
            cases.append(
                f"case {number}: {{  // {self.said(case)}\n{indented(text, 4)}\n"
                "    break;\n}"
            )
        return COMPUTE.format(
            title=self.title,
            space=self.space,
            includes="\n".join(
                f'#include "tile_{name}.hpp"' for name, _ in self.units.values()
            ),
            cases=indented("\n".join(cases), 16),
            entry_words=ENTRY_WORDS,
            take=TAKE,
            give=GIVE,
        )

    def said(self, case):
        """A case in a comment's words."""
        name = getattr(self.placed.functions.get(case.function), "name", "")
        return f"{case.kind} {name}".strip()

    def buffer(self, ring):
        """The buffer of an operand's place."""
        return "kFieldValues" if ring is None else f"kFieldRing{self.number(ring)}"

    def number(self, ring):
        return self.placed.rings.index(ring)

    def case(self, case):
        """One case's lines: its operands' items waited for, its work, the items
        freed."""
        rings = [ring for ring in case.takes if ring is not None]
        waits = [
            f"if (!compute.wait_front(kFieldRing{self.number(ring)}, {ring.tiles})) "
            "{\n    return;\n}"
            for ring in rings
        ]
        frees = [
            f"cb_pop_front(kFieldRing{self.number(ring)}, {ring.tiles});"
            for ring in rings
        ]
        made = getattr(self, f"{case.kind}_case")(case).strip("\n")
        return "\n".join([*waits, made, *frees])

    def came_case(self, case):
        return CAME

    def ready_case(self, case):
        return READY

    def zero_case(self, case):
        return ZERO

    def add_case(self, case):
        return ADD.format(buffer=self.buffer(case.takes[0]))

    def out_case(self, case):
        return OUT.format(
            buffer=self.buffer(case.takes[0]), item=max(self.placed.most_out, 1)
        )

    def tile_case(self, case):
        name, _ = self.unit(case)
        buffers = [self.buffer(ring) for ring in case.takes]
        mixed = len({self.formats[buffer] for buffer in buffers}) > 1
        copies = []
        for n, buffer in enumerate(buffers):
            if mixed:  # unpack reads every tile as the format set last
                copies.append(f"    reconfig_data_format_srca({buffer});")
                copies.append(f"    copy_init({buffer});")
            copies.append(f"    copy_tile({buffer}, entry[{4 + n}] + tile, {n});")
        return TILE.format(first=buffers[0], name=name, copies="\n".join(copies))

    def product_case(self, case):
        left, right = (self.buffer(ring) for ring in case.takes)
        turns = case.takes[0].tiles
        parts = [
            PART.format(
                left=left,
                right=right,
                turns=turns,
                columns=case.columns,
                column=column,
                wide=min(DST, case.columns - column),
            ).strip("\n")
            for column in range(0, case.columns, DST)
        ]
        return PRODUCT.format(left=left, right=right, parts="\n".join(parts))

    def unit(self, case):
        """(C++ name, unit program) of a tile function on float32 tiles."""
        if case.function in self.units:
            return self.units[case.function]
        function = self.placed.functions[case.function]
        name, taken = function.name, {name for name, _ in self.units.values()}
        while name in taken:
            name += "_"
        self.units[case.function] = name, unit_of(function, name, len(case.takes))
        return self.units[case.function]


def unit_of(function, name, takes):
    """The unit program of `function` on `takes` float32 tiles."""
    parameters = [f"x{n}" for n in range(takes)]
    given = len(inspect.signature(function.function).parameters)
    said, code = f"the tile function {name}", getattr(
        function.function, "__code__", None
    )
    if code is not None:  # not Python's own +, -, *
        said += f" (line {code.co_firstlineno} of {Path(code.co_filename).name})"
    if getattr(function, "key", None) is None and given != takes:
        raise ProgramError(f"{said} takes {given} tiles, {takes} given")
    tensors = [TensorParam(each, False, F32) for each in parameters]
    result = TensorParam("result", True, F32)
    ir = KernelIR(name, [*tensors, result], [], {})
    try:
        with trace.Tracer(ir):
            proxies = [trace.TensorProxy(each) for each in tensors]
            out = trace.TensorProxy(result)
            for t in trace.grid(trace.num_tiles(proxies[0])):
                value = function.function(*(trace.load(p.tiles[t]) for p in proxies))
                if isinstance(value, tuple):
                    traced_results(ir, out, t, value)
                    raise PlanError("a pinned thread takes one result of it")
                trace.store(out.tiles[t], value)
        return unit_program(ir, "fp32", load_macro=True)
    except (PlanError, UnitError) as error:
        raise ProgramError(
            f"{said} cannot be compiled: {reason_of(error)}"
            + ("" if way_of(error) in HANDLER_WAYS else f"; {way_of(error)}")
        ) from error


def rounded(count):
    """The next power of two: one program for near sizes."""
    return 1 << (count - 1).bit_length()
