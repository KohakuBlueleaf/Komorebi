"""The session's loads: a program onto the card or its islands, the backend's Card,
the kernel buffer's resize."""

import copy
import os
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

from komorebi import abi
from komorebi.device import chips, extents, kernel_buffer, mock, native, remembered
from komorebi.device.channel import CHUNK_DEFAULT
from komorebi.errors import (
    KernelSizeError,
    KomorebiError,
    L1BudgetError,
    NoDispatcher,
    ProgramError,
    StartError,
)
from komorebi.program import several as programs
from komorebi.program import thread as thread_module
from komorebi.program.addon import code as added
from komorebi.program.addon import program as added_program
from komorebi.program.checks import instructions as insn_check
from komorebi.program.checks import near as near_module
from komorebi.program.checks import stack as stack_module
from komorebi.program.description import (
    Program,
    guard_says,
    unguarded,
)
from komorebi.session import dispatch as dispatch_module
from komorebi.session import kernels as kernel_module
from komorebi.session import process, sizes, tensor_bytes
from komorebi.session import x280 as x280_module
from komorebi.session.backend.backend import _Backend
from komorebi.session.backend.card import Card
from komorebi.session.dispatch import left
from komorebi.session.dispatch import tensix as tensix_module
from komorebi.session.run import Run

# The X280 clock: 1750 MHz loses loads under full Tensix load. 1350 is the default; a
# runtime without it gets 1000 (its error: "no PLL solution") unless one was asked for.
X280_MHZ = 1350
X280_FALLBACK_MHZ = 1000
NO_PLL_SOLUTION = "no PLL solution for"
# A load at the highest writer level whose writer leaves less of the writer CPU's code
# memory (chips writer_code) warns: a little more writer code no longer builds there.
WRITER_MARGIN = 1024


class LoadMixin:
    """The session's loads: a program onto the card or its islands, the backend's Card,
    the kernel buffer's resize."""

    # an island's load beside another island's X280 thread: the same work rings'
    # layout, no ring in use (IslandSession.load), so the upload regions agree
    _rings_beside = False

    # the state of the session's other parts this one reads or sets, owned there
    _default_clock: bool  # Session
    _dispatcher: str | None  # Session: x280, tensix (None: not chosen yet)
    _memory: Any  # Session
    _own_device: bool  # Session
    card: int | None  # Session
    device: Any  # Session
    grid_timeout: float  # Session
    kernel_bytes: int | None  # Session
    kernel_followed: bool  # Session
    log: Callable  # Session
    pll_mhz: int  # Session
    slow_code: bool  # Session
    tree: Any  # Session
    _mock_mapped: Callable  # OpenMixin
    _module: Any  # OpenMixin
    _driver: Any  # OpenMixin
    arch: str  # Session
    channel: Any  # OpenMixin
    stuck: bool  # OpenMixin
    _kept: Any  # MemoryMixin
    _taken: list | None  # MemoryMixin
    l1_held: Callable  # MemoryMixin
    largest_page: int  # MemoryMixin
    page_bounds: int  # MemoryMixin
    transfer_chunk: int | None  # MemoryMixin

    def _init_load(self):
        """Nothing loaded yet."""
        self._last_total = 0  # the kernels' total of the last load built
        self.run = None
        self.kept_run = None  # the run keep() left on the cards
        self.island = None  # (graph, i) of the loaded run: Session.load's `island`
        self.link_area = 0  # its link area's L1 address (Session.load's `link`), or 0
        self.link_plan = None  # Session.load's `link`
        self.link_plans = None  # per island LinkPlan of a load over a split card
        self.packet = 0  # an island session's link packet bytes (0: none)
        self.link_chunk_most = kernel_module.LINK_CHUNK_MOST  # the islands' least
        self.tensor_table = 0  # its tensor table's L1 address (load's `tensors`)
        self._starting = None  # the Dispatch of a load before its Run exists

    def _most(self):
        """The largest kernel buffer of this chip (sizes.kernel_buffer_max)."""
        return sizes.kernel_buffer_max(self.arch)

    def _card(self):
        """What a backend of this session's load reads of it (backend.card.Card): the
        load's values, fixed before the backend is made, and the session's calls."""
        return Card(
            log=self.log,
            module=self._module,
            tree=self.tree,
            device=self.device,
            dram_banks=self.dram_banks,
            cb_align=chips.chip(self.arch).cb_align,
            l1_bytes=self.l1_bytes,
            island=self.island,
            link_area=self.link_area,
            link_plan=self.link_plan,
            link_plans=self.link_plans,
            packet=self.packet,
            link_chunk_most=self.link_chunk_most,
            tensor_table=self.tensor_table,
            page_bounds=self.page_bounds,
            slow_code=self.slow_code,
            grid_timeout=self.grid_timeout,
            transfer_chunk=self.transfer_chunk,
            channel=self.channel is not None or self._mock_mapped(),
            tensor=self.tensor,
            empty=self.empty,
            write=self.write,
            l1=self.l1,
            l1_rows=self.l1_rows,
            l1_held=self.l1_held,
            l1_taken=self.l1_taken,
            nocs=self.nocs,
            page_bounds_list=self.page_bounds_list,
            largest_page=lambda: self.largest_page,
            hand_nocs=self._hand_nocs,
            resize=self._resize,
            mark_stuck=self._mark_stuck,
        )

    def _clock_mhz(self):
        """The wall clock's ticks a microsecond of this session's card (its reported
        clock by its chip's tick ratio, chips.tick_mhz), the unit of its run's times: a
        session given its device without card= takes the card TT_VISIBLE_DEVICES names.
        """
        card = self.card
        if card is None and not self._own_device:
            visible = os.environ.get("TT_VISIBLE_DEVICES", "")
            cards = [one.strip() for one in visible.split(",") if one.strip()]
            if len(cards) != 1 or not cards[0].isdigit():
                raise KomorebiError(
                    "a Session given device= without card=: its card's clock (the "
                    f"unit of the run's times) is not known (TT_VISIBLE_DEVICES "
                    f"{visible or 'unset'}): give card= too"
                )
            card = int(cards[0])
        try:
            return chips.tick_mhz(self.arch, process.aiclk_mhz(card, self._driver))
        except (OSError, ValueError, IndexError) as error:
            raise KomorebiError(
                f"card {card if card is not None else process.visible_card()}'s "
                f"clock is not readable ({error}): the run's times are in its units"
            ) from error

    def _mark_stuck(self):
        """The grid did not return after a stop: the runtime closes it at exit."""
        self.stuck = True

    def _not_idle(self):
        """Why the dispatcher's cluster is not idle: the live process that holds the
        card, else an earlier process that left the dispatcher running."""
        card = self.card if self.card is not None else process.visible_card()
        holder = process.chip_holder(card)
        if holder is not None:
            return (
                f"card {card} is held by process {holder} "
                f"({process._command(holder)}), whose dispatcher runs there: wait "
                "until that process exits"
            )
        return left.left_running(card)

    def _dispatch_kind(self, module):
        """The session's dispatcher (dispatch.choose), fixed at its first load."""
        if self._dispatcher is None:  # the X280 where the build and the chip have it
            has_x280 = mock.active() or bool(getattr(module, "X280", False))
            has_x280 = has_x280 and chips.chip(self.arch).x280
            self._dispatcher = dispatch_module.choose(None, has_x280)
        return self._dispatcher

    def _open_dispatch(self, module):
        """_dispatch_at_clock; an X280 that found the card reset-required is refused
        with why and the reset (_not_idle)."""
        try:
            return self._dispatch_at_clock(module)
        except RuntimeError as error:
            if left.RESET_REQUIRED not in str(error):
                raise
            raise StartError(f"{self._not_idle()} (the runtime: {error})") from error

    def _dispatch_at_clock(self, module):
        """The runtime's dispatch at the session's clock. A runtime that does not offer
        the default clock gets 1000, logged once; an asked-for clock is an error."""
        if self._dispatch_kind(module) == dispatch_module.TENSIX:
            return tensix_module.TensixDispatch(self)
        if mock.active():  # a mock has no X280
            return mock.Dispatch(self.device)
        try:
            return module.Dispatch(self.device, self.pll_mhz)
        except RuntimeError as error:
            if not (self._default_clock and NO_PLL_SOLUTION in str(error)):
                raise
            self.log(
                f"X280 clock {self.pll_mhz} MHz is not offered by this runtime "
                f"({error}); using {X280_FALLBACK_MHZ} MHz"
            )
        self.pll_mhz = X280_FALLBACK_MHZ
        return module.Dispatch(self.device, self.pll_mhz)

    def load(self, program, *args, **options):
        """Launches `program` (a list or {program: (first, count)}: the runtime's form)
        on every core, then the dispatcher and the X280 thread; returns a Run
        (docs/reference/host.md). A session not given `kernel_bytes` opens its card
        again first when the kernels need another kernel buffer (kernel_buffer)."""
        self.unload()
        listed = list(program) if isinstance(program, (list, dict)) else [program]
        kernel_module.tile_words_checked(listed, self.arch)  # before any build
        module = self._module or native.load_module(self.tree)
        tensix = self._dispatch_kind(module) == dispatch_module.TENSIX
        if not tensix and not chips.chip(self.arch).x280:  # the stand-in's chip too
            raise NoDispatcher(
                f"load of {program!r}: a {self.arch} chip has no X280 dispatcher; what "
                "runs on it is the feeder harness (komorebi.tools.feeder) or "
                'dispatcher="tensix"'
            )
        if not mock.active() and not tensix:  # a mock's stand-in needs no X280
            native.require_dispatcher(module, f"load of {program!r}")
        loading, self._kept.loading = self._kept.loading, True
        try:
            run = self._try_load(program, *args, **options)
        except kernel_buffer.Resize as resize:
            size, why = resize.size, resize.why
        else:
            self._kept.stop()
            self._remember(program)
            return run
        finally:
            self._kept.loading = loading
        kernel_buffer.reopen(self, size, sizes.worker_l1_size(size, self.arch), why)
        self._kept.loading = True
        try:
            run = self._try_load(program, *args, **options)
        finally:
            self._kept.loading = loading
        self._kept.stop()
        self._remember(program)
        return run

    def load_kept(self, program, **options):
        """(the Run of `program`, whether it is a new load): the one keep() left on the
        cards, or load(program, **options)."""
        run, self.kept_run = self.kept_run, None
        if run is not None and run.program is program and run.alive():
            return run, False
        self.kept_run = run
        return self.load(program, **options), True

    def keep(self, run):
        """Leaves a run whose commands are done on the cards for the next load_kept of
        its program. What needs its cores or their L1 stops it first: a load, a tensor
        made, a tensor's own read or write, close()."""
        self.kept_run = run

    def unload(self):
        """Stops the run keep() left on the cards, if there is one."""
        run, self.kept_run = self.kept_run, None
        if run is not None:
            if not run.stopped:
                run.stop()
            if self.run is run:  # its program's tensors go with the program
                self.run = None

    def _remember(self, program):
        """The kernel buffer a load needed, kept for the script's next run."""
        if self._memory is not None and self._last_total:
            self._memory.loaded(program, self._last_total)

    def _try_load(self, program, *args, **options):
        """_load with the L1 the session held before it (l1_taken) fixed for its
        table: the load's own L1 is counted by its own rows."""
        self._taken = self.l1_taken()
        try:
            with extents.collected():
                return self._load(program, *args, **options)
        finally:
            self._taken = None

    def _build_levels(self, backend, program, placed, described):
        """(descriptor, ELFs, build, built_at) of backend.describe(*described) at the
        lowest writer level at which the writer fits (kept); over it at the highest, a
        load the host can keep near is built near (kept; a failed build is never asked
        again). built_at: time.time() right before the build, for built_files."""
        most = chips.chip(self.arch).writer_levels
        level = min(remembered.writer_level(program, self.arch), most) if most else 0
        held = placed.programs if placed is not None else (program,)
        # the near build's: (writer bytes, region bytes) of the far build
        far = remembered.writer_near(program, self.arch) if most else None
        why = near_module.refusal(held) if far is not None else None
        if why is not None and near_module.applies(held):  # kept near, not near now
            raise ProgramError(
                f"{program.name}: the writer is {far[0]:,} B of {far[1]:,} B at the "
                "highest writer level (its last build's); it is not built without "
                f"the far paths: {why}"
            )
        if why is not None:  # one card: its own builds, from the level kept
            far = None
        while True:
            for each in held:
                each.writer_level = level
                each.near = far
            key = kernel_module.over_key(self.arch, held, level, far)
            descriptor = backend.describe(*described)
            started, built_at = time.perf_counter(), time.time()  # right before it
            try:
                refused = kernel_module.already_over(key)  # its ELF would hang it
                if refused is not None:
                    raise refused
                elves, *build = descriptor.build()
            except Exception as error:
                kernel_module.remember_over(key, error)
                if most and kernel_module.writer_over(error):
                    # L1 given back before the next describe, else control blocks
                    # alternate between two addresses (_check_links)
                    backend.release_l1()
                if level < most and kernel_module.writer_over(error):
                    level += 1
                    moved = ", ".join(kernel_module.WRITER_LEVELS[level])
                    self.log(
                        f"{program.name}: the writer is over the chip's code memory "
                        f"({time.perf_counter() - started:.2f} s): built again at "
                        f"writer level {level}, from L1: {moved}"
                    )
                    continue
                over = kernel_module.writer_over_refusal(error, program.name, level)
                if over is not None and isinstance(error, kernel_module.AlreadyOver):
                    over = ProgramError(f"already refused in this process: {over}")
                if most and over is not None and far is None:
                    why = near_module.refusal(held)
                    if why is None:
                        far = kernel_module.writer_over_bytes(error)
                        self.log(
                            f"{program.name}: the writer is over the chip's code "
                            "memory at the highest writer level: built again "
                            f"{near_module.line(*far)}, from writer level 0"
                        )
                        level = 0
                        continue
                    if near_module.applies(held):
                        raise ProgramError(
                            f"{over}; it is not built without the far paths: {why}"
                        ) from error
                if most and over is not None:
                    raise over from error
                refused = (  # a thread call a Tensix dispatcher does not serve
                    tensix_module.thread_build_refusal(str(error))
                    if self._dispatcher == dispatch_module.TENSIX
                    else None
                )
                if refused is not None:
                    raise refused from error
                raise ProgramError(f"{program.name}: build failed: {error}") from error
            if most:
                remembered.keep_writer_level(program, self.arch, level)
                remembered.keep_writer_near(program, self.arch, far)
            return descriptor, elves, build, built_at

    def _check_stack(self, program, elves):
        """Refuses a build whose kernel image on any RISC has no room left for its
        stack: the Tensix dispatcher's (DispatcherStackError), every other
        (StackError); warns under stack.WARN; logs the margins."""
        tree = native.metal_tree(self.tree)
        cache = native.cache_directory() / "stack-check"
        found = []
        if self._dispatcher == dispatch_module.TENSIX:
            found = tensix_module.check_stack(
                program.name, elves, tree, cache, self.arch
            )
            if found:
                margins = ", ".join(each.line() for each in found)
                self.log(f"dispatcher stack margins: {margins}")
        skip = [elf for _, _, elf in tensix_module.stack_images(elves)]
        images = stack_module.kernel_images(elves, skip)
        stack_module.judge(
            program.name,
            stack_module.margins(images, tree, cache),
            tensix_module.ARCH_NAMES.get(self.arch, self.arch),
            self.log,
        )

    def _check_parts(self, programs):
        """Warns by name when a kernel with the overlay parts it calls (an upper
        bound of its need) has under stack.WARN left; logs as _check_stack."""
        parts = {}
        for program in programs:
            built = getattr(program, "overlays_built", None)
            for elf, own in getattr(built, "parts", {}).items():
                parts.setdefault(elf, []).extend(own)
        if parts:
            stack_module.judge(
                programs[0].name,
                stack_module.margins(
                    stack_module.part_images(parts),
                    native.metal_tree(self.tree),
                    native.cache_directory() / "stack-check",
                ),
                tensix_module.ARCH_NAMES.get(self.arch, self.arch),
                self.log,
                bound=True,
            )

    def _log_kernel_buffer(self, program):
        """The built kernels' line: their bytes of the kernel buffer, each kernel's
        text (a load's, a split card's too)."""
        text = ", ".join(f"{name} {size}" for name, size in program.sizes.text.items())
        self.log(
            f"kernel buffer: {program.sizes.total} of {program.sizes.limit} B "
            f"(text: {text})"
        )
        chip = chips.chip(self.arch)
        limit, used = chip.writer_code, program.sizes.text.get("NCRISC")
        if limit is not None and used is not None:
            level = kernel_module.writer_level(program)
            line = f"writer code: {used:,} of {limit:,} B, margin {limit - used:,} B"
            far = getattr(program, "near", None)
            near = f", built {near_module.line(*far)}" if far else ""
            self.log(f"{line}, writer level {level}{near}")
            if level == chip.writer_levels and limit - used < WRITER_MARGIN:
                warnings.warn(
                    f"{program.name}: {line}, under {WRITER_MARGIN:,} B: a little more "
                    "writer code no longer builds on this chip",
                    stacklevel=2,
                )

    def _resize(self, total, l1_failed=False):
        """Raises kernel_buffer.Resize when this session follows its kernels (no
        `kernel_bytes` given, or one followed; its own card alone) and kernels of
        `total` bytes need another buffer: a larger one, or a smaller one when the L1
        table failed. Returns why it does not follow them, or None."""
        size, buffer = kernel_buffer.need(total), self.l1()[0]
        grow = size > buffer
        if not (grow or (l1_failed and size < buffer)):
            return None
        refused = (
            "the grid of an earlier load did not return (GridTimeout): the card is not "
            "opened again over it; a new process opens it"
            if self.stuck
            else (
                "the session was given kernel_bytes"
                if self.kernel_bytes is not None and not self.kernel_followed
                else (
                    "it did not open its card"
                    if not self._own_device or self.island is not None
                    else (
                        f"{size} B is over the most, {self._most()} B"
                        if size > self._most()
                        else self._kept.refused()
                    )
                )
            )
        )
        if refused is not None:
            if self._memory is not None and grow:  # the next run opens right
                self._memory.wanted(total)
                refused += " (remembered: the script's next run opens at it)"
            return f"{refused}; Session(kernel_bytes={size}) holds them"
        why = (
            f"the kernels take {total:,} B"
            if grow
            else f"the L1 table does not fit and the kernels take {total:,} B"
        )
        raise kernel_buffer.Resize(size, why)

    def _load(
        self,
        program,
        depth=None,
        trace=0,
        deadline=1.0,
        wait=2.0,
        idle=0.0,
        kernel_idle=0.0,
        start=10.0,
        host_depth=64,
        event_depth=128,
        batch=64,
        settle_microseconds=1.0,
        image=None,
        thread="card",
        island=None,
        link=None,
        tensors=0,
        recover=True,
        reserve=added.RESERVE,
        buffers=None,
    ):
        """Session.load's one try on the card as it is opened."""
        arguments = {k: v for k, v in locals().items() if k != "self"}
        fits = getattr(program, "fits_kernels", None)  # a merged class's: a load again
        if fits is not None and not program.fitting:  # with a handler as an overlay
            return fits(self, arguments)
        if reserve < 0:
            raise ValueError(f"reserve={reserve}: bytes, 0 or more")
        if self.run is not None and not self.run.stopped:
            raise RuntimeError("a run is loaded: stop it first")
        held = 0  # the grid's cores a dispatcher holds (a Tensix core: the last)
        if island is not None:
            module = self._module or native.load_module(self.tree)
            held = dispatch_module.DISPATCHER_CORES[self._dispatch_kind(module)]
        self.island = kernel_module._island(island, self.grid, held)
        if link is not None and self.island is None:
            raise ValueError("link= is an island's (island= too)")
        self.link_plan = link
        self.link_area = link.area if link is not None else 0
        self.tensor_table = tensors
        self._hand_nocs(program)
        placed = None
        if isinstance(program, programs.Plan):  # an island's part of a flat plan
            placed = program
            program = placed.programs[0]
        elif not isinstance(program, Program) or program.form() == "program":
            grid = self.grid
            kind = self._dispatch_kind(self._module or native.load_module(self.tree))
            placed = programs.plan(program, dispatch_module.workers(grid, kind))
            program = placed.programs[0]
        owner = placed.threads_owner() if placed is not None else program
        if self._dispatcher == dispatch_module.TENSIX:
            trisc = not chips.chip(self.arch).x280  # a thread on TRISC 1, not an X280
            tensix_module.refuse_load(program, placed, owner, arguments, trisc)
        if thread not in ("card", "host"):
            raise ValueError(f"thread={thread!r}: 'card' or 'host'")
        works = [owner.threads[cluster] for cluster in sorted(owner.threads)]
        owner.check_threads()
        if owner.x280_ports is not None and (not works or thread != "card"):
            raise ValueError(
                f"{owner.name}: X280 ports need its X280 threads on the card"
            )
        for work in works:
            if thread == "host" and work.host_fallback is None:
                raise ValueError(
                    f"{owner.name}: the thread on cluster {work.cluster} has no "
                    "host_fallback"
                )
        several = (
            placed.programs if placed is not None and len(placed.programs) > 1 else ()
        )
        for work in works:  # a class's thread: its header with the load's programs
            rewritten = getattr(work, "programs_header", None)
            if rewritten is not None and thread == "card":
                rewritten(several)
        tensix = self._dispatcher == dispatch_module.TENSIX
        if not tensix:  # the X280's image; a Tensix dispatcher's kernel is the launch's
            image = Path(image) if image else native.image_path(self.tree)
        if not tensix and (not image.is_file() or image.stat().st_size == 0):
            raise StartError(f"dispatcher image {image}: missing or empty")
        module = self._module = native.load_module(self.tree)
        on_card = bool(works) and thread == "card"
        # a Tensix dispatcher's thread: on TRISC 1 of its core on a chip with no X280
        trisc = tensix and not chips.chip(self.arch).x280
        images = (  # a thread on TRISC 1: a kernel of the launch
            {
                work.cluster: native.thread_image(work, self.tree, several)
                for work in works
            }
            if on_card and not trisc
            else {}
        )
        ranks = x280_module._x280_ranks(program, owner, placed, on_card)
        depth = depth or program.depth
        sources = program.sources()  # before anything opens: a missing file raises
        if placed is not None:
            sources = programs.runtime_kernels()
        mhz = mock.mhz() if mock.active() else self._clock_mhz()
        # the regions go to the card before the grid starts: a tensor write waits
        # for every core to be idle, which a persistent grid never is
        regions = x280_module._bank_regions(self, owner, works, ipi=not trisc)
        dispatch = self._open_dispatch(module)
        if tensix and on_card:  # sources 1 to 3 (refuse_load)
            dispatch.clusters = tuple(sorted(work.cluster for work in works))
        if trisc and on_card:  # one thread on cluster 1 (refuse_load)
            dispatch.thread = tensix_module.thread_kernel(works[0], several)
            dispatch.thread_includes = [str(Path(i)) for i in works[0].includes]
        elif tensix and on_card:  # threads on X280 clusters 1 to 3, the runtime booted
            dispatch.x280 = (
                mock.Dispatch(self.device)
                if mock.active()
                else module.Dispatch(self.device, self.pll_mhz)
            )
        if dispatch_module.kind(dispatch) == dispatch_module.X280:
            self.log(f"X280 clock set: {self.pll_mhz} MHz")
        process._hook_exit(self.log)
        process._LIVE.add(self)
        self._starting = dispatch
        dispatch.settle_microseconds = settle_microseconds
        backend, launched = None, False
        try:
            if not dispatch.idle:
                why = self._not_idle()
                raise StartError(
                    f"X280 cluster 0 is not idle: no image can start; {why}"
                )
            state_tensor = tensor_bytes._state_area(self)
            sizes.check_depths(depth, host_depth, event_depth)
            rings = {
                work.cluster: x280_module._work_ring(dispatch, work)
                for work in works
                if on_card and not tensix
            }
            ends = {cluster: end for cluster, (_, end) in rings.items()}
            tag = dispatch.prepare(
                depth,
                host_depth,
                event_depth,
                start,
                deadline,
                kernel_idle,
                state_tensor.address,
                # another island's X280 thread: the X280's LIM layout (a Tensix
                # dispatcher has none)
                **thread_module.kernel_work_args(
                    ends, self._rings_beside and not tensix
                ),
                messages_handler=(
                    program.messages.dispatcher_word("KM_DELIVER" in program.defines)
                    if program.messages is not None
                    else 0
                ),
                programs=(
                    kernel_module._held_fields(
                        placed,
                        kernel_module._link_kernels(
                            self.island,
                            program,
                            None,
                            dispatch.grid_x * dispatch.grid_y,
                        )[1],
                    )
                    if placed and placed.switch
                    else []
                ),
                island=kernel_module._island_word(self.island),
                link=list(link.line(dispatch)) if link is not None else [],
                channel_region=self._channel_region(),
                ordered=sizes.ordered(
                    placed.programs if placed else [program], depth, recover
                ),
            )
            kernel_module.check_bases(kernel_module.lim_bases(dispatch.lim_base))
            # an island's ports serve its ranks, not its link cores
            served, _ = kernel_module._link_kernels(  # the dispatcher's core: no rank
                self.island, program, None, dispatch_module.ranks(dispatch)
            )
            formed = (  # a Tensix dispatcher's X280 threads: their rings in its core
                {work.cluster: (dispatch.ring_form(), None) for work in works}
                if tensix and on_card and not trisc
                else rings
            )
            plan, port_lines = x280_module._port_lines(owner, dispatch, formed, served)
            backend = _Backend(self._card(), dispatch, mhz, trace)
            backend.state_tensor = state_tensor  # kept while the kernel may use it
            backend.reserve = reserve
            backend.added_buffers = added_program.buffers_given(buffers)
            if ranks is not None:
                ranks = x280_module._x280_words(
                    self, program, dispatch, rings, regions, plan
                )
            started = time.perf_counter()
            descriptor, elves, build, built_at = self._build_levels(
                backend, program, placed,
                (program, sources, tag, depth, wait, idle, trace, port_lines, placed,
                 ranks),
            )  # fmt: skip
            program.sizes = kernel_module.kernel_sizes(build)
            self._last_total = program.sizes.total
            for other in placed.programs if placed is not None else ():
                other.sizes = program.sizes
            self._log_kernel_buffer(program)
            if build[-1]:
                self._log_built(descriptor, built_at, program)
                refused = self._resize(program.sizes.total or self._most())
                raise KernelSizeError(
                    program.name, program.sizes, self._most(), refused
                )
            self._check_stack(program, elves)
            if insn_check.enabled():
                insn_check.check_kernels(
                    program.name,
                    elves,
                    native.metal_tree(self.tree),
                    native.cache_directory() / "insn-check",
                    self.arch,
                )
                self.log(
                    f"kernels built and checked ({time.perf_counter() - started:.2f} s)"
                )
            if placed is not None:
                backend.load_programs(placed, descriptor)
                self._check_parts(list(placed.programs))
            else:
                backend.load_overlays(program, descriptor)
                self._check_parts([program])
            self._log_built(descriptor, built_at, program)
            if mock.active():  # built: a mock run stands in for the launch
                self._starting = None
                host = self._made_run(backend, dispatch, program, batch, placed, owner)
                self._start_threads(
                    host, works, owner, program, dispatch, backend, images, regions,
                    rings, on_card, plan, port_lines, ranks, wait, mhz, link,
                )  # fmt: skip
                self.run = mock.Run(counted=self.island is None, host=host)
                for thread_run in host.threads.values():  # a host fallback's commands
                    thread_run.run = self.run  # go where the script's do: the mock's
                return self.run
            if backend.apart_links:  # after every other write: a transfer's buffer
                link.clear(self)  # starts at the link cores' buffers' base too
            self.log("launch")
            # From here the grid may run: an interrupt is delivered when the launch
            # call returns, after the kernels started.
            launched = True
            try:
                descriptor.run()
            except Exception as error:
                raise ProgramError(f"{program.name}: launch failed: {error}") from error
            backend.launch = descriptor  # its program: a core's kernels reloaded
            dispatch.start(str(image))
            self.log("dispatcher started")
            state = dispatch.wait_ready(start + 1.0)
        except BaseException:
            try:
                if not dispatch.close():
                    self.log(f"x280 runtime not restored: {dispatch.close_failed}")
            except BaseException:
                if launched:  # the runtime stays open: the exit hooks close it again
                    backend.stop_grid()
                raise
            self._starting = None
            if launched:
                backend.read_back(stop_grid=True)  # the kernel never stopped it
            elif backend is not None:  # nothing launched: the L1 it took given back,
                backend.release_l1()  # else a later build counts it as the session's
            raise
        run = self._made_run(backend, dispatch, program, batch, placed, owner)
        run._deadline_s = deadline  # a runtime command's time to find cores free
        self.run = run
        self._starting = None
        if state != abi.headers()["KMD_STATE_READY"]:
            run._fail_start(state)
        if placed is not None and placed.switch:
            kernel_module._start_loads(run, placed, part=self.island is not None)
        refusal = tensix_module.refusal("recovery")
        if (
            recover
            and dispatch_module.kind(dispatch) == dispatch_module.TENSIX
            and refusal
        ):
            run.recovery_refused = str(refusal)
        elif recover and not (placed is not None and placed.switch):
            # no reset list for the Tensix dispatcher's own core, nor (they keep their
            # held connection) an island's link cores
            exclude = set(range(dispatch_module.ranks(dispatch), run.cores))
            if self.island is not None:
                graph, here = self.island
                exclude = set(range(run.cores)) - set(graph.rank_cores[here])
            if run.keep_resets(exclude):
                self.log(
                    f"reset lists kept: {len(run.recovery['lists'])}, "
                    f"{run.recovery['bytes']} B in "
                    f"{run.recovery['seconds'] * 1e3:.1f} ms"
                )
            else:
                self.log(f"no reset list: {run.recovery_refused}")
        elif recover:
            run.recovery_refused = "a run whose groups switch program"
        if unguarded(run.programs):
            self.log(guard_says(unguarded(run.programs), recover))
        self.log("ready")
        self._start_threads(
            run, works, owner, program, dispatch, backend, images, regions, rings,
            on_card, plan, port_lines, ranks, wait, mhz, link,
        )  # fmt: skip
        return run

    def _start_threads(
        self, run, works, owner, program, dispatch, backend, images, regions, rings,
        on_card, plan, port_lines, ranks, wait, mhz, link,
    ):  # fmt: skip
        """The load's X280 threads on `run` (run.threads, run.thread), started: on the
        card after the launch, under a prebuild on the mock's dispatch (its Run's
        threads are the card's, their port the mock's)."""
        if works:
            shared = {
                name: x280_module._host_array(value)
                for name, value in owner.shared.items()
            }
            x280 = (  # X280 threads, under either dispatcher: their groups
                dispatch_module.kind(dispatch) == dispatch_module.X280
                or getattr(dispatch, "x280", None) is not None
            )
            peers = (
                x280_module._peers(self, dispatch, images) if on_card and x280 else {}
            )
            switch = getattr(backend, "switch", None)
            records = thread_module.load_records(switch) if on_card else None
            if records is not None:  # a thread may load: reason 13 is the judge
                run.check_programs = False
            try:
                for work in works:
                    cluster = work.cluster
                    view = regions[work.bank].view(work)
                    thread_run = thread_module.ThreadRun(
                        work, dispatch, view, images.get(cluster), on_card, view.base,
                        view.check, run, shared,
                    )  # fmt: skip
                    thread_run.ring = rings[cluster][0] if cluster in rings else None
                    if getattr(dispatch, "x280", None) is not None:  # a Tensix one's
                        thread_run.ring = dispatch.thread_ring(cluster)
                    thread_run.peers = peers.get(cluster)
                    thread_run.records = records
                    if self.island is not None:
                        graph, here = self.island
                        thread_run.island = here | len(graph.islands) << 16
                    transfer = backend.transfer  # its copies are cut for full chunks
                    if transfer is not None and transfer.chunk >= CHUNK_DEFAULT:
                        thread_run.buffer = transfer.address
                    if plan is not None:
                        thread_run.ports = thread_module.Ports(
                            backend.control_addr,
                            len(port_lines.cores),
                            port_lines.cores,
                            plan,
                            owner.x280_ports["noc"],
                        )
                        thread_run.write_ports()
                    if ranks is not None and cluster == program.messages.x280_cluster:
                        thread_run.ranks = x280_module._x280_line(
                            program, dispatch, backend, ranks, wait, mhz,
                            link_area=getattr(link, "area", 0),
                        )  # fmt: skip
                        thread_run.write_ranks()
                    run.threads[cluster] = thread_run
                for (
                    thread_run
                ) in run.threads.values():  # every ports area is written first
                    thread_run.start()
            except BaseException:
                run.abort()
                raise
            run.thread = run.threads[works[0].cluster]
            where = "on the card" if on_card else "on the host"
            self.log(f"threads {list(run.threads)} {where}")

    def _made_run(self, backend, dispatch, program, batch, placed, owner):
        """The load's Run over `backend` (a mock's too: its run.chain builds and
        refuses as the card's)."""
        alone = None  # one card's ranks: every core, less a Tensix dispatcher's
        if dispatch_module.kind(dispatch) == dispatch_module.TENSIX:
            alone = dispatch_module.ranks(dispatch)
        run = Run(
            backend,
            (dispatch.grid_x, dispatch.grid_y),
            program,
            batch,
            programs=placed.programs if placed is not None else None,
            holds=placed.holds() if placed is not None else None,
            thread_program=owner,
            switch=getattr(backend, "switch", None),
            ranks=self.island[0].ranks if self.island else alone,
            island_first=self.island[0].first(self.island[1]) if self.island else 0,
            island_ranks=self.island[0].count(self.island[1]) if self.island else alone,
            thread_first=(
                self.island[0].thread_numbers(self.island[1]).start
                if self.island
                else 1
            ),
        )
        run.dram = self._dram  # its stamps' read-out checked against these
        return run

    def _island_runs(self, backends, graph, rows, program, batch):
        """A split card's Run an island, over its backend (rows: each island's)."""
        runs = []
        for island, backend in enumerate(backends):
            run = Run(
                backend,
                self.grid,
                program,
                batch,
                ranks=graph.ranks,
                island_first=graph.first(island),
                island_ranks=graph.count(island),
                island_cores=(rows[island][0] * self.grid[0], graph.count(island)),
                island_span=rows[island][1] * self.grid[0],
            )
            run.recovery_refused = "a card split into islands"
            run.dram = self._dram
            run.on_grid = runs  # one launch: its L1 is held until every one stopped
            runs.append(run)
        return runs

    def load_islands(
        self,
        program,
        graph,
        depth=None,
        trace=0,
        deadline=1.0,
        wait=2.0,
        idle=0.0,
        kernel_idle=0.0,
        start=10.0,
        host_depth=64,
        event_depth=128,
        batch=64,
        settle_microseconds=1.0,
        image=None,
        links=None,
        tensors=0,
    ):
        """This card split into the islands of `graph` (whole rows: ranks, link cores,
        a Tensix dispatcher's core): `program` launched once, island i's dispatcher on
        X280 cluster i or that core, `links` each island's LinkPlan or None, `tensors`
        the tensor table's address. A Run an island; Session.load's options."""
        module = self._module or native.load_module(self.tree)
        kind = self._dispatch_kind(module)  # the Tensix's: a core an island
        if self.run is not None and not self.run.stopped:
            raise RuntimeError("a run is loaded: stop it first")
        if not isinstance(program, Program) or program.form() == "program":
            raise ValueError("a card split into islands loads one Program")
        if program.ordered:
            raise ProgramError(
                f"{program.name}: ordered=True is not served on a card split in islands"
            )
        if (
            program.threads
            or program.x280_ports
            or (program.messages is not None and program.messages.x280_ranks)
        ):
            if kind == dispatch_module.TENSIX:
                raise tensix_module.refused(
                    f"X280 threads, ports and ranks on a card split into islands "
                    f"(load of {program.name})"
                )
            raise ValueError(
                f"{program.name}: X280 threads, ports and ranks need the work "
                "clusters, which a split card's dispatchers take"
            )
        rows = sizes._split_rows(
            graph, self.grid, dispatch_module.DISPATCHER_CORES[kind]
        )
        self.link_plans, self.link_plan, self.link_area = links, None, 0
        self.tensor_table = tensors
        if kind != dispatch_module.TENSIX:  # the X280's; a Tensix one's: the launch's
            image = Path(image) if image else native.image_path(self.tree)
            if not image.is_file() or image.stat().st_size == 0:
                raise StartError(f"dispatcher image {image}: missing or empty")
        module = self._module = native.load_module(self.tree)
        depth = depth or program.depth
        sources = program.sources()
        mhz = mock.mhz() if mock.active() else self._clock_mhz()
        if kind == dispatch_module.TENSIX:  # island i's on its rows' last core
            dispatches = kernel_module._Dispatches(
                tensix_module.TensixDispatch(self, island, part)
                for island, part in enumerate(rows)
            )
        else:
            dispatches = kernel_module._Dispatches([self._open_dispatch(module)])
            self.log(f"X280 clock set: {self.pll_mhz} MHz")
        process._hook_exit(self.log)
        process._LIVE.add(self)
        self._starting = dispatches
        backends, launched, first = [], False, None
        try:
            for cluster in range(len(dispatches), len(rows)):
                dispatches.append(
                    mock.Dispatch(self.device)
                    if mock.active()
                    else module.Dispatch(dispatches[0], cluster)
                )
            states, tags = [], []
            sizes.check_depths(depth, host_depth, event_depth)
            for island, (dispatch, (first_row, count)) in enumerate(
                zip(dispatches, rows)
            ):
                dispatch.settle_microseconds = settle_microseconds
                if not dispatch.idle:  # a Tensix dispatcher's: always idle here
                    why = self._not_idle()
                    raise StartError(f"X280 cluster {island} is not idle; {why}")
                states.append(tensor_bytes._state_area(self))
                base = first_row * self.grid[0]
                plan = links[island] if links else None
                line = b""
                if plan:
                    line = plan.line(dispatch, dispatches[plan.far], dispatches)
                tags.append(
                    dispatch.prepare(
                        depth,
                        host_depth,
                        event_depth,
                        start,
                        deadline,
                        kernel_idle,
                        states[-1].address,
                        messages_handler=(
                            program.messages.dispatcher_word(
                                "KM_DELIVER" in program.defines
                            )
                            if program.messages is not None
                            else 0
                        ),
                        island=kernel_module._island_word((graph, island)) | base << 32,
                        link=list(line),
                        first_row=first_row,
                        rows=count,
                        channel_region=self._channel_region(),
                    )  # fmt: skip
                )
                kernel_module.check_bases(kernel_module.lim_bases(dispatch.lim_base))
            if len({dispatch.lim_base for dispatch in dispatches}) != 1:
                raise StartError(  # a core's words name one LIM address on every one
                    "the islands' dispatchers differ in LIM base: "
                    f"{[hex(dispatch.lim_base) for dispatch in dispatches]}"
                )
            if len({dispatch.upload_bytes for dispatch in dispatches}) != 1:
                raise StartError(  # the link area after it: one place on every one
                    "the islands' dispatchers differ in upload region: "
                    f"{[dispatch.upload_bytes for dispatch in dispatches]}"
                )
            for ring in (True, False):  # the slots fit only without the put rings
                first = _Backend(self._card(), dispatches[0], mhz, trace)
                first.split = (graph, list(dispatches), tags, rows, set())
                first.state_tensor = states[0]
                first.link_ring = ring
                descriptor = first.describe(
                    program, sources, tags[0], depth, wait, idle, trace
                )
                built_at = time.time()
                try:
                    elves, *build = descriptor.build()
                except Exception as error:
                    refusal = kind == dispatch_module.TENSIX and (
                        tensix_module.split_build_refusal(str(error), self.arch)
                    )
                    if refusal:
                        raise refusal from error
                    raise ProgramError(
                        f"{program.name}: build failed: {error}"
                    ) from error
                program.sizes = kernel_module.kernel_sizes(build)
                self._last_total = program.sizes.total
                self._log_kernel_buffer(program)
                if build[-1]:
                    self._log_built(descriptor, built_at, program)
                    total = program.sizes.total or self._most()
                    refused = self._resize(total)  # a followed size: Resize
                    raise KernelSizeError(
                        program.name, program.sizes, self._most(), refused
                    )
                self._check_stack(program, elves)
                if insn_check.enabled():
                    insn_check.check_kernels(
                        program.name,
                        elves,
                        native.metal_tree(self.tree),
                        native.cache_directory() / "insn-check",
                        self.arch,
                    )
                try:
                    first.load_overlays(program, descriptor)
                    self._check_parts([program])
                    break
                except L1BudgetError:
                    if not ring or not kernel_module.rings_dropped(first):
                        raise
                    first.release_l1()
                    self.log(
                        "the link cores have no put ring: a km::put_bytes batch to "
                        "them is refused"
                    )
            self._log_built(descriptor, built_at, program)
            for island, dispatch in enumerate(dispatches):
                backend = first if island == 0 else copy.copy(first)
                backend.port, backend.state_tensor = dispatch, states[island]
                backend.rows = rows[island]
                backends.append(backend)
            if mock.active():  # built: a mock run an island for the launch
                self._starting = None
                hosts = self._island_runs(backends, graph, rows, program, batch)
                runs = [mock.Run(counted=False, host=host) for host in hosts]
                self.run, self.island = runs[0], (graph, 0)
                return runs
            self.log(f"launch: one grid, {len(rows)} islands")
            launched = True
            try:
                descriptor.run()
            except Exception as error:
                raise ProgramError(f"{program.name}: launch failed: {error}") from error
            for island, (backend, dispatch) in enumerate(zip(backends, dispatches)):
                backend.launch = descriptor
                dispatch.start(str(image))
                where = f"X280 cluster {island}"
                if kind == dispatch_module.TENSIX:
                    where = f"Tensix core ({dispatch.x}, {dispatch.y})"
                self.log(f"island {island}: dispatcher started on {where}")
            ready = [dispatch.wait_ready(start + 1.0) for dispatch in dispatches]
        except BaseException:
            try:
                if not dispatches.close():
                    self.log(f"x280 runtime not restored: {dispatches.close_failed}")
            except BaseException:
                if launched:  # the runtime stays open: the exit hooks close it again
                    for backend in backends:
                        backend.stop_grid()
                raise
            self._starting = None
            if launched:
                for backend in backends:  # the kernels never stopped the grid
                    backend.read_back(stop_grid=True)
            elif first is not None:  # nothing launched: the L1 they took given back
                for backend in (first, *backends):  # (the islands' copies of first)
                    backend.release_l1()
            raise
        runs = self._island_runs(backends, graph, rows, program, batch)
        for run in runs:
            run._deadline_s = deadline  # a runtime command's time to find cores free
        self.run, self.island = runs[0], (graph, 0)
        self._starting = None
        for run, state in zip(runs, ready):
            if state != abi.headers()["KMD_STATE_READY"]:
                for other in runs:
                    if other is not run:
                        other.abort()
                run._fail_start(state)
        self.log("ready: every island")
        return runs
