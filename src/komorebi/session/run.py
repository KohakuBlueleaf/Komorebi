"""A loaded program under the dispatcher: submit commands, wait for them, stop,
read back state words and trace. The card is reached only through `backend`, so the
bookkeeping is the same against a fake transport.
"""

import time
import warnings
from array import array
from typing import NamedTuple

import numpy as np

# np.unique imports numpy.ma on its first call (about 8 ms): here, not in a first wait
import numpy.ma

from komorebi import abi, layout
from komorebi.chain import calls as chain_module
from komorebi.device import tensor as tensor_module
from komorebi.dsl import first_use
from komorebi.dsl.chain import chain_calls, chain_stamps
from komorebi.dsl.front import front
from komorebi.dsl.front.front import ClassHandler, HandlerMethod
from komorebi.engines import control, graph_hostfed, stream_hostfed
from komorebi.engines import stream as stream_module
from komorebi.errors import (
    CommandOrderWarning,
    CommandTimeout,
    KomorebiError,
    ProgramError,
    WaitTimeout,
    _CoresNotFree,
    describe_core,
)
from komorebi.islands import local as island_local
from komorebi.merge import lifted, merged_holds
from komorebi.program import overlay
from komorebi.program.addon import code as added
from komorebi.program.addon import program as added_program
from komorebi.program.description import Handler, Program, unguarded
from komorebi.session import dispatch as dispatch_module
from komorebi.session import kernels as kernel_module
from komorebi.session import page_bounds
from komorebi.session import state as device_state
from komorebi.session.dispatch import tensix as tensix_module
from komorebi.session.parts.run_events import (  # noqa: F401 (kept importable from here)
    _NO_HANDLES,
    COLUMNS,
    COMPACT_ROWS,
    LINK_EVENTS,
    M32,
    SEQUENCE_BACK,
    SEQUENCE_LOW,
    THREAD_POLL_S,
    WAIT_SLICE_S,
    EventsMixin,
    _sequence_number,
    stuck_message,
    thread_checked,
    thread_failed,
    thread_results,
)
from komorebi.session.parts.run_stop import (  # noqa: F401 (kept importable from here)
    RESET_STATUS,
    StopMixin,
    _left,
)

X280_TICKS_S = 50e6  # the X280's mtime, ticks per second
NO_LIST = 0xFF  # a core with no kept reset list (KMD_RESET_DIRECTORY)
# Seconds a guarded command waits past its time for its last probe's event (its
# give-up comes at the load's deadline), so that none is filed after the refusal
PROBE_LATE = 30.0
PROBE_NAMED = 4  # the cores a refused command names
IDLE_WAITS = ("next", "writer")  # a reader's and a writer's wait between commands


class Command(NamedTuple):
    """A command as Run.submit or Run.load sends it (Run.command): its handler's number,
    its program field, its group (first, count) in ranks, its flags (KM_FLAG_*) and its
    words."""

    handler: int
    program: int
    group: tuple
    flags: int
    words: list


def _still_waiting(core):
    """Whether an inspected core's reader or writer waits anywhere but between
    commands (a probe's NOP not taken: it still settles a given-up command)."""
    live = core.get("live") or {}
    return any(
        isinstance(words, dict) and words.get("where") not in (None, *IDLE_WAITS)
        for kernel, words in live.items()
        if kernel in ("reader", "writer")
    )


def _rectangle_here(rectangle, base):
    """A class's rectangle on the island whose first core is `base`: (its group in the
    card's cores, its rect); a split card's islands each have their own
    (dsl.program.island_rectangles)."""
    islands = rectangle.get("islands")
    if islands is not None and base in islands:
        return islands[base]
    return rectangle["group"], rectangle["rect"]


def _given_on_islands(method, args, group, at, stack, width):
    """km.UPTO(rect=)'s check on islands: the rectangle counts from the island of the
    group's first rank and runs on to the next islands, one below the other (`stack`,
    island_session), every cell a rank; the words, its y0 moved to the stack's rows
    (a split card's: the card's), as the cores count (km::rect_whole)."""
    x0, y0, columns, rows = (int(word) for word in args[at : at + 4])
    tops, heights = stack["tops"], stack["rows"]
    firsts = [first for _, first, _ in stack["islands"]]
    start = max(i for i, first in enumerate(firsts) if first <= group[0])
    top = tops[start] + y0
    named = f"{method.name}: rect=({x0}, {y0}, {columns}, {rows})"
    if x0 + columns > width or top + rows > tops[-1] + heights[-1]:
        raise ValueError(
            f"{named} from island {start}'s first row is off the islands' "
            f"{width} x {tops[-1] + heights[-1] - tops[start]} grid from there"
        )
    ends = [
        layout.stack_rank(stack, width, x0 + columns - 1, y)
        for y in range(top, top + rows)
    ]
    if None in ends:
        raise ValueError(
            f"{named} from island {start}'s first row takes a link core of an island "
            "(each island's link cores last): give one on the islands' ranks"
        )
    first = layout.stack_rank(stack, width, x0, top)
    want = (first, ends[-1] + 1 - first)
    if tuple(group) != want:
        raise ValueError(
            f"{named} is the group {want}; submit it to that group (not {tuple(group)})"
        )
    args = list(args)
    args[at + 1] = top  # the stack's row
    return args


def with_area(writes, address, area, h):
    """A reset list (whole 64-byte lines, ASSERT first) with the words `area` written
    to L1 `address` right after its ASSERT, while the core's CPUs are held."""
    entry = h["KMD_RESET_ENTRY"]
    if int.from_bytes(writes[:4], "little") != h["KMD_RESET_ASSERT"]:
        raise ValueError("a reset list that does not start with its ASSERT")
    data = np.asarray(area, "<u4").tobytes()
    data += bytes(-len(data) % 16)
    line = array("I", [h["KMD_RESET_WRITE"], address, 4 * len(area), 0]).tobytes()
    out = bytes(writes[:entry]) + line + data + bytes(writes[entry:])
    return out + bytes(-len(out) % 64)


def served(run, queued, cluster, part, call="submit"):
    """NotServed when a command (`call`) asks what the dispatcher does not serve."""
    del cluster  # a command to the thread: both dispatchers serve it (kmx_program)
    if queued:
        _serves(run, "queue", f"{call}(queued=True)")


def _serves(run, name, where):
    """NotServed when the run's dispatcher does not serve the ability `name` (a row of
    the Tensix dispatcher's table of refusals), asked by `where`."""
    if dispatch_module.kind(getattr(run, "port", None)) == dispatch_module.TENSIX:
        tensix_module.refuse(name, where)


def _runtime_name(handler):
    """A runtime handler's command as a refusal names it: "the PUSH command"."""
    names = {
        value: name[len("KM_HANDLER_") :]
        for name, value in abi.headers().constants.items()
        if name.startswith("KM_HANDLER_")
        and isinstance(value, int)
        and not name.endswith(("_FIRST", "_LAST", "_MAX"))
    }
    number = handler & 0xFF
    return f"the {names.get(number, f'handler {number}')} command"


class Run(EventsMixin, StopMixin):
    """Submits commands to a loaded program and collects their events.

    backend: `port` (enqueue, queued, wait, host_word, batch; its own loop), `finish`,
    `abort()`, `read_back()` -> (control blocks, trace), `mhz`.
    """

    def __init__(
        self,
        backend,
        grid,
        program=None,
        batch=64,
        abi_headers=None,
        programs=None,
        holds=None,
        thread_program=None,
        switch=None,
        ranks=None,
        island_first=0,
        island_ranks=None,
        island_cores=None,
        island_span=None,
        thread_first=1,
    ):
        self.h = abi_headers or abi.headers()
        self._page_bounds = page_bounds.Checked()  # a class's ranges, at submit
        self.dram = None  # the session's DRAM tensors (extents.Registry): the stamps'
        self.backend = backend
        self.port = backend.port
        self.port.batch = batch
        self._tick_mhz = getattr(self.port, "tick_mhz", 50.0)  # an event's ticks
        self._keep = bool(getattr(backend, "trace_cap", 0))  # the trace needs groups
        self.grid = grid
        self.cores = grid[0] * grid[1]
        # the cores the program runs on: every core, less a Tensix dispatcher's
        self._workers = dispatch_module.workers(grid, dispatch_module.kind(self.port))
        # groups are in flat ranks, of all islands (one island: rank = core)
        self.ranks = ranks or self.cores
        self.island_first = island_first  # rank island_first + c is core base + c
        # the island's thread numbers start here (flat over islands, KMX_THREAD)
        self.thread_first = thread_first
        # link core k (group first KM_GROUP_LINK_BASE + k) is core island_ranks + k
        self.island_ranks = self.cores if island_ranks is None else island_ranks
        self._link_base = self.h["KM_GROUP_LINK_BASE"]
        # (base, count): the island's cores of the card (a split card's); default all
        self.island_cores = island_cores or (0, self.cores)
        # cores of the island from its base, its link cores too (default all)
        self.island_span = island_span or self.cores
        self.program = program
        # the run's programs by program field; holds[field]: the cores holding it
        self.programs = list(programs or ([program] if program is not None else []))
        self._holds = holds
        self.thread_program = thread_program or program  # owns the X280 threads
        self._switch = switch  # {"records": {field: DRAM address}, "refused": why}
        self._removed = set()  # fields whose class run.remove took out, not given again
        self.check_programs = True  # False: the dispatcher alone refuses (reason 13)
        # an island's run: (group) -> the far cores of a group over islands, as their
        # dispatchers read them (IslandRun._far_cores); None on one card
        self.far_cores = None
        # an island's run: () -> its own cores a give-up already named left (on any
        # island's run: IslandRun._named_cores); None on one card
        self.named_cores = None
        # an island's run: its island of the load's graph (IslandRun); None on one card
        self.island_number = None
        # an island's run: () -> every island's queue stored (IslandRun.send), before a
        # session transfer waits on this island alone; None on one card
        self.send_islands = None
        self.batch = batch
        constants = self.h.constants
        self._kinds = {
            constants["KM_EVENT_DONE"]: "done",
            constants["KM_EVENT_TIMEOUT"]: "timeout",
            constants["KM_EVENT_PONG"]: "pong",
            constants.get("KM_EVENT_REJECTED", 3): "rejected",
        }
        self._done = constants["KM_EVENT_DONE"]
        self._numbered = (
            constants["KM_EVENT_DONE"],
            constants["KM_EVENT_TIMEOUT"],
        )  # auxiliary holds sequence bits
        self._auxiliary_low, self._sequence_shift = (
            constants["KM_EVENT_AUXILIARY_LOW"],
            constants["KM_EVENT_SEQUENCE_SHIFT"],
        )
        self._flag_result, self._flag_queue = (
            constants["KM_FLAG_RESULT"],
            constants["KM_FLAG_QUEUE"],
        )
        self._flag_exclusive = constants["KM_FLAG_EXCLUSIVE"]
        self._flag_part = constants["KM_FLAG_PART"]
        self._flag_block = constants["KM_FLAG_BLOCK"]
        # a command to the dispatcher itself (INSPECT, RESET): its flag, not its number
        self._flag_dispatcher = constants["KMD_FLAG_DISPATCHER"]
        # a group from this first core on names a work cluster's thread
        self._cluster_base = constants["KM_GROUP_CLUSTER_BASE"]
        self._work_clusters = constants["KMD_WORK_CLUSTERS"]
        self._rejections = {
            value: name[len("KMD_REJECT_") :].lower()
            for name, value in constants.items()
            if name.startswith("KMD_REJECT_")
        }
        self._nop, self._user_max = (
            self.h["KM_HANDLER_NOP"],
            self.h["KM_HANDLER_USER_MAX"],
        )
        self._hdr, self._group_at, self._arg_at = self.h.positions
        self._next = 1  # the next handle; command number = handle mod 2**32
        self.half_added = {}  # an island's: IslandRun's adds marked unusable
        # the kernel's sequence of the next command
        self._next_sequence = self.h["KM_SEQUENCE_FIRST"]
        self._new_handles(1)
        self._kept = {}  # handle -> the DRAM tensor of its block, until its event
        self._unfenced = False  # a block written since the last fence
        self._rejected = {}
        self._given_up = {}  # handle -> (its timeout event, the cores at the deadline)
        self._given_up_seen = 0  # the dispatcher's count of give-ups, as last read
        # After a give-up seen, a core may still settle it: no runtime command reaches
        # cores not known free (_free_for); the groups a probe found free since
        self._unsure, self._known_free = False, set()
        self._probing, self._probe_given_up = False, 0  # the probes' own give-ups
        self._on_given_up = None  # IslandRun: one island's give-up marks every island
        self._name_cores = None  # IslandRun: a probe's cores by flat rank
        self._deadline_s = None  # the load's deadline: a guarded command's default time
        self._budget_cap = None  # a caller's cap on the guard's time (a refusal's read)
        self._budget_given = None  # a callers end: its time left, the guards (a clear)
        self.drain_given_up = 0  # of the commands the last drain() waited for, given up
        self.stalls = []  # the watcher's KMD_EVENT_STALL events: stage, req, ticks
        self.link_events = []  # KMD_EVENT_LINK: a give-up on a link core (_links)
        # The dispatcher's kept reset list ({offset, bytes, seconds}), or why not
        self.recovery, self.recovery_refused = None, "not asked for"
        self._reserved = []  # (offset, bytes) of the upload region the run holds
        self.recoveries = []  # give-ups whose cores the dispatcher reset: handle, text
        self._reset_failed = (-1, 0)  # a give-up's failed reset: core, KMD_RESET_*
        self._timeout_cores = []  # a deadline's inspect, not given up: its cores
        self._exit_handle = None  # the stop's EXIT: its group is every core, not ranks
        self.inspect_ticks = None  # mtime ticks the last inspect() took on core 0
        self._failure = None
        self._stopped = False
        self._result = None
        self._state = None
        self._blocks = None
        self._trace = None
        self.own_commands = {}  # handle -> what: the runtime's own commands (a trace's)
        self.thread = None  # the program's first X280 thread (thread.ThreadRun)
        self.threads = {}  # every X280 thread by work cluster
        self.submit_s = 0.0  # host time in submit() and submit_many()
        self.wait_s = 0.0  # host time in wait() and drain(), native loop included
        self.native_s = 0.0  # of which in the native loop (stores, reading events)

    @property
    def tick_mhz(self):
        """Its dispatcher's ticks a microsecond: an event's and the result block's
        times (the X280's mtime 50; the Tensix dispatcher's wall clock by its chip)."""
        return self._tick_mhz

    def _new_handles(self, base):
        """Empty handle columns from handle `base` on, and an empty unsent block."""
        self._base = base  # handle of row 0 of the columns
        self._handed = base  # handles below this are with the port
        self._oldest = base  # the oldest handle without an event
        self._first = np.zeros(0, np.int32)
        self._count = np.zeros(0, np.int32)  # 0: a command to the kernel itself
        self._flags = np.zeros(0, np.uint8)  # the command's KM_F_* flags
        self._sequence = np.zeros(
            0, np.int64
        )  # host commands up to this one; 0: no command
        self._kseq = np.zeros(
            0, np.int64
        )  # the kernel's count, from the event; 0: not yet
        # (kernel count, host count) after the dropped rows
        self._ref = (self._next_sequence - 1,) * 2
        self._status = np.zeros(0, np.uint32)
        self._ticks = np.zeros(0, np.uint32)
        self._has = np.zeros(0, bool)  # the event arrived
        self._gone = np.zeros(0, bool)  # returned by wait() or forgotten
        self._ports = {}  # a port command without its event yet: handle -> group
        self._writers = {}  # a writing command without its event: handle -> group, keys
        self._order_methods = {}  # (program id, number) -> (program, its HandlerMethod)
        self._unsent()

    def _unsent(self):
        # submit() appends here; new objects, since numpy may still view the old ones
        self._words, self._firsts, self._counts = array("I"), array("i"), array("i")
        self._fl = array("B")

    # Submitting --------------------------------------------------------------------

    def chain(self, calls, mode=0, flags=0, cores=None, prefetch=True, records_at=None):
        """Calls (chain.Call, or a class's handler calls) as one chain's records, their
        inputs proven or checked first (ChainRefused names call, tensor, core). `mode`
        a4, `flags` a1; a class's calls: `cores` the group of those without cores=,
        `prefetch` False: reads wait for marks; `records_at`: a held bank address."""
        if any(isinstance(call, front.HandlerCall) for call in calls):
            calls = self._class_calls(calls, cores, prefetch)
        in_dram = (getattr(calls, "direct", []), getattr(calls, "written", []))
        walk = self._walk(calls)
        report, word = chain_module.build(calls)
        calls = [  # a class's handler: the one built for its words' constants
            call._replace(
                handler=self._words_built_for(call.handler, [call.args], "a chain")
            )
            for call in calls
        ]
        numbers = self._chain_numbers(calls)
        for index, (_, field) in enumerate(numbers):
            if field != numbers[0][1]:
                raise chain_module.ChainRefused(
                    f"call {index} ({calls[index].name}): a handler of program field "
                    f"{field}, not of the chain's program (field {numbers[0][1]})"
                )
        handlers = [number for number, _ in numbers]
        first = min(call.group[0] for call in calls)
        end = max(call.group[0] + call.group[1] for call in calls)
        tensor = self.backend.block(
            bytes(64 * len(calls)),
            lambda address: (
                chain_module.records(calls, address, handlers).view(np.uint8).ravel()
            ),
            **({} if records_at is None else {"at": records_at}),
        )
        self._unfenced = True
        handler = self.field_handler(*numbers[0]) if walk is None else walk
        made = chain_module.Chain(
            handler,  # a number: submit makes no words of it
            (first, end - first),
            mode,
            flags,
            word,
            tensor,
            report,
            calls,
        )
        made.direct, made.written = in_dram
        return made

    def _chain_numbers(self, calls):
        """(number, program field) of each call's handler; a gather's (km.all_gather)
        the walk's of the other calls' program, refused unless it has the gather."""
        numbers = [
            None if call.gather is not None else self._handler(call.handler)
            for call in calls
        ]
        fields = [number[1] for number in numbers if number is not None]
        for index in range(len(calls)):
            if numbers[index] is not None:
                continue
            program = self.programs[fields[0]] if fields else None
            if program is None or not getattr(program, "chain_gather", False):
                raise chain_module.ChainRefused(
                    f"call {index} (km.all_gather): the chain's program states no "
                    "km.all_gather in a km.chain method, so its kernels have no "
                    "gather's case; write the chain as a km.chain method"
                )
            numbers[index] = (program.chain_handler, fields[0])
        return numbers

    def _class_calls(self, calls, cores, prefetch, group=None, starts=(0,)):
        """The framework's calls of a chain stated with a class's handler calls
        (komorebi.dsl.chain.chain_calls); `group` (flat ranks) in place of `cores`,
        `starts` each island's first rank (a gather's record)."""
        group = self._group(cores) if group is None else group
        return chain_calls.chain_calls(self, list(calls), group, prefetch, starts)

    def _walk(self, calls):
        """The chain command's handler when the first call is a class's handler of a
        program built with the chain's walk (its records each name their handler);
        None: the first call's handler, the program's own chain mode."""
        first = calls[0].handler if calls else None
        if not isinstance(first, HandlerMethod | ClassHandler):
            return None
        field = self._handler(first)[1]
        number = getattr(self.programs[field], "chain_handler", 0)
        return self.field_handler(number, field) if number else None

    def submit(
        self,
        handler,
        group=None,
        args=(),
        exclusive=False,
        result=False,
        queued=False,
        cluster=None,
        block=None,
        part=False,
        checked=None,
        **words,
    ):
        """Queues a command for `handler` on cores [first, first + count) (default all)
        or cluster `cluster`'s X280 thread; returns its handle. `result`: ask the result
        word; `queued`: the kernel picks the cores; `block`: bytes its handlers read;
        `part`: an island's part; `checked`: its _submit_words without the block."""
        # a chain (run.chain): an exclusive command a piece of kChainRecordsMax
        # records, `words` its per-submit word; the pieces before the last waited for
        if isinstance(handler, chain_module.Chain):
            chain = handler
            for piece in range(chain.pieces):
                handle = self.submit(
                    chain.handler, chain.group, chain.args(words, piece), exclusive=True
                )
                if piece + 1 < chain.pieces:
                    self.wait(handle)
            tensor_module.sent_direct(chain.written, chain.direct)
            return handle
        if words:
            raise TypeError(f"submit: unknown arguments {sorted(words)}")
        served(self, queued, cluster is not None, part)
        added.refuse_half_added(self.half_added, [handler])  # an island's own run
        started = time.perf_counter()
        if checked is None:
            handler, group, args, flags, program_field, ports, kept = (
                self._submit_words(
                    handler,
                    group,
                    args,
                    exclusive,
                    result,
                    queued,
                    cluster,
                    block,
                    part,
                )
            )
        else:  # checked just before by the island run, nothing queued since
            handler, group, args, flags, program_field, ports, kept = checked
            if block is not None:
                args, kept = self._block_words(block, args, cluster)
                flags |= self._flag_block
        written = None
        if not queued and cluster is None:
            written = self._check_order(handler, args, program_field, group, exclusive)
        handle = self._queue_command(
            handler, group, args, exclusive, flags, program_field
        )
        if ports:
            self._ports[handle] = group
        if written:
            self._writers[handle] = (group, written)
        if kept is not None:
            self._kept[handle] = kept
        self.submit_s += time.perf_counter() - started
        return handle

    def _submit_words(
        self,
        handler,
        group,
        args,
        exclusive,
        result,
        queued,
        cluster,
        block,
        part,
        words=None,
    ):
        """A command's (handler, group, words, flags, program field, whether it is a
        port's, its kept block) as submit checks them, refused before anything is
        queued (a prebuild's mock run checks its commands so). `words`: _class_words
        of this call, made once for every island's part."""
        program_field, method, given = 0, None, args
        if words is not None:
            handler, method, args = words
            result = result or method.returns
        elif isinstance(handler, HandlerMethod | ClassHandler):
            handler, method, args = self._class_words(handler, args)
            result = result or method.returns
        if cluster is not None:
            handler, group = self._to_thread(handler, cluster, group, exclusive, queued)
        else:
            handler, program_field = self._handler(handler)
        if not (handler == self._nop or 1 <= handler <= self._user_max):
            raise ValueError(
                f"handler {handler}: not NOP and not in 1..KM_HANDLER_USER_MAX"
            )
        ports = False
        if cluster is None and queued:
            if exclusive:
                raise ValueError("a queued command cannot be exclusive")
            group = self._group((0, group))
            self._check_holds(program_field, handler, 0, self.cores, "queued")
            if method is not None:  # whole on this island: its tensors checked
                island_local.check_near(
                    self.programs[program_field], method, given, self.island_number
                )
                mine = (self.island_first, self.island_first + self.island_ranks)
                island_local.check_far_writes(
                    self.programs[program_field],
                    method,
                    given,
                    self.island_number,
                    (mine[0], self.island_ranks),
                    mine,
                    self._arch(),
                )
            elif handler != self._nop:  # words alone: no tensor to check
                island_local.near_words(
                    self.programs[program_field : program_field + 1],
                    "a queued command given as words",
                )
        elif cluster is None:
            group = self._group(group)
            self._check_holds(program_field, handler, *group)
            ports = self._check_ports(program_field, handler, group, exclusive)
            if method is not None:
                self._check_rectangle(method, program_field, group)
                args = self._check_given_rectangle(method, args, group, program_field)
                self._check_reduce_groups(method, program_field, group)
                island_local.check_near(
                    self.programs[program_field],
                    method,
                    given,
                    self.island_number,
                    group,
                    (self.island_first, self.island_first + self.island_ranks),
                )
                island_local.check_far_writes(
                    self.programs[program_field],
                    method,
                    given,
                    self.island_number,
                    group,
                    (self.island_first, self.island_first + self.island_ranks),
                    self._arch(),
                )
                self._page_bounds.check(
                    method, given, args, group, self.programs[program_field]
                )
            elif handler != self._nop:  # words alone: no tensor to check
                island_local.near_words(
                    self.programs[program_field : program_field + 1],
                    "a command given as words",
                )
        if cluster is None:
            self._check_stamps_out(program_field, handler, args, group)
        if len(args) > len(self._arg_at):
            raise ValueError(f"{len(args)} arguments; a command has 10")
        if any(not 0 <= int(word) <= M32 for word in args):
            raise ValueError("arguments are 32-bit unsigned words")
        kept = None
        if block is not None:
            args, kept = self._block_words(block, args, cluster)
        flags = (
            (self._flag_result if result else 0)
            | (self._flag_queue if queued else 0)
            | (self._flag_part if part else 0)
            | (self._flag_block if block is not None else 0)
        )
        return handler, group, args, flags, program_field, ports, kept

    def _class_words(self, handler, args):
        """A class handler's call as submit takes it: (the handler built for its
        constants, its method, its command words)."""
        handler = self._built_for(handler, args)
        method = handler if isinstance(handler, HandlerMethod) else handler.method
        return handler, method, handler.args(*self._regions_named(method, args))

    def _shared_words(self, handler, args):
        """_class_words of a class handler's call when they are the same on every
        island (no constant parameter, no region named), else None."""
        if not isinstance(handler, HandlerMethod | ClassHandler):
            return None
        method = handler if isinstance(handler, HandlerMethod) else handler.method
        if front.constant_parameters(method.function) or any(
            isinstance(value, str) for value in args
        ):
            return None
        return self._class_words(handler, args)

    def thread_words(self, handler, args=()):
        """(program field, handler number, [command words]) of a call as submit would
        send it, for an X280 thread to build the same command (kmx_command) of a class
        made after its image was built, an added one too; nothing is sent."""
        if isinstance(handler, HandlerMethod | ClassHandler):
            handler = self._built_for(handler, args)
            method = handler if isinstance(handler, HandlerMethod) else handler.method
            args = handler.args(*self._regions_named(method, args))
        number, program_field = self._handler(handler)
        return program_field, number, [int(word) for word in args]

    def command(self, what, group=None, args=(), part=False):
        """The Command that submit(what, group, args) would send, or, `what` a program,
        load(what, group): checked as theirs, nothing sent. For what sends commands
        itself: an X280 thread, or a list one reads. `part`: an island's part."""
        if isinstance(what, Program):
            program_field, first, count, record = self._load_words(what, group)
            flags = self._flag_part if part else 0
            number, words = self.h["KM_HANDLER_LOAD"], [record]
            return Command(number, program_field, (first, count), flags, words)
        number, group, words, flags, program_field, _, _ = self._submit_words(
            what, group, args, False, False, False, None, None, part
        )
        words = [int(word) for word in words]
        return Command(int(number), program_field, tuple(group), flags, words)

    def _regions_named(self, method, args):
        """A class handler's arguments with each region parameter given by its name
        made (bank, bank address): the region of this run's thread that has it."""
        out = list(args)
        for index, ((parameter, kind), value) in enumerate(
            zip(method.parameters(), args)
        ):
            if kind != "region" or not isinstance(value, str):
                continue
            found = [
                thread.regions.address(value)
                for thread in self.threads.values()
                if thread.regions is not None and value in thread.regions.keys
            ]
            if len(found) != 1:
                raise ValueError(
                    f"{method.name}: {parameter} names region {value!r}, which "
                    f"{'no' if not found else 'more than one'} thread of this run "
                    "has; give (bank, address)"
                )
            out[index] = found[0]
        return out

    def _check_given_rectangle(self, method, args, group, program_field=0):
        """Refuses a command whose rectangle given at each submit (km.UPTO(rect=))
        is off the grid or whose group is not the rectangle's; the words, its y0
        moved to the card's rows. On islands (the program's stack) it counts from the
        island of the group's first rank and may run on (_given_on_islands)."""
        if front.rect_given(method.function) is None or method.words is None:
            return args
        at = method.words.index(("rect", "rect"))
        x0, y0, columns, rows = (int(word) for word in args[at : at + 4])
        width = self.grid[0]
        state = getattr(self.programs[program_field], "rectangle", None) or {}
        if state.get("stack") is not None:
            return _given_on_islands(method, args, group, at, state["stack"], width)
        height = self.island_span // width  # the island's rows: a split card's own
        if x0 + columns > width or y0 + rows > height:
            raise ValueError(
                f"{method.name}: rect=({x0}, {y0}, {columns}, {rows}) is off the "
                f"{width} x {height} grid"
            )
        first = y0 * width + x0
        want = (first + self.island_first,
                (y0 + rows - 1) * width + x0 + columns - first)  # fmt: skip
        if tuple(group) != want:
            raise ValueError(
                f"{method.name}: rect=({x0}, {y0}, {columns}, {rows}) is the group "
                f"{want}; submit it to that group (not {tuple(group)})"
            )
        args = list(args)
        args[at + 1] = y0 + self.island_cores[0] // width  # the card's row
        return args

    def _check_rectangle(self, method, program_field, group):
        """Refuses a broadcast's command of a class whose group is not the group of
        the rectangle the program was loaded with (fixed at load): on islands a rect=
        that fits one island is each island's own; one taller than island 0, or none
        (one island's in flat ranks), one over the islands (dsl.program.spans)."""
        program = self.programs[program_field]
        line = getattr(program, "broadcast_lines", {}).get(method.name)
        rectangle = getattr(program, "rectangle", None)
        if line is None or rectangle is None or rectangle["group"] is None:
            return
        (low, count), rect = _rectangle_here(rectangle, self.island_cores[0])
        want = (low + self.island_first - self.island_cores[0], count)
        one = ""
        if rectangle.get("span"):
            want, one = (
                tuple(rectangle["group"]),
                (
                    ", one rectangle over the islands from island 0's first row (it is "
                    "taller than island 0) in flat ranks"
                ),
            )
        if rectangle.get("span") == "flat":
            one = ", one island's rectangle in the islands' flat ranks (the default)"
        if tuple(group) != want:
            raise ValueError(
                f"{type(program).__name__}.{method.name}, {line}: the broadcast's "
                f"rectangle {rect or 'the whole grid'} is the group "
                f"{want}{one}, fixed at load; submit it to that group "
                f"(not {tuple(group)}), or make the program with rect="
            )

    def _port_numbers(self, program_field):
        """The handler numbers of the program's port_handlers."""
        program = self.programs[program_field] if self.programs else None
        return {
            program.handlers.get(name, -1) if isinstance(name, str) else int(name)
            for name in getattr(program, "port_handlers", ())
        }

    def _check_ports(self, program_field, handler, group, exclusive, handle=None):
        """Whether `handler` is one of its program's port_handlers; such a command on
        cores a port command without its event still holds is refused unless it is
        exclusive (a group's port commands do not overlap: ports.md)."""
        if handler not in self._port_numbers(program_field):
            return False
        handle = self._next if handle is None else int(handle)
        first, count = group
        for held, (low, cores) in list(self._ports.items()):
            row = held - self._base
            if held < self._base or (held < self._handed and self._has[row]):
                del self._ports[held]  # its event came: the cores are free
            elif not exclusive and low < first + count and first < low + cores:
                raise ValueError(
                    f"command {handle} (handler {handler}, cores {first} to "
                    f"{first + count - 1}) uses ports on cores that command {held} "
                    f"(cores {low} to {low + cores - 1}) still holds; submit it "
                    f"exclusive=True, or wait for command {held} first"
                )
        return True

    def _check_order(self, number, words, program_field, group, exclusive, handle=None):
        """A command of a class's handler (by number or method, its words): warns
        (CommandOrderWarning) when, not exclusive, it reads a tensor that a command on
        overlapping cores without its event yet writes; returns what it writes."""
        if not self.programs:
            return None
        program = self.programs[program_field]
        moved = getattr(program, "moved_tensors", None)
        if not moved or getattr(program, "merged_number", None) is not None:
            return None  # a merged class numbers its handlers anew: not checked
        found = self._order_methods.get((id(program), number))
        if found is None or found[0] is not program:
            method = next(
                (
                    value
                    for klass in type(program).__mro__
                    for value in vars(klass).values()
                    if isinstance(value, HandlerMethod) and value.number == number
                ),
                None,
            )
            found = self._order_methods[(id(program), number)] = (program, method)
        method = found[1]
        if method is None or not method.words or method.name not in moved:
            return None
        at, place = {}, 0  # each tensor parameter's word
        for parameter, kind in method.words:
            if kind == "tensor" and parameter not in at and place < len(words):
                at[parameter] = int(words[place])
            place += {"rect words": 0, "rect": 4}.get(kind, 1)

        def key(name):  # a tensor given: its word; one of the make's: its name
            return ("word", at[name]) if name in at else ("make", program_field, name)

        reads, writes = moved[method.name]
        reads = {key(name): name for name in reads}
        handle = self._next if handle is None else int(handle)
        first, count = group
        for held, ((low, cores), written) in list(self._writers.items()):
            row = held - self._base
            if held < self._base or (held < self._handed and self._has[row]):
                del self._writers[held]  # its event came: its writes have landed
                continue
            both = sorted(reads[k] for k in reads.keys() & written.keys())
            if (
                exclusive
                or not both
                or not (low < first + count and first < low + cores)
            ):
                continue
            warnings.warn(
                f"command {handle} ({type(program).__name__}.{method.name}, cores "
                f"{first} to {first + count - 1}) reads {', '.join(both)}, which "
                f"command {held} (cores {low} to {low + cores - 1}) writes and has "
                "no event yet: on a shared core its reads may start before those "
                f"writes land; submit it exclusive=True, or wait for command {held}",
                CommandOrderWarning,
                stacklevel=3,
            )
            break
        return {key(name): name for name in writes} or None

    def _check_reduce_groups(self, method, program_field, group):
        """Refuses a command of a class's handler that reduces in groups of S ranks
        whose group's cores are not a multiple of S."""
        program = self.programs[program_field]
        found = getattr(program, "reduce_groups", {}).get(method.name)
        if found is not None and group[1] % found[0]:
            raise ValueError(
                f"{type(program).__name__}.{method.name}, {found[1]}: groups of "
                f"{found[0]} ranks, and the command's {group[1]} cores are not a "
                f"multiple of {found[0]}"
            )

    def _block_words(self, block, args, cluster):
        """The arguments with a block's address and bytes in a7 and a8, and the block
        written to DRAM (kept until the command's event)."""
        at = self.h["KM_BLOCK_ADDRESS_WORD"]
        if cluster is not None:
            raise ValueError("a block goes to Tensix cores, not to an X280 thread")
        if len(args) > at:
            raise ValueError(
                f"{len(args)} arguments: a command with a block has {at}, "
                f"a{at} and a{at + 1} carry the block"
            )
        if isinstance(block, bytes | bytearray | memoryview):
            data = np.frombuffer(block, np.uint8)
        else:
            data = np.ascontiguousarray(block).view(np.uint8).reshape(-1)
        if not 1 <= len(data) <= self.h["KM_BLOCK_BYTES"]:
            raise ValueError(
                f"a block of {len(data)} bytes: 1 to {self.h['KM_BLOCK_BYTES']}"
            )
        kept = self.backend.block(data)
        self._unfenced = True
        args = [*args, *[0] * (at - len(args)), kept.address, len(data)]
        return args, kept

    def _release_blocks(self):
        """Frees the blocks of the commands whose event arrived."""
        for handle in list(self._kept):
            if handle < self._base or self._has[handle - self._base]:
                self._kept.pop(handle).free()

    def _handler(self, handler):
        """(number, program field) of `handler`: a Handler names its program; a name
        or a number is a handler of the run's first program."""
        if isinstance(handler, Handler):
            handler = lifted(handler, self.programs)  # a merged source's own
            return int(handler), self.program_field(handler.program)
        if isinstance(handler, HandlerMethod):
            fields = [
                field
                for field, program in enumerate(self.programs)
                if field not in self._removed
                and (
                    isinstance(program, handler.owner)
                    or merged_holds(program, handler.owner)
                )
            ]
            if not fields:
                raise ValueError(f"{handler.name}: no program of its class in the run")
            if len(fields) > 1:
                raise ValueError(self._class_form_refused(handler, fields))
            merged = getattr(self.programs[fields[0]], "merged_number", None)
            if merged is not None:  # a merged class's: its number there
                return merged(handler), fields[0]
            return int(handler), fields[0]
        if handler.__class__ is not int:
            handler = (
                self.program.handler(handler)
                if self.program is not None
                else int(handler)
            )
        return int(handler), 0

    def _built_for(self, handler, args):
        """A class's handler with constant parameters: the handler its program built
        for the values `args` gives at their places (left out: the defaults); a set
        not built is refused, naming the sets that were. Others: `handler`."""
        method = handler if isinstance(handler, HandlerMethod) else handler.method
        if not front.constant_parameters(method.function):
            return handler
        if isinstance(handler, ClassHandler):
            program = handler.program
        else:
            program = self.programs[self._handler(handler)[1]]
        number, built = first_use.constant_handler(
            program, method, method.constants_given(args), run=self
        )
        return ClassHandler(number, program, built)

    def _words_built_for(self, handler, rows, where):
        """A class's handler given command words (submit_many's rows, a chain call's
        words): the handler built for the constant values they carry (plain words:
        the defaults), as _built_for. Others: `handler`."""
        if not isinstance(handler, HandlerMethod | ClassHandler):
            return handler
        method = handler if isinstance(handler, HandlerMethod) else handler.method
        if not front.constant_parameters(method.function):
            return handler
        program = None
        if isinstance(handler, HandlerMethod):
            program = self.programs[self._handler(handler)[1]]
        return first_use.words_handler(handler, rows, program, where)

    def _class_form_refused(self, handler, fields):
        """Why `Class.handler` names no program when the run holds several of its
        class (at `fields`): each named by its constants."""
        named = []
        for field in fields:
            program = self.programs[field]
            values = getattr(program, "constant_values", None) or {}
            given = ", ".join(f"{k}={v}" for k, v in values.items())
            named.append(
                f"{type(program).__name__}({given}) at field {field}"
                f"{self._program_told(program, field)}"
            )
        owner = handler.owner.__name__ if handler.owner else "its class"
        return (
            f"{owner}.{handler.name}: the run holds {len(fields)} programs of the "
            f"class ({'; '.join(named)}), and the class's handler does not say which; "
            f"name it through the program (program.{handler.name})"
        )

    def _program_told(self, program, field):
        """What tells a program of the run from another of its class: added live or
        not, and the ranks holding it now (when the run tracks them)."""
        told = ["added live"] if getattr(program, "added_live", False) else []
        holds = getattr(self, "_holds", None)
        if holds is not None and field < len(holds):
            ranks = np.flatnonzero(holds[field])
            spans = np.split(ranks, np.flatnonzero(np.diff(ranks) != 1) + 1)
            told.append(
                "held by ranks "
                + ", ".join(
                    f"{s[0]}-{s[-1]}" if len(s) > 1 else f"{s[0]}" for s in spans
                )
                if len(ranks)
                else "held by no core yet"
            )
        return f" ({', '.join(told)})" if told else ""

    def field_handler(self, number, program_field):
        """What submit takes for handler `number` of the program with field
        `program_field` (a command's header names both)."""
        if program_field == 0:
            return number
        if program_field >= len(self.programs):
            raise ValueError(f"program field {program_field}: no such program here")
        return self.programs[program_field].handler(number)

    def check_templates(self, templates):
        """Refuses a stream's or graph's command template whose program this run does
        not hold on its group (a group from registers: the dispatcher's to refuse)."""
        none = stream_module.TEMPLATE_NONE
        for template in templates:
            program_field, handler = template.rec[1] >> 24, template.rec[1] & 0xFF
            if program_field >= max(len(self.programs), 1):
                raise ValueError(
                    f"handler {handler}: program field {program_field}, and this run "
                    f"holds {len(self.programs)} programs"
                )
            first, count = template.rec[2] & 0xFFFF, template.rec[2] >> 16
            if template.first_register != none or template.count_register != none:
                continue
            if count == 0 or template.rec[1] >> 8 & self._flag_queue:
                self._check_holds(program_field, handler, 0, self.cores, "queued")
            elif first < self._cluster_base:
                self._check_holds(program_field, handler, first, count)

    def program_field(self, program):
        """The program field of `program`'s commands in this run (ValueError if the
        run does not hold it)."""
        for program_field, loaded in enumerate(self.programs):
            if loaded is program:
                if program_field in self._removed:
                    raise ValueError(
                        f"{program.name} was taken out of this run (run.remove): add "
                        "it again (run.addon)"
                    )
                return program_field
        raise ValueError(f"{program.name} is not a program of this run")

    def _check_holds(self, program_field, handler, first, count, queued=None):
        """Refuses a command whose group's cores do not hold its program (a queued
        one: every core, since the kernel picks them)."""
        if self._holds is None or handler == self._nop or not self.check_programs:
            return
        low, high = self._part(first, count)
        if not self._holds[program_field][low:high].all():
            name = self.programs[program_field].name
            where = "every core" if queued else f"group ({first}, {count})"
            raise ValueError(
                f"handler {handler} of {name}: {where} does not hold {name}"
            )

    def load_field(self, program):
        """The program field a load of `program` gives its cores; ProgramError with the
        reason when this run cannot load it (before anything is sent)."""
        if self._switch is None:
            raise ProgramError(
                "run.load needs a run loaded with {program: group, ...}: its groups "
                "can switch program"
            )
        if self._switch["refused"]:
            raise ProgramError(f"run.load: {self._switch['refused']}")
        program_field = self.program_field(program)
        unheld = self._switch.get("unheld", {})
        if program_field in unheld:
            raise ProgramError(
                f"run.load: {unheld[program_field]} has no group on this island, so "
                "its parts were not built here (a part is built against the kernels "
                "of a group that holds it, its buffers' formats); give it a group on "
                "every island it is to be loaded on"
            )
        return program_field

    def load(self, program, group, part=False):
        """Makes the cores of `group` (first, count) hold `program`, one of the dict
        given to session.load: its overlay and its buffers, set up again. A command,
        after every earlier one on those cores; their program's buffers are lost
        (`part`: an island's part of a flat group, as submit's)."""
        program_field, first, count, record = self._load_words(program, group)
        flags = self._flag_part if part else 0
        handle = self._queue_command(
            self.h["KM_HANDLER_LOAD"],
            (first, count),
            [record],
            False,
            flags,
            program_field,
        )
        self._held(program_field, first, count)
        return handle

    def _check_stamps_out(self, program_field, handler, args, group):
        """Refuses a chain stamps' read-out (the chain handler, a7 0) whose tensor at
        a0 is not this session's or has fewer pages of STAMPS_PAGE bytes than the
        group's flat ranks need: each core writes the page of its flat rank."""
        program = self.programs[program_field] if self.programs else self.program
        if not getattr(program, "chain_stamps", False) or len(args) < 8:
            return
        if handler != int(program.chain_handler) or int(args[7]) != 0:
            return
        needed = group[0] + group[1]
        tensor = None if self.dram is None else self.dram.at(int(args[0]))
        if tensor is None:
            if self.dram is None:
                return  # a run made without its session (a test's): the card's guard
            raise ValueError(
                f"chain stamps' read-out: a0 {int(args[0]):#x} is no DRAM tensor of "
                f"this session; give a tensor of chain_stamps.tensor_for({needed})"
            )
        page = chain_stamps.STAMPS_PAGE
        if tensor.page_bytes != page or tensor.pages < needed:
            raise ValueError(
                f"chain stamps' read-out to the group ({group[0]}, {group[1]}): its "
                f"tensor has {tensor.pages} pages of {tensor.page_bytes} B, and the "
                f"group's flat ranks need {needed} pages of {page} B (each core writes "
                f"the page of its flat rank): chain_stamps.tensor_for({needed})"
            )

    def _load_words(self, program, group):
        """A load's (program field, first, count, switch record) as run.load checks
        them, refused before anything is queued."""
        program_field = self.load_field(program)
        first, count = self._group(group)
        self._check_load_rectangle(program, first, count)
        return program_field, first, count, self._switch["records"][program_field]

    def _held(self, program_field, first, count):
        """The cores of (first, count) on this card now hold `program_field`."""
        low, high = self._part(first, count)
        for held, cores in enumerate(self._holds or ()):
            cores[low:high] = held == program_field

    def _check_load_rectangle(self, program, first, count):
        """Refuses a load whose group's part on this card does not hold the class's
        rectangle (its per-core args are its rectangle's): the rectangle's cores, this
        card's, taken as flat ranks (an island's: its first rank on), and never one of
        an island's link cores. One card: inside the group."""
        rectangle = getattr(program, "rectangle", None) or {}
        if rectangle.get("group") is None:
            return
        if rectangle.get("span"):  # one over the islands, its cells ranks (spans)
            low, cores = rectangle["group"]
            if low < first or low + cores > first + count:
                raise ProgramError(
                    f"run.load: {program.name}'s rectangle {rectangle['rect']} is "
                    f"the flat ranks ({low}, {cores}) over the islands, not inside the "
                    f"group ({first}, {count})"
                )
            return
        base = self.island_cores[0]
        (low, cores), rect = _rectangle_here(rectangle, base)
        flat = low + self.island_first - base
        part_low = max(first, self.island_first)
        part_high = min(first + count, self.island_first + self.island_ranks)
        links = low + cores > base + self.island_ranks
        if links or flat < part_low or flat + cores > part_high:
            island = self.island_ranks != self.ranks or self.island_first
            where = (
                f"ranks ({flat}, {cores}) of this island"
                + (", its link cores too" if links else "")
                if island
                else f"cores ({low}, {cores})"
            )
            span = max(part_high - part_low, 0)
            mine = f"; this island's part of it ({part_low}, {span})" if island else ""
            raise ProgramError(
                f"run.load: {program.name}'s rectangle {rect} is the "
                f"{where}, not inside the group ({first}, {count}){mine}"
            )

    def addon(
        self,
        name,
        parts=None,
        handler=False,
        number=None,
        defines=None,
        timeout=10.0,
        message=False,
        compile_args=None,
    ):
        """Adds overlay `name` (`parts` as Program.overlay's, built against the loaded
        kernels, `compile_args` in place of theirs) to the live run; returns its number.
        A class `name` in the runtime's form becomes one more program of a run loaded
        as a dict (komorebi.program.addon.program); returns its program field."""
        if isinstance(name, Program):
            arch = self.backend.card.device.arch()
            kernel_module.tile_words_checked([name], arch)  # before any build
            return added_program.add(self, name)
        if parts is None:
            raise TypeError(f"run.addon({name!r}): parts, as Program.overlay's")
        return added.addon(
            self, name, parts, handler, number, defines, timeout, message, compile_args
        )

    def added_l1(self):
        """The bytes of a core's L1 that the buffers of a class added to this run may
        take: the switch area of its load."""
        return added_program.area(self.backend)

    def remove(self, program):
        """Takes the class `program`, added by run.addon, out of the run: waits for the
        run's commands, then its program field and its parts' room are the next one's
        (docs/reference/host.md, a class added to a live run)."""
        added_program.remove(self, program)

    @property
    def added(self):
        """What run.addon placed: {name: komorebi.program.addon.code.Added}."""
        room = getattr(self.backend, "room", None)
        return dict(room.added) if room is not None else {}

    def transfer(self, handler, group, args, timeout):
        """A PUSH or PULL (the session's transfers) on `group` (first, count, program
        field: the field its cores hold), waited for; returns its Event."""
        first, count, program_field = group
        if self.send_islands is not None:  # a crossing command queued before it
            self.send_islands()  # starts on every island (nothing queued: no call)
        handle = self._queue_command(
            handler,
            self._group((first, count)),
            args,
            False,
            0,
            program_field,
            budget=timeout,
        )
        return self.wait(handle, timeout)

    def _area_resets(self, lists, core_list):
        """Adds the overlay area as the load wrote it (load_overlays) to each reset
        list, so a reset core's slots, parks and meets start again from there; the
        reason it cannot when the cores of one list hold different areas."""
        rows = getattr(self.backend, "control_rows", None)
        start = self.backend.control_offset + self.h["KM_CONTROL_BYTES"] // 4
        area = getattr(self.backend, "area_bytes", None)  # with records past 4 slots
        words = (area or overlay.constants()["kOverlayAreaBytes"]) // 4
        if rows is None or rows.shape[1] < start + words:
            return None  # no overlay area after the control blocks
        numbers = np.frombuffer(bytes(core_list), np.uint8)
        address = self.backend.control_addr + self.h["KM_CONTROL_BYTES"]
        for number, writes in enumerate(lists):
            area = rows[np.flatnonzero(numbers == number), start : start + words]
            if (area != area[0]).any():
                return f"the overlay areas of reset list {number}'s cores differ"
            lists[number] = with_area(writes, address, area[0], self.h)
        return None

    def keep_resets(self, exclude=(), timeout=10.0):
        """Hands the dispatcher a reset list a group of cores with the same kernels and
        each core's list number (load(recover=True)): a give-up then resets and loads
        again each core that did not leave; `exclude` (link cores) get none. Sets
        `recovery`, or `recovery_refused` with the reason; True when kept."""
        started = time.perf_counter()
        if self.recovery is not None:  # again (run.addon): the new lists replace them
            kept = (self.recovery["offset"], self.recovery["bytes"])
            if kept in self._reserved:
                self._reserved.remove(kept)
            self.recovery = None
        launch = getattr(self.backend, "launch", None)
        if launch is None:
            self.recovery_refused = "the session's backend has no launch to reload"
            return False
        groups = list(launch.reset_groups())[: self.cores]
        excluded = set(exclude)
        lists, owner = [], {}
        # A reset ends once the reader's start-up cleared the ring and wrote its magic.
        magic = self.h["kStateMagic"]
        ready = {
            "ready": self.backend.control_addr
            + self.h["KM_CONTROL_STATE"]
            + 4 * self.h["kStMagic"],
            "ready_mask": 0xFF000000,
            "ready_value": magic & 0xFF000000,
        }
        try:  # one list a group, built on its first core
            for core, group in enumerate(groups):
                if group >= 0 and core not in excluded and group not in owner:
                    owner[group] = len(lists)
                    x, y = core % self.grid[0], core // self.grid[0]
                    lists.append(launch.reset_list(x, y, every=True, **ready))
        except (ValueError, RuntimeError) as error:  # semaphores
            self.recovery_refused = str(error)
            return False
        core_list = bytearray([NO_LIST] * self.h["KM_CORES_MAX"])
        for core, group in enumerate(groups):
            if group in owner and core not in excluded:
                core_list[core] = owner[group]
        refused = self._area_resets(lists, core_list)
        if refused:
            self.recovery_refused = refused
            return False
        head = self.h["KMD_RESET_DIRECTORY_ENTRIES"]
        at = -(-(head + 16 * len(lists)) // 64) * 64
        entries, body = [], b""
        for writes in lists:
            entries.append((at + len(body), len(writes)))
            body += writes  # whole 64-byte lines
        directory = array("I", [self.h["KMD_RESET_DIRECTORY"], len(lists), 0, 0])
        directory = directory.tobytes() + bytes(core_list)
        for offset, size in entries:
            directory += array("I", [offset, size, 0, 0]).tobytes()
        blob = directory + bytes(at - len(directory)) + body
        tensix = dispatch_module.kind(self.port) == dispatch_module.TENSIX
        ready = self.h["KMD_HOST_READY"] + control.offsets(self.h)["ready_bytes"]
        if not lists or (
            not tensix and (len(blob) > self.port.host_word(ready) or self._reserved)
        ):
            self.recovery_refused = (
                f"{len(blob)} bytes do not fit the upload region"
                if lists
                else "no core with kernels to reload"
            )
            return False
        if tensix:  # its dispatcher copies them into DRAM (its offsets from there)
            address, offset = self.port.keep_lists(blob)
            arguments = [address, len(blob), offset]
        else:
            self.port.upload(0, blob)
            arguments = [0, len(blob)]
        handle = self._queue_command(
            self.h["KMD_HANDLER_RESET"],
            (0, 0),
            arguments,
            flags=self._flag_dispatcher,
        )
        self._counts[-1] = 0  # the kernel's own command: no sequence number
        event = self.wait(handle, timeout)
        if event.kind != "pong" or event.auxiliary != self.h["KMD_RESET_OK"]:
            self.recovery_refused = f"the dispatcher refused the lists: {event}"
            return False
        if not tensix:
            self._reserved.append((0, len(blob)))
        self.recovery = {
            "offset": 0,
            "bytes": len(blob),
            "lists": entries,
            "cores": [
                core for core, number in enumerate(core_list) if number != NO_LIST
            ],
            "seconds": time.perf_counter() - started,
        }
        self._core_list = core_list
        self.recovery_refused = None
        return True

    def reset_core(self, core, timeout=10.0, channels=(), drops=()):
        """Resets core `core` (this card's core number) and loads its kernels again
        while the other cores run: by the dispatcher from its kept list (`recovery`),
        else by the host: its connections on `channels` closed, `drops` emptied first.
        Returns {core, by, seconds, x280_seconds}; KomorebiError if it did not return.
        """
        _serves(self, "recovery", "run.reset_core")
        if not 0 <= core < self._workers:  # never a Tensix dispatcher's own core
            raise ValueError(f"core {core}: the program runs on {self._workers} cores")
        if not timeout >= 0.001:  # tt-metal reads a wait under 1 ms as its own limit
            raise ValueError(f"reset_core: timeout {timeout} s: at least 0.001 s")
        started = time.perf_counter()
        number = NO_LIST if self.recovery is None else self._core_list[core]
        if number == NO_LIST or channels or drops:
            x, y = core % self.grid[0], core // self.grid[0]
            parts = self.backend.launch.reset_core(
                x,
                y,
                min(timeout, 2.0),
                [int(channel) for channel in channels],
                [int(word) for word in drops],
            )
            if parts[1] == -2:
                raise KomorebiError(
                    f"core {core}: a router did not close its connection"
                )
            if parts[1] < 0:
                raise KomorebiError(f"core {core}: its firmware did not start again")
            return {
                "core": core,
                "by": "host",
                "seconds": time.perf_counter() - started,
                "x280_seconds": None,
                "parts": list(parts),  # reset (and close), firmware, load
            }
        offset, size = self.recovery["lists"][number]
        handle = self._queue_command(
            self.h["KMD_HANDLER_RESET"],
            (core, 1),
            [offset, size],
            flags=self._flag_dispatcher,
        )
        self._counts[-1] = 0  # the kernel's own command: no sequence number
        event = self.wait(handle, timeout)
        if event.kind != "pong" or event.auxiliary != self.h["KMD_RESET_OK"]:
            raise KomorebiError(f"core {core}: the dispatcher's reset failed: {event}")
        return {
            "core": core,
            "by": "dispatcher",
            "seconds": time.perf_counter() - started,
            "x280_seconds": event.ticks / (self.tick_mhz * 1e6),  # the dispatcher's
        }

    def given_up(self, handle):
        """The CommandTimeout of a given-up command whose event is held (event() after
        drain()), or None; its text names the cores reset and loaded again. Every such
        give-up is also in `recoveries`, kept after wait() raised it."""
        return self._given_up_error(handle) if handle in self._given_up else None

    def inspect(self, group=None, timeout=10.0):
        """While the run goes on: the dispatcher reads each rank of `group` (flat, of
        this island; default every core): core_state's dict, `live` (each kernel's wait
        and command), `trace` (the latest commands' entries); `read` False for a core
        it could not reach. inspect_ticks: X280 ticks the read took on core 0."""
        _serves(self, "inspect", "run.inspect")
        off = unguarded(self.programs)
        if off:
            raise KomorebiError(
                f"run.inspect: {', '.join(off)} built with guard=False: its kernels "
                "keep no live words, so there is nothing to read; build it with "
                "guard=True (the default)"
            )
        # every core of the program: the grid's, less a Tensix dispatcher's
        tensix = dispatch_module.kind(self.port) == dispatch_module.TENSIX
        first, count = (0, self.ranks if tensix else self.cores)
        if group is not None:  # flat ranks, of this island: the dispatcher reads cores
            low, high = self._part(*self._group(group))
            first, count = int(low), int(high - low)
            if count != group[1]:
                raise ValueError(f"group {tuple(group)}: not this island's ranks")
        handle = self._queue_command(
            self.h["KMD_HANDLER_INSPECT"], (first, count), flags=self._flag_dispatcher
        )
        self._counts[-1] = 0  # the kernel's own command: no sequence number
        self.wait(handle, timeout)
        block = device_state.inspect(self.backend.inspect(count)["block"], self.h)
        if not (
            block["complete"]
            and block["kind"] == "host"
            and block["request"] == handle & M32
        ):
            raise KomorebiError(
                f"the inspect block does not answer command {handle}: another inspect"
                " (a deadline's) was read meanwhile; inspect again"
            )
        self.inspect_ticks = block["ticks"]
        return block["cores"]

    def holds(self):
        """[field] -> the cores that hold each program (bool arrays), or None when every
        core holds the run's one program."""
        return self._holds

    def alive(self):
        """Whether the run takes commands: not stopped, nothing failed."""
        return self._failure is None and not self._stopped

    def _served(self, *asked):
        """served() for this run: the stand-in's checks (device.mock) call it."""
        served(self, *asked)

    def _refused(self, name, where):
        """_serves() for this run: the stand-in's engine calls (device.mock) call it."""
        _serves(self, name, where)

    def submit_many(
        self, handler, firsts, counts, args=None, exclusive=False, part=False
    ):
        """Queues n commands at once: `handler` a name, a number, n numbers or a
        class's handler, `firsts` and `counts` the groups (n each, or one for all),
        `args` an [n, m] matrix of 32-bit words (m <= 10) or None; `part` as for
        submit. Returns the handles as a range."""
        served(self, False, False, part, "submit_many")
        started = time.perf_counter()
        self._check_alive()
        named = handler if isinstance(handler, list | tuple) else [handler]
        added.refuse_half_added(
            self.half_added, list(np.ravel(np.asarray(named, object)))
        )
        island_local.near_words(self.programs, "submit_many")
        handlers, first, count, args, shape, program_field = self._many_words(
            handler, firsts, counts, args, exclusive
        )
        words = np.zeros((shape[0], 16), np.uint32)
        words[:, self._hdr] = handlers & 0xFF | program_field << 24
        words[:, self._group_at] = first | count << 16
        if args is not None and args.size:
            words[:, self._arg_at[: args.shape[1]]] = args
        self._hand()
        start = self._next
        self._next += shape[0]
        if exclusive:
            words[:, self._hdr] |= self._flag_exclusive << 8
        if part:
            words[:, self._hdr] |= self._flag_part << 8
        self._send_block(words, first, count, np.zeros(shape[0], np.uint8))
        self.submit_s += time.perf_counter() - started
        return range(start, self._next)

    def _many_words(self, handler, firsts, counts, args, exclusive):
        """submit_many's (handlers, firsts, counts, words, shape, program field) as it
        checks them, its port rows taken (self._ports) before anything is queued."""
        program_field = 0
        rows = () if args is None else args  # a class's words: their constants' handler
        handler = self._words_built_for(handler, rows, "submit_many")
        if isinstance(handler, str | Handler | HandlerMethod):
            handler, program_field = self._handler(handler)
        columns = [np.asarray(handler), np.asarray(firsts), np.asarray(counts)]
        if args is not None:
            args = np.asarray(args)
            if args.ndim != 2 or args.shape[1] > len(self._arg_at):
                raise ValueError("arguments are an [n, m] matrix with m <= 10")
            if args.dtype.kind not in "iu":
                raise ValueError("arguments are 32-bit unsigned words")
            columns.append(np.zeros(args.shape[0], np.int64))  # its row count
        if any(column.dtype.kind not in "iu" for column in columns[:3]):
            raise ValueError("handlers, firsts and counts are integers")
        try:
            shape = np.broadcast_shapes(*(column.shape for column in columns))
        except ValueError:
            shape = ()
        if len(shape) != 1:
            raise ValueError("handlers, firsts, counts and arguments: one row each")
        handlers, first, count = (
            np.broadcast_to(column, shape).astype(np.int64) for column in columns[:3]
        )
        bad = ~(
            (handlers == self._nop) | ((handlers >= 1) & (handlers <= self._user_max))
        )
        if bad.any():
            raise ValueError(
                f"handler {int(handlers[bad][0])}: not NOP and not in"
                " 1..KM_HANDLER_USER_MAX"
            )
        bad = (count < 1) | (first < 0) | (first + count > self.ranks)
        if bad.any():
            i = int(np.argmax(bad))
            raise ValueError(
                f"group ({int(first[i])}, {int(count[i])}) is not inside {self.ranks} "
                "ranks"
            )
        if self._holds is not None and self.check_programs:
            missing = np.concatenate([[0], np.cumsum(~self._holds[program_field])])
            low, high = self._part(first, count)
            bad = (missing[high] - missing[low] > 0) & (handlers != self._nop)
            if bad.any():
                i = int(np.argmax(bad))
                self._check_holds(
                    program_field, int(handlers[i]), int(first[i]), int(count[i])
                )
        numbers = self._port_numbers(program_field)
        rows = np.flatnonzero(np.isin(handlers, list(numbers))) if numbers else []
        try:  # each port row checked against those before it too
            for row in rows:
                group = (int(first[row]), int(count[row]))
                self._check_ports(
                    program_field,
                    int(handlers[row]),
                    group,
                    exclusive,
                    self._next + row,
                )
                self._ports[self._next + int(row)] = group
        except ValueError:
            for row in rows:
                self._ports.pop(self._next + int(row), None)
            raise
        if args is not None and args.size and (args.min() < 0 or args.max() > M32):
            raise ValueError("arguments are 32-bit unsigned words")
        for row in range(shape[0] if self._writers or args is not None else 0):
            group, handle = (int(first[row]), int(count[row])), self._next + row
            words = () if args is None else args[row]
            written = self._check_order(
                int(handlers[row]), words, program_field, group, exclusive, handle
            )
            if written:
                self._writers[handle] = (group, written)
        return handlers, first, count, args, shape, program_field

    def _to_thread(self, handler, cluster, group, exclusive, queued):
        """(handler number, group) of a command to work cluster `cluster`'s thread; a
        name is one of that thread's handlers."""
        if group is not None or queued or exclusive:
            raise ValueError(
                "a command to a thread takes no group, and is not queued or exclusive"
            )
        if cluster.__class__ is not int or not 1 <= cluster <= self._work_clusters:
            raise ValueError(
                f"cluster {cluster!r}: work clusters are 1 to {self._work_clusters}"
            )
        owner = self.thread_program
        thread = None if owner is None else owner.threads.get(cluster)
        if owner is not None and thread is None:
            raise ValueError(f"{owner.name} has no thread on cluster {cluster}")
        if handler.__class__ is not int:
            handler = thread.handler(handler) if thread is not None else int(handler)
        return handler, (self._cluster_base + self.thread_first - 1 + cluster, 1)

    def _arch(self):
        """The open card's chip, read once; None without a card's device (a mock)."""
        if "_chip_arch" not in self.__dict__:
            device = getattr(getattr(self.backend, "card", None), "device", None)
            self._chip_arch = device.arch() if device is not None else None
        return self._chip_arch

    def _part(self, first, count):
        """The cores [low, high) of flat group (first, count) on this island (numbers
        or arrays; low == high: none); a group of link cores, its link cores."""
        base, cores = self.island_cores
        if first.__class__ is int and count.__class__ is int:  # a submit's: no numpy
            if self._link_base <= first < self._cluster_base:
                first, island_first = first - self._link_base + self.island_ranks, 0
                end = base + self.island_span
            else:
                island_first, end = self.island_first, base + min(
                    cores, self.island_ranks
                )
            low = min(max(first - island_first + base, base), end)
            return low, min(max(first + count - island_first + base, low), end)
        link = (first >= self._link_base) & (first < self._cluster_base)
        first = np.where(link, first - self._link_base + self.island_ranks, first)
        island_first = np.where(link, 0, self.island_first)
        # a flat group ends at the island's last rank, never on a link core after it
        ranks = min(cores, self.island_ranks)
        end = np.where(link, base + self.island_span, base + ranks)
        low = np.clip(first - island_first + base, base, end)
        high = np.clip(first + count - island_first + base, low, end)
        return low, high

    def _group(self, group):
        if group is None:  # every core the program runs on
            return (0, self._workers)
        first, count = int(group[0]), int(group[1])
        if count < 1 or first < 0 or first + count > self.ranks:
            raise ValueError(
                f"group ({first}, {count}) is not inside {self.ranks} ranks"
            )
        return (first, count)

    def _queue_command(
        self,
        handler,
        group,
        args=(),
        exclusive=False,
        flags=0,
        program_field=0,
        budget=None,
    ):
        """Queues one command (handed at the next _hand). A runtime handler's command
        to cores waits first, after a give-up seen, until those cores are known free
        (_free_for, within `budget` s: the caller's timeout, default the load's
        deadline)."""
        self._check_alive()
        # After a give-up seen a core may still settle and take no command: a runtime
        # command (not the dispatcher's own, not a program's) waits for its cores first
        if (
            self._unsure
            and self._user_max < (handler & 0xFF) < self.h["KM_HANDLER_DEADLINE"]
            and not flags & (self._flag_dispatcher | self._flag_queue)
        ):
            self._free_for(handler, group, flags & self._flag_part, budget)
        first, count = group if group else (0, 0)
        flags |= self._flag_exclusive if exclusive else 0  # the kernel orders it
        words = [0] * 16
        words[self._hdr] = handler & 0xFF | flags << 8 | program_field << 24
        words[self._group_at] = first | count << 16
        for position, value in zip(self._arg_at, args):
            words[position] = int(value) & M32
        self._words.extend(words)
        self._firsts.append(-1 if flags & self._flag_queue else first)
        self._counts.append(count)
        self._fl.append(flags)
        handle = self._next
        self._next += 1
        return handle

    def _settling(self):
        """A give-up at its deadline seen (not a probe's): from now a core may still
        be settling it (waiting for its own lines, up to its wait limit), so no
        runtime command reaches a core before a probe finds it free."""
        if self._probing:
            self._probe_given_up += 1
            return
        self._unsure, self._known_free = True, set()  # every group known free dropped
        if self._on_given_up is not None:
            self._on_given_up()

    def _free_for(self, handler, group, part, budget):
        """Before a runtime command to `group` after a give-up seen: a NOP to its cores,
        again while given up, until one completes within `budget` s (default the
        deadline, or _budget_given); then known free. Probe give-ups counted apart;
        KomorebiError naming the cores not free in time, the run going on."""
        if not group or int(group[1]) == 0 or int(group[0]) >= self._cluster_base:
            return  # no core addressed (the dispatcher's own, or a thread's)
        key = (int(group[0]), int(group[1]), part)
        if key in self._known_free:
            return
        budget = budget if budget is not None else (self._deadline_s or 1.0)
        if self._budget_given is not None:  # a caller's limit, given to its commands
            budget = max(self._budget_given - time.monotonic(), 0.0)
        if self._budget_cap is not None:
            budget = min(budget, self._budget_cap)
        deadline = time.monotonic() + budget
        self._probing = True
        try:
            while True:
                handle = self._queue_command(self._nop, group, (), False, part)
                try:
                    try:
                        self.wait(handle, max(deadline - time.monotonic(), 0.0))
                    except WaitTimeout:  # its event comes at its deadline at the latest
                        self.wait(handle, PROBE_LATE)
                    break
                except CommandTimeout as error:
                    if not error.given_up:  # late: a core ended at its own limit
                        raise self._probe_ended(handler, error, late=True) from None
                    self.forget([handle])  # the host's own probe: not the user's
                    if error.recovered:
                        self._probe_recovered(handler, error)
                    if self._ended(error):  # never free: no wait helps
                        raise self._probe_ended(handler, error, late=False) from None
                    if time.monotonic() >= deadline:
                        cores = error.cores
                        if self._name_cores is not None:
                            cores = self._name_cores(cores)
                        cores = [core for core in cores if not core.get("far")]
                        cores = [c for c in cores if _still_waiting(c)] or cores
                        shown = "; ".join(
                            describe_core(core) for core in cores[:PROBE_NAMED]
                        )
                        more = len(cores) - PROBE_NAMED
                        raise _CoresNotFree(
                            f"{_runtime_name(handler)}: refused before it was "
                            f"sent: a core still waits for a line of a given-up "
                            f"command after {budget:.3g} s, and a runtime command it "
                            f"cannot take ends the run at its deadline; the run goes "
                            f"on: {shown or 'no core named'}"
                            + (f" and {more} more" if more > 0 else "")
                        ) from None
        finally:
            self._probing = False
        self._known_free.add(key)

    def _named_cores(self, cores):
        """An error's cores, this island's, named as the run names them."""
        cores = cores if self._name_cores is None else self._name_cores(cores)
        return [core for core in cores if not core.get("far")]

    def _probe_recovered(self, handler, error):
        """A probe's give-up reset and loaded again cores whose own wait had ended
        (load(recover=True)): said in the log, since each core's own state started
        again; kept in `recoveries` as any give-up's."""
        reset = set(error.recovered)
        named = [c for c in self._named_cores(error.cores) if c["core"] in reset]
        said = "; ".join(describe_core(core) for core in named) or ", ".join(
            f"core {core}" for core in sorted(reset)
        )
        self._log(  # the session's log (StopMixin._log)
            f"{_runtime_name(handler)}: before it, cores still in a given-up "
            f"command whose own wait ended were reset and loaded again: {said}"
        )

    def _ended(self, error):
        """The cores of a probe's give-up that ended at their own wait limit (gave up
        "limit": the core stopped) and were not reset and loaded again: such a core
        takes no command again, so no wait makes it free."""
        reset = set(error.recovered)
        return [
            core
            for core in self._named_cores(error.cores)
            if core["core"] not in reset
            and any(
                (core.get(kernel) or {}).get("code") == "limit"
                for kernel in ("reader", "writer", "compute")
            )
        ]

    def _probe_ended(self, handler, error, late):
        """The error when a core of the probe's group ended at its own wait limit and
        was not reset: `late`, the dispatcher's reset failed (a link core keeps no reset
        list) and the run ended; else nothing resets it (no reset list:
        recovery_refused)."""
        ended = self._ended(error)
        said = "; ".join(describe_core(core) for core in ended[:PROBE_NAMED])
        why = (
            "the dispatcher could not reset it; the run has ended by that core's rule"
            if late
            else f"nothing resets it (no reset list: {self.recovery_refused}); it "
            "takes no command again, so the run cannot go on with it"
        )
        return KomorebiError(
            f"{_runtime_name(handler)}: not sent: "
            + (f"{said}: ended at its own wait limit" if said else "a core ended")
            + f" while it settled a given-up command, and {why}: load it again; the "
            f"dispatcher's report: {error}"
        )

    def _hand(self):
        """Gives the commands submitted one by one to the port, as one block."""
        if not self._counts:
            return
        if self._unfenced:  # one DRAM barrier for every block of these commands
            self.backend.fence()
            self._unfenced = False
        rows = len(self._counts)
        words = np.frombuffer(self._words, np.uint32).reshape(rows, 16)
        first = np.frombuffer(self._firsts, np.int32)
        count = np.frombuffer(self._counts, np.int32)
        flags = np.frombuffer(self._fl, np.uint8)
        self._send_block(words, first, count, flags)
        self._unsent()

    def _send_block(self, words, first, count, flags):
        """Notes handles handed .. handed + n - 1 (groups, flags, sequences) and queues
        their commands in the port. A queued command's first is -1 (the kernel's)."""
        rows = len(words)
        row = self._handed - self._base
        self._grow(row + rows)
        has_cores = count > 0
        self._first[row : row + rows] = first
        self._count[row : row + rows] = count
        self._flags[row : row + rows] = flags
        taken = has_cores * np.ones(rows, np.int64)  # a sequence number a command
        self._sequence[row : row + rows] = np.where(
            has_cores, self._next_sequence + np.cumsum(taken) - taken, 0
        )
        self._next_sequence += int(taken.sum())
        self.port.enqueue(np.ascontiguousarray(words))
        self._handed += rows

    def _grow(self, rows):
        have = len(self._has)
        if rows <= have:
            return
        size = max(rows, 2 * have, 1024)
        for name in COLUMNS:
            old = getattr(self, name)
            new = np.zeros(size, old.dtype)
            new[:have] = old
            setattr(self, name, new)

    # Graphs -----------------------------------------------------------------------

    def run_hostfed(self, graph, bindings=None, timeout=10.0, engine=None):
        """Runs a graph or a stream host-fed: its executor on the host, its commands
        through this run's host ring. Returns a HostfedResult (status, error, registers,
        runs, commands, events); see `komorebi.engines.graph_hostfed`. Either
        dispatcher serves it: it sends plain commands."""
        if stream_hostfed.is_stream(graph):
            return stream_hostfed.run_hostfed(self, graph, bindings, timeout)
        return graph_hostfed.run_hostfed(self, graph, bindings, timeout, engine)

    # Engines ----------------------------------------------------------------------

    _engine_state = None  # komorebi.engines.control.Engines, from the first engine call

    def _engines(self):
        _serves(self, "engines", "run.upload, start, ...")
        if self._engine_state is None:
            self._engine_state = control.Engines(self)
        return self._engine_state

    def upload(self, stream_or_graph, kind=None):
        """Writes a Stream's or a Graph's upload (or encoded bytes of `kind` "stream"
        or "graph") into the dispatcher's upload region, first fit beside the
        others; returns its Upload. ValueError, before any write, if it does not fit."""
        return self._engines().upload(stream_or_graph, kind)

    def release(self, upload, timeout=10.0):
        """Frees an upload's lines; a kept graph is dropped first (CANCEL)."""
        self._engines().release(upload, timeout)

    def start(self, upload, bindings=(), kept=None, timeout=10.0):
        """Runs an upload (KM_HANDLER_RUN) and returns its EngineHandle. A graph takes
        `bindings` (a dict by name, or a list of words); `kept` sets its keep bit.
        Raises EngineRejected if the kernel rejects the command."""
        return self._engines().start(upload, bindings, kept, timeout)

    def restart(self, req, bindings=(), timeout=10.0):
        """Runs the kept graph with `req` again with new bindings; an EngineHandle."""
        return self._engines().restart(req, bindings, timeout)

    def cancel(self, handle, timeout=10.0):
        """Cancels a running engine (KM_HANDLER_CANCEL); its error event ends the
        handle."""
        self._engines().cancel(handle, timeout)

    def wait_engine(self, handle, timeout=10.0):
        """Waits for an engine's end and returns its EngineEvent. Raises EngineError
        (its error event), EngineTimeout or KernelFailed."""
        return self._engines().wait(handle, timeout)

    def _settle(self, handle):
        """Marks a command that has an event only when rejected (RUN, CANCEL) as
        answered, once an event of a later command arrived."""
        i = handle - self._base
        if self._has[i]:
            return
        self._has[i] = True
        oldest_row, end = self._oldest - self._base, self._handed - self._base
        waiting = ~self._has[oldest_row:end]
        self._oldest += int(np.argmax(waiting)) if waiting.any() else end - oldest_row
