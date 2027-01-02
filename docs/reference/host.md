---
title: Host API
summary: Program, Session and Run, the Python interface that loads a program onto every Tensix core under the dispatcher, submits commands to groups, waits for them, and reads back state and trace.
tags:
  - reference
  - host
---

# Host API

Status: implemented for host-fed runs on one Blackhole card.

```python
import komorebi as km

with km.Session(card=0) as session:
    run = session.load(program)
    handles = [run.submit("map", group=(job * 8, 8), args=[...]) for job in range(15)]
    run.wait(handles, timeout=5.0)
    run.stop()
    trace = run.trace()
```

`import komorebi` needs no tt-metal tree. `km.Session` loads the package's native module
on first use; neither ttnn nor torch is imported. Data goes to and from the card as
numpy arrays (see [Tensors](#tensors)).

## `Program`

`km.Program(name, kernels, buffers=[], args=None, compile_args={}, compute={},
defines={}, depth=4, handlers={}, opt={}, noc={})` describes what the persistent kernel runs. It opens
nothing.

| Field | Meaning |
|---|---|
| `kernels` | a directory with `reader.cpp`, `compute.cpp` and `writer.cpp` (or `movement.cpp` and `compute.cpp`, [movement](movement.md)), or a dict of the paths. Each source defines `kernel_main` (the kernel form) or `km_program` (the runtime's form, [below](#several-programs-in-one-run)) |
| `buffers` | `km.Buffer(index, format, page_bytes, pages, name="")`: circular buffers on every core (`name`: what the kernels call it, named when its index is past the chip's); `format` is a data type name (`"bfloat16"`, `"float32"`, `"float16"`, `"int32"`, `"uint32"`, `"uint16"`, `"uint8"`, the block formats `"bfp8_b"`, `"bfp4_b"`, `"bfp2_b"` (`"bfloat8_b"`, `"bfloat4_b"`) and `"bfp8"`, `"bfp4"`, `"bfp2"`); a program's buffers are of one exponent family, and an A-family buffer needs `fp32_dest_acc_en` off ([tile formats](formats.md)) |
| `args` | `args(core) -> (reader, writer, compute)`: the program's own runtime arguments of each core, after the runtime's start-up arguments |
| `compile_args` | `{"reader": [...], "writer": [...], "compute": [...]}` |
| `compute` | compute kernel options, the fields of tt-metal's `ComputeConfigDescriptor` (v0.81.1): `math_fidelity` (`"LoFi"`, `"HiFi2"`, `"HiFi3"`, `"HiFi4"`), `unpack_to_dest_mode` (`"UnpackToDestFp32"` or `"Default"` for every circular buffer, or `{cb: name}` with the others `Default`), and the flags `fp32_dest_acc_en`, `math_approx_mode`, `dst_full_sync_en`, `bfp8_pack_precise`, `enable_trisc2_rvv` (compiles the pack core's code with the RISC-V vector extension; only where the chip's table entry, `chips.CHIPS[arch].vector_extension`, says it has one: `True` on a chip without it raises `ProgramError`, and `"if_present"` asks it only where there is one, the kernel taking its `#if defined(__riscv_vector)` form or its scalar `#else`); any other name raises `ProgramError`. `komorebi.program.several.compute_config(options)` gives these options as the native `Launch` takes them, for a host-side runner that launches a kernel of its own |
| `defines` | `{name: value}` for all three kernels |
| `broadcast_wait` | `False` (the default): the kernels as before the guard, and the program follows the rule that a command casting a word on a broadcast is not followed at once by one casting on the same cores (else a receiver can miss the cast and the command gives up at the wait limit); `True` builds them with `KM_BROADCAST_WAIT` 1: a broadcast without a buffer waits at `finish` until every receiver cleared its VALID, +0.44 µs a command that casts a word and some hundred bytes of kernel text ([broadcast](broadcast.md#a-broadcast-without-a-buffer)). A define `KM_BROADCAST_WAIT` that says otherwise raises `ProgramError` |
| `ordered` | `False` (the default); `True`: every core takes the commands of its groups in the order they were given, however long it was busy, and ends one without waiting for another core: the last core to leave acknowledges it. All programs of a load alike, a depth that is a power of two, the X280 dispatcher, and `load(recover=False)`, for a core loaded again would not know its place |
| `guard` | `True` (the default): the kernels give up one command at its deadline and `run.inspect` reads their cores. `False` builds them with `KM_GUARD` 0: plain NoC barriers, no live words, no abort-word polling, no end bookkeeping, so no give-up at a deadline and no inspect (`run.inspect` raises, the load's log says so once, a hang costs a card reset); the one-island byte calls (`km::ask_bytes`, `km::put_bytes`) of a sized tensor or a bank range then skip their range and alignment checks, so a bad offset or L1 address goes to the NoC unchecked; a refused far call (a page line, `km::write_l1` or `km::add_word` toward an island it cannot reach) stops the run with `bad_item`, where the default build gives up the command alone as `refused`, and `km::write_l1` and `km::add_word` do not test an address against the end of L1; programs that share the runtime's kernels (a list, a dict, a merge) must agree, else `ProgramError` names two. A define `KM_GUARD` that says otherwise raises `ProgramError` ([the guard's hazard](hazards.md#a-wait-that-never-completes)) |
| `own_island_pages` | `False` (the default): a load of islands with the tensor table refuses a mover's source line (the reader's or writer's, or a file it includes by a quoted path beside it, comments and strings aside) that names one of tt-metal's own page calls (`noc_async_read_page`, `noc_async_write_page`, the `_tile` forms, `InterleavedAddrGen`), naming the file and line, unless the line says `// km: own island` (the call means the core's own island's bank): the marker on the call's line is the default way. `True`, its variant: every such call in the program's movers is taken as marked, and the load's log counts them once ([the hazard](hazards.md#a-page-read-with-tt-metals-own-call)) |
| `depth` | mailbox slots the cores scan and the dispatcher uses, 1 to 64 (`KM_RING_SLOTS`; [the cost of depth](../../experiments/x280/dispatcher/README.md#ring-slots-and-depth)) |
| `handlers` | `{name: number}`, or a header whose `constexpr uint32_t kHandlerName = n;` lines give them (`kHandlerBigStep` becomes `"big_step"`); numbers 1 to 239 |
| `opt` | `{"reader": "Os", "writer": "Os"}`: an optimisation level per kernel, one of the runtime's `O0`, `O1`, `O2`, `O3`, `Os`, `Ofast`, `Oz` (anything else raises `ProgramError`); a kernel without one keeps the runtime's default, `O2` for the reader and writer and `O3` for the compute kernel (its three threads together), except the writer on Wormhole: `Os` there, as its CPU holds 16 KiB of code (`chips.Chip.writer_opt`). A set level also defines `KM_OPT_LEVEL` for that kernel, so that it is cached apart; `program.kernel_opt(kernel)` gives the level `"reader"`, `"writer"` or `"compute"` is built with (a `"movement"` level is the reader's and the writer's), None for the runtime's default |
| `noc` | `{"reader": 1, "writer": 0}`: the NoC each data-movement kernel uses, 0 or 1; without it the reader is on NoC 0 and the writer on NoC 1. Both on one NoC, or a name other than `reader` and `writer`, raises `ProgramError`; programs that share cores or switch groups give the same `noc` ([movement](movement.md#the-noc-of-each-cpu)) |

`program.thread(cluster=1, sources, regions, words, host_fallback, deadline,
prefetch="documented", handlers={})` adds an
X280 thread on a work cluster (one per cluster; `clusters=(1, 2, 3)` declares it on
each, `program.region(name, value)` a region shared by threads on one bank); see
[X280 threads](../threads.md). `handlers` names the commands its `kmx_program` answers,
as `handlers` above does for the kernels ([commands to a
thread](threads.md#commands-to-a-thread)).

### The kernel buffer

A program's three kernels share the session's kernel buffer. When a program is loaded
its build is laid out against that buffer: `program.sizes` (a `km.KernelSizes`) holds
the packed text per thread, the total and the buffer, and the session log has them in
one line. On a chip whose writer CPU holds a fixed amount of code (Wormhole's NCRISC:
16 KiB, `chips.Chip.writer_code`) a second line has the writer's text and margin
and level (`writer code: 12,748 of 16,384 B, margin 3,636 B, writer level 0`). A
writer over it is built again at the next writer level
([overlays](overlays.md#transfers-to-and-from-the-host)); at the highest, under 1,024 B
of margin (`load.WRITER_MARGIN`), the load warns (`UserWarning`): a little more writer
code no longer builds there. An island load still over at the highest level may be
built without the far paths (the near build, same section), and its line says so. `komorebi.session.kernels.kernel_sizes(build)` makes one from a native
`kernel_build`'s result (config bytes, buffer, text per thread, the runtime's message). The only limit a program meets is a core's L1; inside it the buffer is
**adaptive by default and configurable on request**:

- **Adaptive** (no `kernel_bytes`). tt-metal fixes the buffer when the card is opened
  and builds kernels only on an open card, and a script makes its tensors before it
  loads, so the session opens at the runtime's 70,656 bytes and the load follows the
  build: when the kernels need more (their total and a margin of 1,024 bytes, 64-byte
  aligned), or when the L1 budget table does not fit and the kernels need less, the
  load undoes itself, closes the card, opens it again at that size, makes every tensor
  the session made again at its address and writes into it what it was given, then
  loads. The log says so in one line before (the size before and after, and why) and
  one after (the tensors, the bytes, the seconds: 0.04 to 0.07 s on a P150A for the
  dense Linear class and the decode, whose weights are written after the load). A
  tensor in L1 keeps its address (L1 tensors are made from the top of L1), and one
  that would come back at another address raises `km.KomorebiError`. A load that fits
  costs nothing more. The session keeps what it needs for this until its first load:
  references to the arrays given to `session.tensor`, `session.write` and
  `tensor.write`, never copies, and nothing for a tensor made empty and not written
  ([hazards](hazards.md#a-session-that-follows-its-kernels)).
- **Configurable** (`kernel_bytes=N`). The buffer is N and stays N; a program that does
  not fit raises `km.KernelSizeError` before anything is loaded, naming the total, the
  buffer, the largest thread and the size that would hold it.
- **The one refusal.** Where the load cannot follow the kernels, the same
  `km.KernelSizeError` says why and the size to give: a run already
  loaded on the card (a second, larger program later: its kernels may have written
  the tensors), a session on a given device, and an island or mesh session (opening a
  mesh again re-initialises every card the process holds; an island session keeps its
  160 KiB). A merged class that does not fit places its largest handler as an overlay
  only after such a refusal: a session that follows its kernels gives them the room
  first.
- **What the session already holds.** A load's L1 budget table has a row "L1 held by
  the session": the L1 top down to the session's lowest L1 buffer (its L1 tensors, a
  run not stopped), less what an island session keeps. A table that does not fit with
  it raises `km.L1BudgetError` before the launch, saying to free those tensors or to
  load the program of most L1 first. A stopped run gives its L1 back (its host transfer
  buffer, control blocks and trace, all read back), so a second program loads after it.
- **Remembered** (no `kernel_bytes`). Each load keeps the buffer its kernels needed in
  the build cache's `kernel_buffer.json`: by program (its kernels' sources, defines and
  compile arguments) and by script (the running file, the session's shape, with its
  dispatcher when that is not the chip's own (a Tensix-dispatcher session on Blackhole has
  entries of its own), and a digest
  of the package's Python and native headers, so an entry measured with other kernels
  is not read), the script's entry grown at each load and at close to that run's largest, never
  lowered (but as below, on islands); every write holds one lock (`kernel_buffer.json.lock`
  beside the file), so runs that close at once keep each other's entries. The next
  run of the script opens at it, or at `Session(expect=program)`'s entry for a made
  hand program, and the log's first line says which size and why. A class is made on
  its session, so its hint is the script's entry. A stale entry costs one reopen (one
  card), or, on islands (two cards or a split card), which open at 160 KiB when nothing is remembered, the refusal
  with the size, written so the next run opens right (so an island session opens with
  an eighth more, at least 8 KiB, and its entry shrinks only when a run needs under
  three quarters of what it opened with); a file that cannot be read is no
  entry (logged once), and code with no file (`python -c`) keeps none.

Lowering the reader and writer to `"Os"` (and the compute kernel only when that is not
enough, since its hot loops are what `O3` is for) makes the kernels smaller in either
case.

A program's own header (its handlers, buffers and argument indices, shared by its
kernels and its driver) is read with `km.abi.constants(path,
known=km.abi.headers().constants)`: every `constexpr uint32_t k*`, `#define KM*_*` and
enum value, as a dict; it may use the package's constants by their C++ names
(`km::kBroadcastArgs`). A constant the reader cannot evaluate raises `abi.HeaderError`.
`km.abi.struct_fields(path, name)` gives the field names, in order, of a struct of
`uint32_t` words in a header (`BroadcastArgs`, a hand kernel's own arguments); any
other member raises.

The runtime owns circular buffers 29 and 30 (the command's token for compute and
writer), 31 (the trace) and 32 (a chain's words); a program uses 0 to 28.

`program.handler(name)` returns a `km.Handler`: the handler's number (an `int`) that also
names its program (`.program`). `submit`, `submit_many`, `graph.command` and a stream's
`submit` take it, and put the program's place in the run, the **program field**, into
bits 24 to 31 of the command's header word (`.field`; 0 is the run's first or only
program). A stream and a graph keep the handler they were given and settle it against
the run's programs when they are uploaded ([streams](../streams.md#building-a-stream),
[graphs](../graphs.md#building-a-graph)). A name or a
plain number is a handler of the run's first program, so a run of
one program is written as before. Each program numbers its handlers 1 to 239 on its own:
two programs may both have handler 1.

### Several programs in one run

A program in the **runtime's form** has a source per kernel that defines, in place of
`kernel_main`, the function the runtime's command loop calls for a command of that
program:

```c++
#include "komorebi/device/core/km_program.hpp"

void km_program(km::Reader& reader, const km_command_t& command) {
    switch (km::handler(command)) {
        case kHandlerTrace: trace(reader, command); break;
    }
}
```

and the same with `km::Writer&` (it may return `bool`: false sends no completion, the way a
writer body's false does) and `km::Compute&`. The host tells the forms apart from the
sources: one that defines `km_program` (comments aside) is in the runtime's form, any
other is in the kernel form (`kernel_main`). A program whose sources mix the forms, or a
source that defines both, raises `ProgramError`. The runtime owns `kernel_main` and the loop; each program is
an [overlay](overlays.md#a-program-as-an-overlay) under them.

```python
run = session.load({tracer: (0, 88), expert: (88, 32)})  # each group its own program
run = session.load([tracer, expert])  # combined: every core holds both
run.submit(tracer.handler("trace"), group=(0, 88), args=[...])
```

| `session.load(...)` | What the cores hold |
|---|---|
| `program` | the kernel form: its kernels as before; a program in the runtime's form, the runtime's kernels with that program |
| `{program: (first, count), ...}` | each group its own program and buffers (disjoint groups; a core outside them holds no program) |
| `[program, ...]` | every core every program, in one L1 layout: buffer indices disjoint, or an index both declare declared identically (then one shared buffer); otherwise `km.L1LayoutError` with the L1 budget table |

What each takes:

| | `program` | `{program: group}` | `[program, ...]` |
|---|---|---|---|
| a program in the kernel form (a class by default) | yes | no | no |
| a program in the runtime's form, by hand or a class made with `form="runtime"` ([classes](classes.md#the-runtimes-form)) | yes | yes | yes; a class made `beside=` the others leaves their buffer indices |
| per-core `args` | yes | yes, each program's at its place | yes, each program's at its place |
| a program's own overlays | yes | yes | yes |
| a dynamic handler | the kernel form only | no | no |
| `run.load(program, group=...)` | no | yes | no |
| a class's constants, and sets of a handler's constant parameters (`handlers=`) | yes | yes | yes |
| `km.ANY` among a handler's sets | yes | yes; a set added for a program runs on the cores that hold it ("does not hold" after a switch to another) | yes; a class made `beside=` builds its sets at the indices it leaves |
| `km.merge` of classes in the kernel form, or a class merging classes (`class Layer(Gate, Linear)`) | yes | "several programs in one run are each in the runtime's form" | "several programs in one run are each in the runtime's form" |
| `km.merge` of programs in the runtime's form: hand programs, classes made with `form="runtime"`, or both | yes | yes | yes |
| `km.merge` of a class in the kernel form with a program in the runtime's form | "a class in the kernel form merged with programs in the runtime's form" | the same | the same |
| `km.merge` of classes in the kernel form made with listed sets (`handlers=`) | yes | "several programs in one run are each in the runtime's form" | the same |
| `km.merge` of a class made with `km.ANY` | "made with km.ANY, whose sets are compiled on first use" | the same | the same |
| `km.merge` of a class in the runtime's form made with sets | "made with sets of its handlers' constant parameters" | the same | the same |
| a class merging classes made with `form=` or `beside=` | "form= at the make of a class merging" | the same | the same |
| `run.addon` of an overlay | yes | yes | yes; built against the runtime's kernels, which have no compile arguments: `compile_args=` gives a program's |
| `run.addon(..., handler=True)` (every program names slot bytes: `Program.slots(bytes=)`) | yes | yes | yes |
| `broadcast_wait=True` | yes | yes | yes; in a merge of programs in the runtime's form it is the source's own define |
| `guard=False` | yes | yes, every program of the list the same | yes, every program of the dict the same; a merge of programs (or classes) of different guards is refused |
| a subclass of a class program | yes | yes | yes |

In the rows after `run.load`, a class in a list or a dict is made with `form="runtime"`,
as the second row says.

The programs' order (the list, or the dict's) is their program field. Programs that share
cores share compute options (`compute`) and `opt` levels. In a run of several programs
every core holds every program's per-core `args` (a group may switch to any): program
p's after the earlier programs', each as wide as its longest list on any core, and its
parts read their own from that place on (`KM_PROGRAM_ARGS_AT`, 0 in a run of one). In
the runtime's form a program has no dynamic handler; its own
overlays are numbered after those of the programs before it
([overlays](overlays.md#several-programs-with-overlays)). A run holds up to 63 programs. `run.programs` lists them by program
field.

**Threads in a run of programs.** A run's X280 threads and ports belong to one program:
whichever of the run's programs declares them (any one, not only the first). A second
program that declares threads or ports is refused (`ProgramError`, "belong to one
program of a run"). The thread images are built once for the run, with each program's
field and handlers as C defines when the run holds several
([threads](threads.md#a-thread-in-a-run-of-several-programs)); `run.submit(...,
cluster=c)` names a handler of that program's thread.

The host refuses (`ValueError`, before anything is sent) a command whose group has a core
that does not hold its program, a queued one unless every core holds it, and a handler of
a program the run does not hold; a stream's or graph's upload is checked the same way for
its commands with a fixed group (a group from registers is not checked). In a run
loaded with a dict the dispatcher refuses the same commands from any source (a stream, a
graph, an X280 thread, a group from registers): `CommandRejected`, reason 13 (`program`),
and the run goes on. `run.check_programs = False` leaves the refusal to the dispatcher.

#### A group switches program

In a run loaded with a dict, a group of cores can change program while the run is live:

```python
run = session.load({tracer: (0, 88), expert: (88, 32)})
handle = run.load(expert, group=(60, 28))  # those cores now hold expert
run.submit(expert.handler("refine"), group=(60, 28), args=[...])
```

`run.load(program, group=(first, count))` is a command (reserved handler 240, from the
host or an X280 thread) like any other: it returns a handle, completes with an event and has the
run's deadline. `program` is one of the dict's: its parts are built and in DRAM, so no
code moves from the host. The cores of the group take it after their earlier commands;
the dispatcher holds it until no command in flight shares a core with it and the job
queue is empty (it is exclusive, never refused for a busy group). From then on the
host and the dispatcher refuse commands for the program those cores held, and take
commands for `program`.

- **What is lost.** The cores' buffers are set up again for `program` (its indices, sizes
  and formats; the runtime's own buffers stay): whatever the old program kept in its
  buffers is gone. A load waits until every buffer of either program is empty.
- **What must fit.** A core holds one program's buffers at a time: the session reserves,
  on every core, room for the largest buffer layout among the dict's programs, beside
  the slots for every program's parts; `km.L1BudgetError` with the L1 budget table when
  it does not fit. Buffer indices are below 64.
- **One build of the runtime's kernels.** A program's parts run on any group's kernels,
  so the groups' runtime kernels must be the same build: programs of a dict share
  compute options and `opt` levels. Each program's parts carry its own buffers' format
  tables, `unpack_to_dest_mode` and `dst_full_sync_en` (its start-up runs at its load),
  so those may differ. Else `run.load` raises `ProgramError` naming the compute option
  and both programs' values, or the symbol of the kernels that differs. A run loaded
  with one program or with a list has no `load`.
- **A thread may load too.** An X280 thread of the run gives a group another program
  with `kmx_load` ([threads](threads.md#a-thread-gives-a-group-another-program)). The
  host then no longer knows which program each core holds, so in a run loaded with a
  dict that has a thread on the card the host's own check is off
  (`run.check_programs` starts `False`): a command whose cores do not hold its
  program is refused by the dispatcher (reason 13, `CommandRejected` naming
  `program`), which sees every load from every source. Set it `True` for a run whose
  thread never loads.

#### A class added to a live run

```python
run = session.load({gate: (0, 60)})  # cores 60 to 119 hold nothing
project = Project(x=x, w=w, y=y, form="runtime", beside=gate, session=session)
field = run.addon(project)  # its program field
run.wait(run.load(project, (60, 60)), 30.0)
run.submit(Project.rows, (60, 60), args=(x, w, y))
```

`run.addon(program)` with a class made in the runtime's form adds it to a run loaded with
a dict as one more program (its program field, after the loaded ones): its parts built
against the loaded kernels with its own buffers' format tables, written into the room
the load reserved, its record written to DRAM. Nothing is written to the cores until a
`run.load` of it. Its buffers lie in the switch area, which by default takes what the
load's L1 table leaves free less 64 KiB (kept for L1 tensors made while the run is
live); `session.load(..., buffers=N)` makes the area N bytes from the runtime's buffers
(0: the largest program's). Its parts go in the load's slots, which cannot grow under a
live run: `gate.ahead(project)` before the load sizes them by its parts and builds them,
so the add takes milliseconds; else `Program.slots(bytes=)`. Its per-core args (a
rectangle, a broadcast, `self.x`) go in a DRAM table, one row per core, which its load
command copies into the switch area; nothing of it is reserved at the launch, and
the load's kernels hold that copy only when such a class is named with `ahead` before
the load
([classes](classes.md#another-class-added-to-a-live-run), item 6). A thread reaches it with `kmx_load`
and its handler with the words `run.thread_words(handler, args)` gives
([threads](threads.md#a-class-added-to-the-live-run)). The refusals:
[classes](classes.md#another-class-added-to-a-live-run).

`run.added_l1()` is the bytes of a core's L1 that an added class's buffers may take (over
several islands: of the one with the least).
`run.remove(project)` takes an added class out again, so that a run may be given more
classes in its life than it holds at once:

- It waits for the run's commands on cores, not for what an X280 thread runs: a thread
  that sends the class's commands itself ends them first.
- The class's program field, the room of its parts and its own overlays' numbers go to
  the classes added after it. The cores empty their slots at the next load of a class
  added since, so no part of the old one runs in its place.
- A command naming the class is refused on the host until it is added again (its parts
  are in the cache). A load by old words, a thread's or a graph's, gives up.
- A program loaded with the run is not taken out.

What a run holds at once: the program fields the overlays' numbers leave (62 less the
load's highest overlay number, the loaded programs' among them), and the room, `session.load(..., reserve=bytes)` of every bank,
where each part takes its own bytes in lines of 64. An add with no field or no room left
raises `komorebi.program.addon.code.RoomError` before anything is written; the caller
removes a class and adds again. An L1 tensor made while any run lives, such as a class's
tables, lies above the run's own L1. One that would reach into it is refused with
`km.L1RoomError` ([why](hazards.md#an-l1-tensor-made-while-a-run-is-loaded)). On a card, 56 classes by turns in a run that holds 49,
each about 41 KB: the words of a class added again equal those before
([added code](overlays.md)).

The session sends each group a load of its own program before `session.load` returns
(the compute cores' hardware start-up on that program's formats). What it costs: the
[example](../../examples/16_two_programs/README.md) and [overlays](overlays.md#a-group-switches-program).

### Programs merged into one

`km.merge(a, b, ..., name=None, overlay=(), resident=(), session=None, l1=None,
log=print)` makes ONE program of programs in the runtime's form: one program field, one
handler numbering, one L1 layout. It is loaded with `session.load(merged)` as any
program is, and a chain, a submit, a stream, a graph and a thread see one program. The
sources' code is not changed.

```python
merged = km.merge(sum_program, scale_program)  # sum's 1, 2; scale's 1, 2 as 3, 4
run = session.load(merged)
run.submit(merged.handler("sum"), group, words)  # a name one source alone has
run.submit(scale_program.handler("scale"), group, words)  # a source's own: mapped
run.submit(merged.handler(scale_program, "empty"), group)  # a name both sources have
```

- **The numbering.** The first source keeps its numbers; each next source's handlers,
  in their own order, take the numbers after the highest so far. The build prints each
  source's handlers with their merged numbers. Past 239 is refused with the count. A
  name two sources have is refused by `merged.handler(name)`, which names both: give
  the source, `merged.handler(source, name)`, or the source's own handler.
- **How a command reaches a source.** Each kernel's part is a table from the merged
  number to the source and its own number, linked with each source compiled on its
  own (its `compile_args` and `defines`; the names one source defines never meet
  another's, while the data the runtime's headers define is one copy in the part). A command of the first source goes to it as it came; any other gets a
  copy with the source's own number. A chain's records go through the same table, so
  one chain names handlers of every source ([the chain](chain.md#a-record-of-another-programs-handler)).
- **Buffers, options, threads.** The list load's rule: buffer indices disjoint, or an
  index declared identically by both (one shared buffer); else `km.L1LayoutError`
  naming both, with the table (of `session.l1()` or `l1=` when given). The sources share
  compute options, `opt` levels and NoCs. One source may take per-core `args`. X280
  threads and ports are the first source's (its commands keep their numbers); another
  source with them is refused ("X280 threads and ports belong to one program of a run;
  declare them in one"), and so is a source with them given after the first ("its X280
  threads name its own handler numbers, which only the first source keeps; merge it
  first").
- **Where the code lives.** When everything fits, every source is resident: its code
  is in the part. When the load's L1 table does not fit, the load places the largest
  resident source as an **overlay** (its own part, loaded on demand into a slot the
  sources placed as overlays share) and builds again, until it fits or none is left
  (`km.L1BudgetError`). `overlay=[source, ...]` and `resident=[source, ...]` fix sources
  either way; the unit is a whole source (a hand source's switch cannot be cut), so a
  marker naming a handler is refused. The load prints where each source's code lives.
  A merged program with a source placed as an overlay is loaded alone (not in a list or
  a dict), since its overlays take the run's slots and numbers.

What it costs, example 16 (`--phase merged`), one Blackhole p150a, 1,350 MHz,
2026-11-16; cycles from the reader taking a command to its completion, median core,
one command at a time:

| Command | sum alone | sum and scale as a list | merged | merged, scale an overlay |
|---|---:|---:|---:|---:|
| empty (sum's), 1 core / 120 | 1,051 / 1,216 | 1,057 / 1,206 | 1,092 / 1,235 | 1,093 / 1,239 |
| a sum of 16 tiles, 1 core / 120 | 6,451 / 2,136 | 6,461 / 2,118 | 5,831 / 2,175 | 5,847 / 2,158 |
| empty (scale's, its number mapped), 1 core / 120 | | | 1,156 / 1,307 | 1,266 / 1,428 |

A merged program's command costs about 40 cycles more than one program's (18 on 120
cores), the table and the call of the source; a command of a source other than the
first about 65 more (the copy of the command); one of a source placed as an overlay,
held, about 110 more again (the overlay's check and call). A sum on one core ran 620
cycles faster merged than alone; that difference is not looked into. The parts are larger than
the sources' together (example 16 merged: reader 3,264 B against 1,536 + 1,536): each
source keeps its own copy of the runtime's functions it uses.

A class made with `form="runtime"` ([classes](classes.md#the-runtimes-form)) is a source
like a hand program: classes made so merge with each other and with hand programs, into
one program in the runtime's form, each source its own unit. Made `beside=` the other
sources, a class leaves their buffer indices. A class's handler is named through its
class there too (`Gate.gate` names the merged number of the one source of that class).
Classes in the kernel form merge with classes in the kernel form only, as one program in
the kernel form ([Classes merged into one](classes.md#classes-merged-into-one)).

Not merged, each refused with its reason: a program in the kernel form (it owns
`kernel_main` and the loop; merge it in the runtime's form, each source defining
`km_program`); a class in the kernel form with a program in the runtime's form (make
every class with `form="runtime"`, or every class in the kernel form); a class made with
sets of a handler's constant parameters or `km.ANY` (a merged program builds each
handler once); a merged program as a source (merge its sources); a source with overlays
of its own (`Program.overlay`: their numbers are the ones a merged program's sources
placed as overlays take). Sources whose buffers are of both exponent families are
refused as one program is (one family a kernel).

Classes in the kernel form merge with their listed sets ([Classes merged into
one](classes.md#classes-merged-into-one)). Lifting the refusal in the runtime's form
would need the source's unit to keep each set's handler under the merged numbers;
`km.ANY` would need a first use that compiles the set against the source's unit and
adds it under the merged program's numbers.

## `Session`

`km.Session(card=None, device=None, pll_mhz=None, tree=None, log=None,
grid_timeout=10.0, kernel_bytes=None, channel=256 << 20, slow_code=False,
dispatcher=None)`, or
`km.Session(cards=[...], ...)` over several cards (below and [Islands](islands.md)),
whose session and tensors take the calls below with the same names and keywords
([what is the same](islands.md#what-is-the-same)).

- `cards=[a, b, ...]`, given alone (without `card` or `device`), gives one session over
  them, each card's chip an island with flat ranks ([Islands](islands.md), which lists
  that session's own arguments); `cards=[a]` is that session over one island, `card=a`
  the card's own session. `card=a, islands=n` (2 to 4; any other n but 0 and 1 is
  refused there by name) is that session over the one card split into n islands ([a card split into islands](islands.md#a-card-split-into-islands)).
  A whole model over cards holds more than 32 tensors: `cards=[...], tensors=N` (the
  [tensor table](islands.md), refused at the 33rd tensor otherwise).
- `pll_mhz` is the X280 clock. The runtime's table is 15, 200, 800, 1000, 1250, 1350, 1500
  and 1750 MHz; a runtime built before 1250, 1350 and 1500 were added has 15, 200, 800,
  1000 and 1750. One PLL clocks all four X280 clusters, so the work
  clusters' threads run at it too. Not given, the session uses 1350. A runtime that does
  not offer 1350 answers "no PLL solution" before it touches the clock; the session
  then uses 1000 and logs that once, and `session.pll_mhz` names the clock in use after
  the first `load`. A clock that was given and is not offered is an error whose text
  lists the clocks the runtime offers. 1750 is an opt-in: it loses loads when the Tensix
  grid is under full matrix load (the card lowers its core voltage; the dispatcher
  trapped in 9 of 18 such runs), and it is never the default; safe use is the caller's
  claim. A host-fed command at depth 16 costs 1.228 microseconds at 1000 MHz and 0.726
  at 1750, one after the other on one card (`experiments/x280/dispatcher/measure.py bench
  --n 100000 --depth 16 --group 1 --batch 64 --host-depth 64 --pll 1000`, then `--pll
  1750`). Before the session sets the clock, the runtime that opens the cluster leaves
  it at its safe 200 MHz. The session's log names the clock it set.

- `dispatcher` is `"x280"` (X280 cluster 0) or `"tensix"` (the grid's last Tensix core,
  outside every group: the program runs on the other cores, 119 on a P150A; a card
  split into islands has one an island, its rows' last core,
  [a card split into islands](islands.md#a-card-split-into-islands)). Not given,
  `KMR_DISPATCHER` names it, else the X280 where the build has its runtime and the
  Tensix core where it has not. Both take the same commands through the same host ring
  and event ring; the Tensix dispatcher's event times are in its chip's wall clock
  (`Event.tick_mhz` ticks a microsecond) and it needs the host channel, its area just
  past the session's region. It serves plain commands: `submit`, `submit_many`, `wait`,
  `drain`, events, result words, exclusive commands, deadlines, EXIT and
  the run's end, `session.read` and `write` while a run is loaded, chains (`run.chain`),
  overlays and add-ons (`Program.overlay`, `run.addon`), and several programs (a dict or
  list to `load`, `run.load`: a load waits until no command in flight shares a core with
  it). Like the X280 dispatcher it keeps the program each core holds and refuses a
  command for another (reason 13), beside the host's own check. It refuses by name
  (`km.NotServed`), at the load or the call: shared regions; on a chip with no X280
  (Wormhole), X280 threads but one on its own core, X280 ports and X280 ranks
  ([X280 threads](../threads.md#on-the-tensix-dispatchers-core)); on a card split into
  islands, X280 threads, X280 ports and X280 ranks; on Wormhole, a card split into
  islands, whose writer is over NCRISC's 16 KiB
  ([islands](islands.md#under-the-tensix-dispatcher)). It
  serves a host-fed stream or graph (`run.run_hostfed`), whose commands are plain ones,
  and the resident stream and graph engines (`run.upload`, `run.start`): they run on
  TRISC 0 of its core as a third source of commands beside the host and the thread, over
  rings in its L1, the uploads in a 64 KiB region there. It serves the
  trace (`trace=`) and gives a program's command up at its deadline as the X280
  dispatcher does: it reads the group (the deadline's inspect), writes the slot's abort
  word, and once every core left the command the event is a
  `CommandTimeout` with `given_up` and the run goes on. With the reset lists
  (`recover=True`, kept in a DRAM tensor that it reads) a core still in the command
  after 20 ms, or one whose kernel ended, is reset and loaded again; without them, or
  when another command in flight holds that core, the run ends. It serves
  `run.inspect`, read from its core's L1, and `run.reset_core`. Its TRISC 2 watches
  its two loops: one without a pass for 100 ms is in `run.stalls` ("stalled", then
  "back" once it passes again); unlike the X280's watch it does not send the loop
  back in, so a loop that never passes again is never "lost". It serves the
  job queue (`queued=True`) as the X280 dispatcher does, and dynamic runs: the cores'
  status lines land in its core's L1, it ends a quiet run with the end command and
  turns a line that gave up into the run's deadline (`MessagesGaveUp`), as the X280
  dispatcher does. Their X280 ranks (on Blackhole, cluster 1's thread) write their
  lines there too, and it stores the run line (start and end) into that thread's area.
  `session.dispatcher` names the one in use ("x280" or "tensix", read-only; an island
  session's is that of its islands); `session.ranks` is the cores a load's program runs on (the
  grid's, less a Tensix dispatcher's core); `run.tick_mhz` is its dispatcher's ticks a
  microsecond, for the result block's tick counts.

- `card` selects the card through `TT_VISIBLE_DEVICES` (an error if that variable
  already names another card); `device` uses a device (the native module's `Device`)
  the caller opened and keeps. The session opens the card in slow dispatch, as a 1 x 1
  mesh through tt-metal's own API, with the program cache off.
- `channel` is the session's region of the host channel: channel offsets `[0, channel)`,
  a multiple of 64 KiB up to 1 GiB; `0` or `None` uses none. Reads and writes of DRAM
  tensors go through it ([below](#the-host-channel)).
- `tree` is the tt-metal tree for builds (default `TT_METAL_HOME`). `log(msg)` receives
  one line per step (launch, kernel started, runtime closed, read back).
- As a context manager it stops a loaded run at the exit: with `run.stop()` on a normal
  exit, through the X280 runtime (no EXIT) on an exception, then it closes the device
  it opened. `session.close()` does the same without `with`.
- The X280 runtime must be closed while the device is still open: a process that ends
  with it open, or closes the device first, can leave the card needing a reset. So the
  session also closes itself when the process exits without closing it (`atexit`) and
  on SIGTERM (a handler is installed if the process has none; it closes the runtime,
  then exits with status 143 through the `with` blocks). A clean-up that raises leaves
  the run loaded and the device open, so the next of these paths tries again; each try
  has a timeout (5 s in the runtime). SIGKILL cannot be caught: the next open ends what it left
  running ([recovery](../guides/recovery.md#when-a-card-reset-is-still-the-only-way)).
  With `device=`, close the session before the device.
- What an abort (an exception inside `with`, `session.close()` of a loaded run, the
  exit hooks) does: it writes the stop flag into every core and waits up to 2 s for
  the grid, then asks the X280 runtime to stop the dispatcher, which finishes
  whatever is in flight (5 s timeout); `run.result()` then holds its result block, with
  `abandoned` the commands left without their `KM_EVENT_DONE`. The card needs no reset
  after it. An exception in the kernel needs none either: the kernel finishes on its
  own and the run raises `KernelFailed` with error `trap`, naming the X280 core,
  `mcause`, `mepc` and `mtval`. After an abort or a kernel failure the session log
  also holds the first 512 bytes of the kernel's state as DRAM holds them
  (`kernel state +0x...` lines). A reset is still needed when the kernel's core 0 has
  stopped running its loop (a `WaitTimeout` says so): the runtime cannot restore
  cluster 0, and `KernelFailed` carries the runtime's error message for each core.
- `grid_timeout`: the timeout, in seconds, of every wait for the grid's kernels. When
  it passes, the host writes the stop flag into every core, link cores too, and waits
  2 s more. Kernels that return then make the stop raise `KernelFailed`, which names the
  cores that gave up at the flag and where, and the card needs nothing. Else
  `km.GridTimeout` is raised and the session does not close the device: the
  runtime closes it at the process's exit, waits for the cores up to
  `TT_METAL_OPERATION_TIMEOUT_SECONDS`, leaves those that did not end as they are, then
  holds their RISC CPUs in reset; the next open resets them again. A thread that is only
  stuck is recovered by that open; on Wormhole a core has, rarely, been left with its
  compute unit not ready (its `INSTRN_BUF_STATUS` not 0x77: a compute kernel there never
  finishes), which that open does not see. The Tensix dispatcher reads that word of each
  core at its start and of a core after its reset of it: the open raises `km.StartError`,
  a given-up command's error names it, "core N's compute unit is not ready (status
  0x11: the instruction FIFOs of threads 1, 2 are full); on Wormhole no reset by
  software clears this; the card needs a reset". The stop after that error does not wait
  for the grid: the core's kernels cannot end, the session leaves the device open and
  the process's exit waits for them.
  The variable is read once, at the process's first device open, and is the timeout of
  every wait the runtime makes for the cores in that process, not only the exit's; unset,
  it means no timeout, and only then would the close wait without one. A session that
  opens the device therefore sets it to 30 s when it is unset (with a log line) and
  keeps a value of the user's.
- `kernel_bytes` is how much of each core's L1 holds the program's kernels (the
  runtime's kernel config buffer: the five threads' text, their arguments and the
  buffer configs), a multiple of 64 from 64 to 1,531,712; None opens at the runtime's
  70,656 bytes and follows the kernels ([the kernel buffer](#the-kernel-buffer)). Every
  byte added is taken from the L1 left for circular buffers and
  L1 tensors (1,461,120 bytes by default; 1,400,704 with 128 KiB of kernels): the
  session opens the device with the runtime's `worker_l1_size` that gives it, so it is
  set only when the session opens the device. `session.l1()` returns `(kernel buffer,
  L1 left)` of the open device, from the runtime's layout.
  A core's whole L1 and the address where the kernel buffer starts in it are the
  chip's (`komorebi.device.chips`: 1,572,864 and 41,088 bytes on a Blackhole chip,
  1,499,136 and 35,168 on a Wormhole chip, where the runtime's own buffer leaves
  1,393,312 bytes); `session.l1_bytes` gives it, and the open refuses a device whose
  memory map is not its chip's. `sizes.kernel_buffer_max(arch)` is the largest buffer.
- `slow_code` lets a load place code at or above 1 MB of L1. A core's code (the
  kernels, then the overlay slots as the run's first circular buffer) sits at the
  bottom of L1 and its circular buffers above it, because a taken branch to code at or
  above 0x100000 costs about 4 cycles more; a load whose slots would end there raises
  `km.SlowCodeError` unless `slow_code=True`.

`session.load(program, depth=None, trace=0, deadline=1.0, wait=2.0, idle=0.0,
kernel_idle=0.0, start=10.0, host_depth=64, event_depth=128, batch=64, settle_microseconds=1.0,
image=None, thread="card", island=None, link=None, tensors=0, recover=True,
reserve=262144, buffers=None)` returns a `Run`:

1. finds or builds the dispatcher image and the native module (see below), and
   checks that the image is there and X280 cluster 0 is idle (else `km.StartError`);
2. opens the X280 runtime and lays out the kernel's memory;
3. launches the three kernels on every core. Kernels compile here, before any X280
   image exists, so a compile error raises `km.ProgramError` and leaves nothing
   running;
4. starts the dispatcher and waits (with `start` seconds as its timeout) for every column of
   the grid to report READY; otherwise `km.StartError`, which carries the kernel's
   result block;
5. with `recover`, hands the dispatcher every core's reset list (`run.keep_resets()`,
   below).

From the launch on, every failure path reads the grid back. When the dispatcher
is not there to stop the grid (it never started, or it ended before it could reach the
cores), the host writes the stop flag into every core's control block itself, through
the device API, and then waits for the grid within `grid_timeout`.

| Argument | Meaning |
|---|---|
| `trace` | sequence numbers traced per core (0: no trace); 16 bytes of L1 each |
| `deadline` | seconds a command may take from submit to its group's completion, waiting behind earlier commands included; in an ordered run from when it is the oldest in flight |
| `wait`, `idle` | the cores' timeout on a wait for another core, and on a wait for the next command (the longest the host may stay silent); `idle` 0, the default, is no limit |
| `kernel_idle` | the dispatcher's own idle timeout; 0 turns it off |
| `host_depth`, `event_depth` | the command ring in the X280's memory and the event ring in host memory; powers of two, at most 64 and 128 |
| `batch` | commands stored per batch: every line, then one fence |
| `settle_microseconds` | the host's pause between a fence and its next store into the card |
| `thread` | for a program with an X280 thread: `"card"` builds and starts it after READY, `"host"` runs its `host_fallback` instead |
| `recover` | hand the dispatcher every core's reset list at load, so that a give-up resets and loads again each core that did not leave the command (default True). It costs the load about 4 ms and 68,864 bytes of the upload region for the map/collect example (the list grows with the kernels and their arguments). One list a group of cores with the same kernels (several programs: each core the list of its program); on islands each island's own, link cores left out. Not done for program switches, nor for a program with semaphores: `run.recovery_refused` says why |
| `buffers` | a run loaded with a dict: bytes of its switch area for the buffers of classes added live (`run.addon(program)`), from the runtime's buffers; None (the default) takes what the L1 table leaves free less 64 KiB, 0 the largest program's layout |
| `reserve` | bytes of room for code added to the live run (`Run.add`), after the overlays' parts in their DRAM tensor (each part is stored in every bank; default 256 KiB). 0 reserves none, and a load over islands reserves none ([code added to a live run](overlays.md#code-added-to-a-live-run)) |
| `island` | `(graph, i)`: this card is island `i` of a `komorebi.islands.graph.Graph` whose island `i` has every core a rank in core order. Every core's island area holds island `i`'s header and table, the dispatcher gets `i`'s first rank and count (`kmd_args.island`), and the run's groups are flat ranks of the whole graph (`Run.ranks`); a group's part on this card runs ([islands](runtime.md#islands)) |
| `link`, `tensors` | an island's own: its `LinkPlan` (the link core and link area its commands across ride; needs `island`) and the L1 address of the tensor table its cores hold. The island sessions pass them; a program on one card never does |

Event room. The dispatcher takes a command that ends in an event only while the
unread events, one per busy slot and one more fit the event ring; it counts as read
what the host last wrote into its read-count line. The host keeps a tighter rule: it
stores a command only while the events it has not read plus the commands it stored
without an event fit the event ring. It writes its read count with every batch, and
while it waits whenever the kernel could be holding a command for it, so the kernel
waits for room only while that count is on its way.

Exclusive commands. The host stores a command with `KM_FLAG_EXCLUSIVE` like any other; the
dispatcher holds it at the head of its command ring while a busy command's group
shares a core with it, and submits it once that command's leader has acknowledged. Host
commands behind a held one wait with it, whatever their groups. A command reported
done has its writes in DRAM (each core's writer waits for their acknowledgements before
it reports), so an exclusive command reads what the commands before it wrote. A command
that is not exclusive has no such order: on a core its reads may start while the command
before still writes, the same group or not, and `submit` and
`submit_many` warn (`km.CommandOrderWarning`) when a class's handler, not exclusive,
reads a tensor that a command on overlapping cores without its event yet writes
([hazards](hazards.md#two-commands-on-overlapping-groups-that-must-run-in-order)).
Its deadline counts from
the kernel's submit, not from the store. So back-to-back exclusive commands on one group
are the kernel's boundary apart, while one submitted after idle still pays the host's store
reaching the X280 (a round trip of about 14 us). Measured on 2026-11-13, one p150a, X280
at 1,000 MHz, host load 3 to 9, before (the host held each exclusive command until it
had read the event of the overlapping one) and after, alternating in one session:

| Commands back to back, exclusive | Before (us) | After (us) |
|---|---|---|
| NOP on 120 cores, period | 16.25, 16.26 | 2.27, 2.27 |
| NOP on 12 cores, period | 4.28, 16.21 | 2.28, 2.28 |
| NOP on 1 core, period | 15.95, 15.96 | 1.90, 1.91 |
| `examples/03_broadcast`, 120 cores, per job | 61.1, 60.4 | 47.9, 46.9 |

The period is the first core's take of one command to that of the next (the cores'
trace, median of 99, after 10 commands of warm-up). The broadcast row is
`broadcast.py --rect 0,0,12,10 --blocks 16 --pages 4 --window 2 --jobs 40 --no-check`
(host time per job). The 4.28 is a run in which the host's stores reached the X280 fast,
a state seen now and then.

Cores' NoC coordinates. `session.nocs()` returns a `layout.Nocs` for the open device,
before any load: `grid`; by core `(x, y)` the translated NoC address `noc_xy` (the one
the dispatcher's core table holds) and the NoC0 coordinates `noc0`; `words`, the
translated addresses as `x | y << 16` in core order; and the grid's `panels`. These are
what `layout.broadcast_args` and program arguments that name other cores take.

### Tensors

A program's inputs and outputs are tensors the session puts on the card:

| Call | Returns |
|---|---|
| `session.tensor(data, dtype, layout="row", shard_grid=None, transposed_tiles=False, page_tiles=1)` | a `Tensor` holding `data` (anything `np.asarray` takes) as `dtype` (`"bfloat16"`, `"float32"`, `"float16"`, `"int32"`, `"uint32"`, `"uint16"`, `"uint8"`, or a block format of [tile formats](formats.md) in `"tile"`), written before it returns. `transposed_tiles=True`: each tile stored transposed, the weight of a turned product ([placement](formats.md#placement)). `layout="row"`: a page a row (the last dimension), interleaved over the DRAM banks; `"tile"`: a page a 32 x 32 tile of four 16 x 16 faces, the last two dimensions zero-padded to multiples of 32 (the tensor's `shape` is the padded one, `logical` the one given, `padding` "clean"; `read()` returns the padded array; a reduction or product along a padded axis that the padding could enter is refused, [tile](tile.md#padding)). `shard_grid=(x, y)`: rows `[cores, words]`, one in the L1 of each core of the grid at one address. `page_tiles=k` (a tile layout in DRAM): a page holds k tiles that follow each other along the last dimension, so page p is tiles p x k to p x k + k - 1 in row-major tile order, in bank p % banks; the bytes are those of k = 1 in the same order. The last dimension is a whole number of pages (k tiles), and a page is at most one NoC packet, 16,384 B (k at most 8 in bfloat16, 15 in bfp8_b, 28 in bfp4_b): a class reads such a tensor's tiles one NoC read a page ([classes](classes.md#tensors-in-pages-of-several-tiles)). Proven on the card on one island and on two; on islands a split hint counts the tensor's pages ([islands](islands.md)) |
| `session.empty(shape, dtype, layout="row", shard_grid=None, page_tiles=1)` | the same, not written (a shape not in whole tiles: its `padding` "dirty" until a handler writes it, [tile](tile.md#padding)) |
| `session.grid` | the Tensix grid `(x, y)` of the open device |
| `session.dram_banks` | the DRAM banks of the open device: page p of a DRAM tensor lies in bank p % banks |

A DRAM tensor that does not fit what is left of the card's DRAM raises `km.KomorebiError`
before tt-metal's allocator is asked, naming the tensor, its bytes, the bytes it takes
in each bank against a bank's largest free block, and the most pages of its size that fit.

A session over several cards (`km.Session(cards=[...])`) takes, in `tensor` and
`empty`, a hint for where a tensor's pages live, in the kernel's words: `split=d` and
`group=(first, ranks)` (the group's ranks partition dimension `d` as `km::partition`
does, each rank's part on its island; default every rank), `like=other` (as `other`
is placed) or `copy=True` (on every island); no hint is `split=0` over every rank.
`tensor.address` is then the tensor's reference word, which a kernel hands to
Komorebi's page calls; on one card it is the bank address
([islands](islands.md#tensors)). A hint whose part does not fit an island's DRAM
raises `km.KomorebiError` before anything is written, naming the island, the pages
and shape asked and the most pages of that kind its DRAM takes now. Writes and reads
go through each island's own host channel at once, one host thread an island;
`km.Session(cards=[0, 1], host_reaches=[0])` (a test) carries every part through
island 0's channel, island 1's crossing by the page path, inside a loaded run.

`session.device.mesh_capsule()` hands the device to a native module that takes it: a
capsule named `komorebi.mesh_device` holding a `std::shared_ptr<MeshDevice>`.

A native library that runs its own queue on an X280 needs less, and no tt-metal to build
against. `session.device` (an island's: `session.island(i).device`) offers it:

| Call | Gives |
|---|---|
| `window(x, y, address, bytes)` | a write-combined window of this process onto `bytes` at `address` of the tile at NoC (x, y): `write(offset, words)` of a uint32 array, `read(offset, count)`, and `port()`, a function and its first argument as two numbers; `komorebi/host/km_window.h` has the function's type, `KmWindowWrite` |
| `map_host(address, bytes)` | memory of this process mapped for the card: its `noc_address`. Without an IOMMU one page at a time |
| `host_noc()` | `(x, y, address)`: the PCIe tile, and the NoC address there of the host channel's first byte |

The two objects have `close()`, to be called before the session closes.

A `Tensor` has `address` (its address in every bank, or in every core's L1),
`shape` (on the card, padded), `dtype`, `layout`, `page_bytes`, `aligned_page_bytes`,
`pages`, `transposed_tiles`, `page_tiles`, `in_dram` (False for a tensor in L1, made with
`shard_grid`); `accessor_args()` (the compile-time arguments of a `TensorAccessor` over it,
for `Program(compile_args=...)`); `tensor_args()` (those: what a
kernel's `km::Tensor` reads, for the page calls of
[Islands](islands.md#a-kernels-page-reads-and-writes)); `write(data)`; `read()` (the whole tensor as a numpy
array, bfloat16 as float32) and `read_bytes()`; `free()`. Its `write` and `read` wait
for the cores of a launched program to return, which the persistent grid does only at
the stop: before `load` and after `run.stop()` they are the plain way. While a run of
its session is loaded, `read()` and `read_bytes()` raise `km.KomorebiError` at once,
naming `session.read` (below) as the live read, and `write()` likewise, naming
`session.write`; in a prebuild's mock run too, so a script that reads or writes so
stops off the card. bfloat16 values
are rounded to nearest, ties to even, and the block formats encoded as tt-metal's host
encode does, which is not the card's packer ([tile formats](formats.md)); `komorebi.formats`
has the conversions (`bf16_bits`, `bf16_values`, `tilize`, `untilize`, `to_bytes`,
`from_bytes`, `bfp_encode`, `bfp_decode`, `transposed_tiles`) on their own.

Reading tensors while a run is loaded. `session.read(*tensors)` returns the raw pages
of tensors in DRAM or L1 (`[pages, page_bytes]` uint8 each; an L1 tensor's page is
one core's row) and
`session.read_bf16(*tensors)` bfloat16 tile tensors as float32 arrays. Page p of such a
tensor lies in DRAM bank p % banks, so the native module reads each bank's pages in one
go, after one DRAM barrier for all the tensors of the call. These reads do not wait for
the cores to be idle, so they work while a run is loaded; read then only what no kernel
writes any more (an output whose command's event has arrived). An L1 tensor is read
this way only through the host channel (next section); without it `session.read` reads
it whole through the device API, which waits for the cores, so not while a run is
loaded (`km.ChannelError`).

A part of one tensor is read the same way:

| Call | Returns |
|---|---|
| `session.read(tensor, first=0, pages=None, out=None)` | `[pages]`: pages `first` .. `first + pages - 1` as one `[pages, page_bytes]` uint8 array (`pages=None`: to the end), or into `out`, rows of that shape, which it returns; a range outside the tensor raises `km.KomorebiError` naming its page count |
| `session.read_chunks(tensor, chunk_bytes=2 << 20)` | a generator of `(first, pages)` over the whole tensor, each chunk at most `chunk_bytes` |
| `session.write(tensor, pages, first=0)` | writes `pages` (`[n, page_bytes]` uint8, as `read` returns them; another dtype is refused by name, never cast, `x.view(np.uint8)` gives its bytes) into pages `first` .. `first + n - 1` of a tensor in DRAM or L1, also while a run is loaded; without the host channel only a whole tensor, before a load (else `km.ChannelError`) |
| `session.read_tiles_bf16(tensor, first, pages)` | tiles `first` .. `first + pages - 1` of a bfloat16 tile tensor (one tile a page, row-major tile order) as float32 `[pages, 32, 32]`, a tensor made with `transposed_tiles=True` turned back as `read_bf16` and `tensor.read()` give it |

Through the device API, reading back is slow: about 2 MB per second (a 20 MiB frame in
10.1 s). With the host channel the cores move the pages instead, at the link's speed;
the next section says when. Without it, read a large tensor with `read_chunks` and log a
line per chunk (a job watcher that kills on silence cannot tell a long read from a
hang), and check a large result by sample, from `read` or `read_tiles_bf16`.

### The host channel

When a card opens, the driver maps 1 GiB of pinned host memory that the cores reach
through the PCIe tile. The session finds the mapping in `/proc/self/maps`, keeps the
region `[0, channel)` of it and zeroes the region's last 64 KiB: one 64-byte sequence
word a core. The rest holds data. Each transfer moves pages between a tensor and the
region. For an interleaved DRAM tensor up to 16 cores take a contiguous share each and
move it through two chunks of L1 (16 KiB each, or a page each when pages are larger).
For a tensor in L1 each core that holds a page moves it between its own L1 and the
region in one write or read: no DRAM, no chunks. Every move uses tt-metal's PCIe-aware
calls (set, the writes or reads, the flush, clear); then the core writes its sequence
word (a fresh nonce, its bytes, its rank). The host copies out only after every word
arrived. A caller that sends such commands itself keeps its own words and data apart from
the session's with `session.keep_channel(own)`: the session's transfers then use the
region's first `own` bytes alone, sequence words included, and `session.channel[own:]` is
the caller's; the commands' region word stays the whole region. On islands it is each
island's, of `session.island(i).channel`. A transfer larger than the region's data goes in rounds, one transfer at a
time.

| The session | A read (`read`, `read_chunks`) or a write (`write`, `tensor`) goes |
|---|---|
| a run is loaded and its cores live | through the run: a command with a reserved handler to cores that hold one program, served by the runtime's service overlay ([overlays](overlays.md#transfers-to-and-from-the-host)); its cost on the host is about 0.2 ms. An L1 tensor takes one command for each run of its cores that are consecutive in core order and hold one program (one for a tensor as wide as the grid, one a row for a narrower one); if one of its cores holds no program it goes through the device API |
| no run, 80 KiB or more | through a one-shot transfer kernel: on row 0 for a DRAM tensor, on the cores that hold the pages for an L1 tensor; its launch costs about 30 ms, as the device API's read of some 76 KiB does |
| no run and less than 80 KiB, no channel | through the device API, as before |

A page over 16 KiB is its own chunk, so it goes through the channel too, in a launch
when the launch's buffer fits a core's L1 below the session's own L1 buffers (two
pages, the 64 B word slot, a 64 B line that aligns it, and the launch's 64 B report:
on a p150a with no L1 tensor, pages of up to 730,432 B), and in a run when the run's
transfer buffer holds one. The launch's buffer is one page of tt-metal's (which counts
a buffer's pages in 16 bits), so its size alone bounds it. Without a run, a page range
of a tensor whose pages do not fit that buffer is refused with both sizes
(`km.ChannelError`); the whole tensor goes through the device API.
A load reserves that buffer: two chunks of the largest page among the DRAM tensors the
session has made, when those take at most half of what a core has left after its
buffers (a run with overlays, or whose groups switch program, keeps 16 KiB chunks). A
session whose L1 is scarce sets `session.transfer_chunk` before the load, to fewer bytes
(a multiple of 64): on a p150a chunks of 4 KiB moved 4 KiB to 128 MiB of 2 and 4 KiB pages
as fast as chunks of 16 KiB, with 16 cores. Its threads have no `kmx_fetch` and
`kmx_store`, whose chunks are 16 KiB (`KMX_BAD`), and a load over islands whose link
cores have no L1 left for chunks of their own is refused: they would pass pages through
this buffer. A
tensor with larger pages made after the load, or a page too large for the L1 or for
the region's data, is read through the device API.
A write while a run is loaded of a DRAM page wider than the run's chunk goes in
pieces: the page is cut into the fewest equal pieces of whole 64 B within the chunk,
each written at its byte offset of the same bank bytes (a view of the tensor whose
pages are the pieces: piece j of page p is its page 8 x (p // 8 x pieces + j) + p % 8),
so nothing the cores read changes. A page that cuts into no such pieces is refused
with its size and the chunk (`km.ChannelError`).

What still goes through the device API, and why: a read of less than 80 KiB without
a run, because a launch costs more than the device API's read; and an L1 tensor in a
run where one of its cores holds no program, because no core would serve its page.

An L1 tensor's pages may be any whole 16 B; in the region each starts on a 64 B line,
because a read over PCIe keeps the low 6 bits of its address.

Every offset is checked twice before anything moves: on the host (`km.ChannelError`)
and in the kernel, against the region and the core's L1; an L1 tensor's page must also
lie above the firmware's part of L1 and apart from the core's word slot (that floor is
the kernel's check alone). A core that refuses writes nothing. Card 1, a p150a at x8 16 GT/s, host seconds of a whole tensor (median of
three, every byte compared; `experiments/host/host_push/framework.py`):

| | 20 MiB frame read | 94 MB tensor read | 20 MiB write | 94 MB write |
|---|---|---|---|---|
| device API | 10.1 | 43.3 | 0.080 | 0.207 |
| channel, no run | 0.030 | 0.050 | 0.047 | 0.041 |
| channel, in a run | 0.0067 | 0.023 | 0.0055 | 0.026 |

An L1 tensor of 128 KiB a core on all 120 cores (15 MiB), card 1, AICLK 1350 MHz, host
load 4, one measurement each, every byte compared (`experiments/host/host_push/l1_tensor.py`):
inside a run written in 2.8 ms and read in 5.1 ms (5.5 and 3.1 GB/s for the host; 1.09
and 1.05 ms on the cores, 14.4 and 15.0 GB/s); without a run read in 0.11 s, the
launch's cost. The device API reads at about 2 MB per second (above).

A program that moves pages itself, as an entry of its own command list (an X280
thread's closed list), takes the same transfer from
`session.channel_transfer(tensor, push)` while a run is loaded: a `ChannelTransfer` of
the whole DRAM tensor, a PULL into it or (`push=True`) a PUSH out of it. It holds a
slot of the region of its own (its pages and its ranks' sequence words), so several
live at once; `close()` gives the slot back, and the next load gives every slot back.

| Member | What it is |
|---|---|
| `entry` | the command words, `Entry(handler, group, args, field)`: those the session's own write or read sends, with the transfer's nonce word |
| `data` | `[pages, page_bytes]` uint8, the tensor's pages in the region: filled before a PULL is issued, read after a PUSH arrived |
| `arm(key=None)` | before each issue: clears the sequence words and steps the transfer's key (or takes `key`), which the list's runner XORs into the nonce word (`KM_TRANSFER_NONCE`); returns the key |
| `wait(timeout, spin=None)` | whether every rank's sequence word of the armed issue arrived within `timeout` s, looked at as a session transfer's are (`spin`, the time without a pause; None: the session's) |
| `words` | `[ranks, 16]` uint32, each rank's sequence word and its start and end clocks |

It refuses (`km.ChannelError`) a session without a channel, no loaded run or a run
without a transfer buffer, a tensor in L1, a region with no room left for its pages or
its words, and what the kernel's bounds refuse. On islands each island has its own
channel: `session.island(i).channel_transfer(tensor.parts[i], push)`; the island
session refuses the call by name. A session's own read or write uses the region from
its start, so a `data` filled before one is filled again after it. The nn project
issues one submission a call this way: its executor's closed list starts with x's PULL
and ends with y's PUSH, and the host fills x's `data`, arms y, submits RUN with the
key, waits on y and reads y's `data`
([projects/nn](../../projects/nn/README.md#one-submission-a-call)).

The session takes the channel's address from the driver's own record of the card's
host memory and checks it against the process's mappings: 1 GiB, read-write. Without an
IOMMU it is a hugepage file, named `tenstorrent` for card 0 and `device_<n>_tenstorrent`
for card n. Where an IOMMU translates the card's addresses (Linux without `iommu=pt`),
the driver pins 1 GiB of the process's own memory instead, in a hugepage if one is free,
and a card reaches no other host memory. The channel
falls back (reads through the device API, logged once at the open) when the driver did
not map one. A session given a device with `device=` maps the channel
at its first transfer; it did not see the open, so it cannot read the driver's
warning, and a transfer whose sequence words do not arrive raises `km.ChannelError`
within its timeout. If the open logged the driver's warning that the channel's NoC address
does not match, the cores' writes would not land in this process's mapping. The
session then closes the device and raises `km.ChannelError`; `channel=0` opens without
it. The hugepage file keeps its bytes between processes, so the words are zeroed at
every open and each transfer checks them against a fresh nonce. `session.transfer_cycles` is the last
transfer's span on the cores, in cycles, from the first rank's start to the last rank's
end (read from the ranks' words; an L1 tensor's commands summed; the last round's of a
transfer in rounds; None before the first, and a transfer through the device API leaves
it as it was). A transfer's wait looks at the words without a pause for
`komorebi.session.parts.transfer.WORDS_SPIN_S` (300 us), then every 200 us.

`run.thread.read(name)` reads only the region's pages of the thread's bank (over
4 MB, in 2 MB chunks with a log line each): a 1 MB region in 0.48 s, 5 MB in 3.8 s
(`experiments/x280/x280_threads/region_read.py`, host load about 4). The load still writes
the regions' whole tensor, 8 MB per MB of regions.

## `Run`

A run over islands (two cards, a split card) takes these calls with the same names,
keywords and defaults, a ticket for a handle; the few it refuses by name, and what to
call instead, are listed under [islands](islands.md#what-is-the-same).

| Call | What it does |
|---|---|
| `submit(handler, group=None, args=(), exclusive=False, result=False, queued=False, cluster=None, block=None)` | queues one command and returns its handle (1, 2, ...). `handler` is a name or a number (`0` is NOP) of the run's first program, or a `km.Handler` of any of its programs; `group` is `(first, count)`, default every core; `args` up to ten 32-bit words. Groups and handlers are checked here. With `exclusive` (`KM_FLAG_EXCLUSIVE`), the dispatcher submits the command only once every queued command sent before it has left the kernel's job queue and no command in flight has a group that overlaps it; the host stores it as soon as the ring has room, like any other command (below, "Exclusive commands"). With `result` (`KM_FLAG_RESULT`), its done event carries the group leader's 32-bit result word. With `queued` (`KM_FLAG_QUEUE`), `group` is a count: the kernel gives the command the lowest first core whose group overlaps no busy one, and waits until there is one (nothing is rejected for a full grid); `group(handle)` is then `(None, count)` until its done event names the first core (8 bits: at most 256 cores; `KM_CORES_MAX` is 128). The kernel's job queue holds 64 commands waiting for room; one more is rejected (`CommandRejected`, reason 9), so with at most 64 queued commands unfinished none is rejected. Queued commands share the program's `depth` completion slots with every other command: at most `depth` (64 at most) run at once over the whole grid. A queued command cannot be exclusive. With `cluster` (1 to 3) the command goes to that work cluster's X280 thread instead of a group: `handler` is a name among the thread's `handlers` or a number, and `group`, `exclusive` and `queued` are refused (`ValueError`, as are a cluster outside 1 to 3 and one without a thread). Its event is a group's; a full thread rejects it (`CommandRejected`, reason 14, `thread`), and a timeout is returned as its event without ending the run ([commands to a thread](threads.md#commands-to-a-thread)). With `block` (below, "A command's block"), the command carries up to 1,024 bytes more than its arguments |
| `load(program, group)` | a run loaded with a dict: the cores of `group` hold `program` from this command on (its overlay entry and its buffers, set up again); returns the handle ([a group switches program](#a-group-switches-program)). `ProgramError` in a run that cannot switch |
| `add(name, parts, handler=False, number=None, defines=None, timeout=10.0)` | builds overlay `name` from `parts` (as `Program.overlay` takes them) against the loaded kernels, writes it into the room the load reserved and gives every core its table entry by a command; returns its number. With `handler`, it is also the body of handler `number`, submitted as any handler. `run.added` is `{name: Added}`. `km.ProgramError` (`added.AddError`) when it is refused, with nothing written ([code added to a live run](overlays.md#code-added-to-a-live-run)) |
| `submit_many(handler, firsts, counts, args=None, exclusive=False)` | queues n commands at once and returns their handles as a `range`. `handler`, `firsts` and `counts` are one value or n each; `args` is an `[n, m]` integer matrix (m at most 10) or None. Checked as `submit` checks, all before any is queued |
| `run_hostfed(graph, bindings=None, timeout=10.0)` | runs a [graph](../graphs.md) host-fed: its executor on the host, its commands through this run; returns `HostfedResult(status, error, registers, runs, commands, events)` |
| `wait(handles, timeout=10.0)` | stores queued commands up to the handles in batches, reads events until each handle has one; returns the `Event` (or a list) and forgets those handles. The stores and the event reads run in the native module with the GIL released |
| `wait_any(handles, timeout=10.0)` | stores what is queued and waits until one of the handles has its event; returns that `Event` (the lowest handle if several arrived) and forgets only that handle. Raises as `wait` does |
| `drain(timeout=10.0)` | the same for everything submitted; returns how many events it waited for. A rejected or given-up command does not raise here: `drain_given_up` is how many of those events were given up (an island run's: every island's parts), so 0 is the check that every result was written |
| `event(handle)` | `Event(handle, kind, auxiliary, ticks, result)` or None; `kind` is `done`, `timeout`, `pong` or `rejected`; `auxiliary` is the first core of the group that ran the command (done; for a queued command, the one the kernel chose), the slot (timeout) or the reason (rejected): the low 8 bits of the event's auxiliary, whose next 16 bits, the low bits of the command's sequence number, `sequence(handle)` reads (layout: the kernel README, "Sources"); `ticks` is submit to completion in the X280's 50 MHz timer, `microseconds` the same in microseconds; for a command submitted with `result=True`, `result` is the leader's word (the kernel sends it in place of the time, so `ticks` and `microseconds` then hold it too), else None |
| `sequence(handle)`, `group(handle)` | the sequence number the kernel gave the command (the trace's index), from its done or timeout event (None before it, and for a rejected command); its group, whose first core for a queued command comes from its done event (None before it) |
| `inspect(group=None, timeout=10.0)` | while the run goes on: the dispatcher reads each core of `group` (default every core), one core per pass of its loop, and the call returns a list with a dict per core ([inspecting a run](#inspecting-a-run)). It is the kernel's own command: it takes no slot and no sequence number |
| `keep_resets(exclude=(), timeout=10.0)` | hands the dispatcher every core's reset list (what `load(recover=True)` does): firmware, its tables, the cores' kernels and arguments and the overlay area as the load wrote it (its slots empty again, the entries of `addon` included), held at the start of the upload region for the run. Called again, its lists replace the ones kept (`addon` does that). `exclude`: cores that get none (an island's link cores). Returns True and sets `recovery` (`offset`, `bytes`, `lists`, `cores`, `seconds`), or False and sets `recovery_refused` (semaphores, no room, cores of one list with different overlay areas) |
| `reset_core(core, timeout=10.0)` | resets core `core` and loads its kernels again while the other cores run theirs: by the dispatcher from the kept list (1.6 ms on the X280), else by the host (about 65 ms). Returns `{core, by, seconds, x280_seconds}`; `KomorebiError` if the core did not come back. Commands in the core's ring are lost: use it on a core with no command in flight, or one stuck in one |
| `recoveries`, `given_up(handle)` | every give-up whose cores the dispatcher reset, as `{handle, cores, text}`, `text` being the `CommandTimeout`'s (it ends `recovered (reset and loaded again): cores [...]` and says that the gave-up words it names were read at the deadline, before the reset: a reset core's give-ups are kept there and in `given_up(handle)`, not in `run.state()` after the stop); `given_up(handle)` is the `CommandTimeout` of a given-up command whose event is still held (read with `event()` after `drain()`); `dispatcher_given_up()` is the dispatcher's own count of the host's commands it gave up, read from its memory through the runtime (no command; on islands `run.island(i).dispatcher_given_up()`) |
| `stalls` | the watch's events on the dispatcher's own loop: `{stage, req, ticks}`, stage `stalled`, `back` or `lost` ([the watch](../concepts/dispatch.md#the-watch)) |
| `forget(handles)` | releases what the run keeps for handles whose events arrived; for callers that read events with `event()` after `drain()`. A traced run keeps groups and sequences for the trace |
| `stop(timeout=10.0)` | `timeout` is one deadline for its own waits: cancels every engine still running (or `unknown`) and waits for their ends, drains, sends EXIT to every core and waits for it, sends the kernel STOP, waits for its result, closes the X280 runtime, waits for every core's kernels to return, then reads the state words and the trace. Returns the result block; raises `KernelFailed` unless the result is ready, cluster 0 restored, the state DONE and the error 0. When `timeout` runs out, in whichever step, it raises one `StopTimeout` that names the stop's `timeout`, the step, what was still pending and the time spent; each step makes one attempt even with no time left. Any error on the way still closes the runtime first. The X280 runtime's cleanups are outside the deadline, up to 5 s each: the finish's, and in the close each cluster's abort (up to four), so a runtime that does not answer adds up to 25 s to `timeout` (the exit and SIGTERM hooks pay the same) |
| `thread_result(timeout=10.0)` | a program with an X280 thread: waits for it (or stops it), returns its `ThreadResult`, or raises `ThreadFailed` (the result in its `results`) when it did not return `done`; after `stop()`, `run.thread.read(name)` returns a region's bytes |
| `abort()` | the failure path: stops the grid from the host (with a timeout), then the kernel through the runtime, closes it, reads back; `result()` then has `abandoned`; raises `KernelFailed` if the runtime could not restore cluster 0, with the runtime's account of each core (phase, stage, trap cause and address) in its message and the session log |
| `result()`, `state()`, `state_words()`, `trace()` | after the stop: the kernel's result block (decoded), each core's state words as a dict (with `overlay_epoch`: the core's overlay epoch, which steps once for each overlay part the core starts to read and once for each switch of its table, None without an overlay area; `ports`: count and wanted count of every port slot, and `broadcasts`: each broadcast's VALID word, first give-up, blocks, wait cycles and DONE-BY words; a reader or writer that gave up waiting on a port or an emit names its `port`), the raw state words, the trace |

The result block's `error_name` is the dispatcher's `KMD_ERROR_*` name in lower case:
`none`; `args` (the argument block is not this run's or out of range); `window` (a
window did not read back as programmed); `align` (a control block address unaligned or
outside L1); `deadline` (a command's group missed its deadline); `start` (the hello or
a READY did not arrive in time); `idle` (no command and nothing in flight for
`kernel_idle` seconds); `stopped` (the runtime asked the kernel to stop); `stop_busy` (a STOP command
arrived with commands in flight); `engine` (the engine's X280 core did not stop in
time); `trap` (an exception on an X280 core, above); `ended` (every core that did not
report the stop's EXIT had ended by its own give-up, [islands](islands.md)).

### Inspecting a run

`run.inspect(group)` reads what each core of the group is doing while the run goes on.
The dispatcher reads each core's state words, its live words and the trace entries of
the latest four commands from the core's control block in L1. It reads nothing else.
The records go to a block in its local memory, and the host reads them back after the
`pong` event.

Each core's dict holds what `komorebi.session.state.core_state` gives (the gave-up words, the
counters). `komorebi.session.state.ROLES` names the five kernels in the live words'
order, `wrap(delta)` takes differences of the cores' 32-bit clock words modulo 2^32
(as int64). `live` has, per kernel (`reader`, `writer`, `unpack`, `math`, `pack`), the
runtime wait it is in (a where code's name, or None), the sequence and slot of the
command it runs, and the commands it has left; `given_up` is the core's count of
commands given up. `trace` holds the entries the trace has (empty without a trace).
`read` is True for a core that was read, and `reset` is a bool, True for a core the
dispatcher reset when a give-up ended. A core the dispatcher could not reach is
`{"core": i, "read": False, "reset": reset}`. `run.inspect_ticks` is how long the read
took, in its dispatcher's ticks (`run.tick_mhz` a microsecond: the X280's 50 MHz
timer). `komorebi.errors.describe_core(core)` gives one such
dict as one line of text (its index, its give-ups, its kernels' runtime waits), as a
`CommandTimeout` names its cores.

```python
handle = run.submit("hang", (0, 2))
cores = run.inspect((0, 4))
print([core["live"]["reader"]["where"] for core in cores])  # ['port', None, None, None]
```

An inspect does not stop the commands in flight; the dispatcher's loop takes one core
of it per pass. Only one runs at a time, and a host inspect sent meanwhile waits for
the one before it. The inspect at a command's deadline uses the same block: an inspect
that finds the block overwritten by one raises `KomorebiError`, and the call can be
made again.

When a program's command from the host misses its deadline, the dispatcher can give
it up and keep the run ([runtime](runtime.md#giving-up-one-command)). It reads the
group, tells its cores to leave the command, and sends `timeout` once none runs it.
`wait` then raises `CommandTimeout` with `given_up` True, and its `cores` are the group
as that read found them. The run goes on: the next command on those cores runs as
usual. A core still in the command 20 ms later (a loop that polls nothing) is reset and
loaded again by the dispatcher when the run holds the reset list (`recover`), and
`CommandTimeout.recovered` names it; without the list it ends the run, as does a
command the dispatcher does not give up (a thread's own, a dynamic run's).

### A command's block

`run.submit(..., block=data)` passes a command more than its ten words: `data` (bytes,
or any numpy array, taken as its bytes) of 1 to 1,024 bytes (`KM_BLOCK_BYTES`). The
host writes it, padded to whole 64-byte lines, at one address of every DRAM bank, puts
that address in `a7` and its length in `a8`, and keeps it until the command's event
(then frees it; `run.blocks_held` counts the blocks still held). `args` is then at most 7 words (`a0` to `a6`); `a9` is 0. A
handler reads it with `reader.block(command)` or `writer.block(command)`
([runtime](runtime.md#the-block)). A block goes to a group, not to an X280 thread
(`cluster`), and `submit_many` takes none; a thread gives its own commands a block from
its region ([threads](threads.md#the-block-of-a-command)).

The blocks written since the last store are fenced with one DRAM barrier before the
commands are stored, so a block costs the host its write and a share of that barrier.
`examples/01_mapcollect/block.py`, 64 weights (256 bytes) a command on 2, 12 and 120
cores:

| Commands | Host per command, block | without | Submit to acknowledgement, block | without |
|---|---|---|---|---|
| 200 submitted, then one wait | 167 to 213 µs | 7.4 µs | 6.6 to 6.8 µs | 1.9 to 2.4 µs |
| one at a time, each waited for | 1,981 to 2,970 µs | 134 to 151 µs | 2.7 to 3.0 µs | 1.8 to 2.0 µs |

Most of the host's time is the DRAM write (about 150 µs for the eight banks) and the
barrier (1.0 to 1.8 ms); the cores add about 1 µs per command. A block suits
commands whose words are many, not commands sent many thousands a second.

`run.submit_s` adds up the host's time in `submit` and `submit_many`; `run.wait_s` the
time in `wait` and `drain`, of which `run.native_s` was in the native loop.

`trace()` returns a `komorebi.session.state.Trace`: `command(handle)` gives each core's
wall-clock words (taken, outputs written, completion sent, ring passes);
`phases(handle)` gives microseconds after the first core took it; `lead(earlier, later)` is
how long before handle `a`'s completion a core of `b` took its command (positive: both
were in flight at once).

## Engines: uploads, `start`, events

The dispatcher runs [streams](../streams.md) and [graphs](../graphs.md) from an
upload in its upload region, with no host step between the start and the end event.
These `Run` calls write the upload, start it, and turn its events into values.

```python
from komorebi.engines.graph import Graph

step_handler, left_handler, right_handler, norm_handler = (
    program.handler(name) for name in ("step", "left", "right", "norm")
)
graph = Graph(deadline_microseconds=200_000, max_runs=50, req=6, keep=True)
state, iteration, limit = graph.bindings("state", "iteration", "limit")
error = graph.register()
step = graph.command(step_handler, group=(0, 60), args=[state, iteration])
left = graph.command(left_handler, group=(0, 30), args=[state], after=[step])
right = graph.command(right_handler, group=(30, 30), args=[state], after=[step])
norm = graph.command(
    norm_handler, group=(0, 60), args=[state, 60], after=[left, right], result=error
)
cpu = graph.cpu(after=[norm])
cpu.addi(iteration, iteration, 1)
cpu.lt(graph.again, error, limit)  # go round again while error < limit

upload = run.upload(graph)
first = {"state": x, "iteration": 0, "limit": 10**6}
event = run.wait_engine(run.start(upload, first), 10.0)
second = {"state": y, "iteration": 3, "limit": 10**7}
event = run.wait_engine(run.restart(6, second), 10.0)
iteration_end, error_end = event.registers  # registers 0 (its low 24 bits) and 1
run.release(upload)  # the kept graph is dropped, its lines are free again
```

This is the graph of `examples/06_graph` (the same handlers; `x` and `y` are the
addresses of two state tensors): a kept graph, run, then run again with other bindings
and no new upload.

| Call | What it does |
|---|---|
| `upload(stream_or_graph, kind=None)` | encodes a `Stream` or a `Graph` (its handlers settled against this run's programs, as `submit` settles them; or takes its encoded bytes, with `kind` `"stream"` or `"graph"`) and writes it into the upload region as whole lines, at the first free place; returns an `Upload` (`offset`, `bytes`, `kind`, `req`, `keep`, `state`). Several uploads live side by side. An upload that does not fit raises `ValueError` before anything is written. The host checks nothing else: a bad upload is the kernel's to reject, with its error event |
| `release(upload, timeout=10.0)` | frees an upload's lines. A running one is rejected; a kept graph is first dropped (`CANCEL`, then its cancelled event, both within `timeout`) |
| `start(upload, bindings=(), kept=None, timeout=10.0)` | sends `KM_HANDLER_RUN` and returns an `EngineHandle`. A graph takes `bindings`: a dict by name for a graph uploaded from a `Graph` (its constants are added, as `binding_values` does), or a list of up to 16 words; they go to one line of the region, freed at the end. `kept=True` or `False` rewrites the header's keep bit first; None leaves it. Another running or kept engine with the same `req` raises `ValueError`. When the kernel does not answer the RUN within `timeout` it raises `EngineTimeout` with the handle marked `unknown`: the engine may have started, and `cancel` (or `stop`) settles it |
| `restart(req, bindings=(), timeout=10.0)` | runs the kept graph with `req` again with new bindings (`KM_HANDLER_RUN`, `a2 = 2`). A graph uploaded and never started raises `ValueError` saying it has not run yet and naming `start`; no kept graph of that `req` that is not running raises `ValueError` too |
| `cancel(handle, timeout=10.0)` | sends `KM_HANDLER_CANCEL`; the engine then ends with its error event, reason `cancelled`. Nothing is sent for an engine that has ended. For an `unknown` handle it also learns the RUN's answer: raises `EngineRejected` if the RUN was rejected (it never ran); otherwise the engine runs or has ended as usual. `EngineTimeout` if the CANCEL is not answered |
| `wait_engine(handle, timeout=10.0)` | waits for the engine's end and returns its `EngineEvent`; raises `EngineError` for an error event, `EngineTimeout` when `timeout` passes (the engine may still run), `KernelFailed` if the kernel finished |
| `run_hostfed(graph, bindings=None, timeout=10.0)` | runs a graph or a stream on the host instead, its commands through the host ring: the same commands and registers as in the kernel ([graphs](../graphs.md#host-fed)); for a stream, the simulator's interpreter, `commands[i].node` the program counter of the `SUBMIT` or `ENQUEUE`, `runs` 1 |

`start`, `restart` and `cancel` send the command and a `PING` behind it and return
when the `PING` is answered: the kernel answers a `RUN` or `CANCEL` with an event only
when it rejects it, and that event comes first. A rejection raises `EngineRejected` (a
`CommandRejected`: `reason`, `reason_name`); the host does not retry.

An `EngineHandle` has `kind`, `req`, `upload`, `events` (every event so far) and `end`.
An `EngineEvent(handle, kind, value, registers, reason, reason_name, pc, node)` is one of:

| `kind` | From | Fields |
|---|---|---|
| `event` | a stream's `EVENT a` | `value`: register `a`, 32 bits |
| `round` | a graph's round ended and another starts | `value`: rounds done |
| `end` | `HALT`, or a graph's last node | a stream's `value`: the halt register, 32 bits; a graph's `registers`: register 0's low 24 bits, register 1 |
| `error` | any error | `reason`, `reason_name` (the `KM_STREAM_ERROR_*` name in lower case, read from the headers), the stream's `pc` or the graph's `node` (None when the error has no node) |

The engines' events carry the upload's `req`, not a command number: they go to their
handles, so `wait` and `wait_any` of the host's own commands see none of them, and
`wait_engine` none of the commands' events. The commands an engine submits are answered
to the engine, never to the host. While it
waits, `wait_engine` also writes the host's read count into the kernel, since an
engine's posts wait for event room.

The region is the one the kernel's ready block names: what is left of X280 cluster 0's
local memory after the kernel's layout (598,528 bytes on a p150a), 512 KiB for a
program with an X280 thread, whose rings lie after it. The host never writes into the range of a
running stream or graph, or of a kept graph. The kernel's EXIT waits until no engine
runs, so `stop` cancels the engines still running first.

The kernel numbers the commands of every source (the host, an engine, a work-cluster
thread) in one sequence. A command's done or timeout event carries the low 16 bits of its
number, and the host takes the rest from its previous command's: `sequence(handle)` and the
trace's `command(handle)` are exact while fewer than 32,768 commands of other sources are
submitted between two host commands. When the host sees a longer gap it raises
`KomorebiError` for that handle instead of giving another command's number; it cannot
tell a gap of 65,536 or more. A queued command's number may fall up to 2,048 behind the
host's order (the queue lets later jobs go first); a lag beyond that is read as a gap
and raises too.

## Errors

All derive from `km.KomorebiError`.

| Error | When | Facts it carries |
|---|---|---|
| `CardBusy` | `Session.open`: another live process holds the card (below) | `pid` of the holder |
| `CardNotReady` | `Session.open` and the open over several cards, before tt-metal's: the card's sysfs entry or device node is missing, its heartbeat did not advance in 0.3 s, or its firmware is too old (below) | `card`; `state`: what was read |
| `ChipsHidden` | the open over several cards: `TT_VISIBLE_DEVICES` hides chips of the machine and tt-metal cannot make one fabric mesh of the chips left ([hazard](hazards.md#a-galaxy-session-with-tt_visible_devices-set-to-some-of-its-chips)); tt-metal's failure chained | `hidden`, `visible`: the cards |
| `ProgramError` | a kernel did not compile or the launch failed | the build message |
| `L1BudgetError` | the buffers, control blocks and overlay slots do not fit a core's L1; a `ProgramError` | `table`: the L1 budget table of a core; `taken`: the bytes of its row "L1 held by the session" |
| `L1LayoutError` | programs that share cores declare one buffer index two ways; an `L1BudgetError` | `table` |
| `KernelSizeError` | the program's kernels do not fit the session's kernel buffer; a `ProgramError`, raised before anything is loaded | `sizes`: text per thread, total, buffer |
| `SlowCodeError` | the overlay slots, which sit just above the kernel buffer, would end above 1 MB of L1 (a kernel buffer near 1 MB); a `ProgramError`, raised before anything is launched. `Session(slow_code=True)` loads it anyway | `end`: the slots' end in L1 |
| `KernelInstructionError` | a kernel's ELF holds an instruction its core lacks ([below](#instructions-the-cores-lack)); a `ProgramError`, raised before anything is loaded | `findings`: thread, instruction, function, source line |
| `DispatcherStackError` | under the Tensix dispatcher, a RISC image of the dispatcher has no room left for its stack on the chip ([below](#a-kernels-stack)); a `ProgramError`, raised before anything is loaded | `margins`: each image's role, RISC, room, the firmware's frames and its deepest call chain |
| `StackError` | a kernel image (the reader, the writer or a compute TRISC) has no room left for its stack on the chip, counted exactly, as a lower bound, or with the overlay parts it calls as an upper bound ([below](#a-kernels-stack)); a `ProgramError`, raised before anything is loaded (an added class's part: before it is added) | `margins`: each image counted, with its deepest part (`part`) |
| `StartError` | the image is missing, an X280 cluster the load starts is not idle (the message names the live process that holds the card, or says that an earlier process left the dispatcher running, with the reset), a base handed to the kernels (control block, X280 local memory, its upload region) is not a multiple of 16 bytes, the dispatcher did not report READY, or under the Tensix dispatcher a Wormhole core's compute unit is not ready ([`Session`](#session): the text names the core and its status) | `result` (the kernel's result block, when it ran) |
| `WaitTimeout` | a host-side wait ran out; the run is still loaded. The message ends with what the kernel was doing: whether core 0 still runs its loop (its pass marker, read twice 20 ms apart), its state and where, and the runtime's account of each core | `pending` handles |
| `StopTimeout` | a run's `stop(timeout)` ran out of its `timeout` in one of its steps (the engines' stop, the drain, the EXIT, the STOP's store, the finish); the run is stopped. The message names the stop's own `timeout`, the step, what was still pending and the seconds spent, then the step's own error; a `WaitTimeout` | `step`, `timeout`, `spent`, `pending`, `result` (the finish's result block, else None) |
| `CommandRejected` | the kernel consumed the command and submitted nothing (a reserved handler or flag, a group outside the grid, a command after EXIT); the run goes on | `handle`, `reason` (`KMD_REJECT_*`), `reason_name` |
| `CommandTimeout` | a group missed its deadline. With `given_up` True, the dispatcher gave the command up and the run goes on. Otherwise the kernel stopped the grid, and the run is stopped and read back. Its text's "command N" is the handle `submit` returned: the run's N-th command from 1, the runtime's own counted (an X280 dispatcher's load hands it the reset lists first, so its first `submit` is command 2; the Tensix dispatcher keeps none, so its first is command 1; the sequence is 1 in both) | `handle`, `slot`, `sequence`, `group`, `given_up`, `cores`: each core of the group that did not report, with where its reader and writer gave up; given up, the group as the inspect at the deadline read it (`live`: where each kernel waited) |
| `MessagesGaveUp` (a `CommandTimeout`) | a dynamic run ended because a core gave it up: the dispatcher's `KMD_H_MESSAGES_GAVE` names the core, its control block the where (`quota`: a class's `self.send` with no quota left, with what to write). Over islands the island that named it is asked when another island's part timed out first, and the stop does not raise that ticket's timeout again (`run.stop_named` keeps its text) | as `CommandTimeout`, and `gave`: `core`, `where`, `position`, `text`; over islands `rank` and `island`. An X280 rank's give-up is named by its index (`x280` in `gave`: "X280 rank r"), a link core's between commands in a run with deliveries by its index and island (`link` in `gave`: "link core k (island i)", its state word's where and code). Named by `session/messages_gave.py` |
| `KernelFailed` | the dispatcher finished with any other error, did not finish cleanly, or sent an event for a command not in flight | `result` |
| `EngineRejected` | the kernel rejected a `RUN` or `CANCEL` (four streams or two graphs running, no such req, a command after EXIT) | as `CommandRejected` |
| `EngineError` | a stream or graph ended with an error event | `event`, `handle`, `reason`, `reason_name`, `pc`, `node` |
| `EngineTimeout` | `wait_engine` ran out, or a RUN or CANCEL was not answered; a `WaitTimeout` | `handle` |
| `NotServed` | the session's dispatcher does not serve what the load or the call asks for (the Tensix dispatcher: what it refuses, [above](#session)) | `dispatcher`, `ability` |
| `ChannelError` | the open logged the driver's warning about the host channel; a transfer does not fit the session's region or a core's L1; a core's sequence word did not arrive in time (with the kernel's status, without a run); a page range written without the channel | |
| `GridTimeout` | the grid's kernels did not return within `grid_timeout`, nor after the stop flag the host then writes; the runtime closes the device at the process's exit | |

A card stays held by a process from its first device open until that process exits,
even after the device is closed: tt-metal's driver takes the chip's lock at the first
open and gives it back only when the process ends. A second process that opens the card
meanwhile would wait without a timeout, so `Session.open` first reads the lock's owner
(from the driver's lock file, without taking the lock) and raises `km.CardBusy` naming
that process when it still maps the file: a process that died holding the lock, a
zombie or a PID reused since is not taken for the holder. A test run that opens the
card in its own process therefore cannot start a card script as a child (see
`tests/hardware/README.md`).

Before tt-metal's open, `Session.open` and the open over several cards read each card's
driver files (`/sys/class/tenstorrent/tenstorrent!N/` and `/dev/tenstorrent/N`, the
same as `kmr doctor`): a card whose sysfs entry or device node is missing, or whose
heartbeat (`tt_heartbeat`, about 10 counts a second on a live card) did not advance
within 0.3 s, is refused with `km.CardNotReady` naming the card, what was read and the
reset to take; for a card that is not there, the cards that are. A Blackhole whose firmware
bundle (`tt_fw_bundle_ver`) is older than 19.8.1, the oldest that tt-metal 0.81.1 states, is
refused the same way, with the version it has and the one it needs. A process checks a card once, at its first open, waiting until every
card's heartbeat of that open has advanced (at most 0.1 s on live cards); a later open
of it in that process does not wait again. The
stand-in card of `kmr prebuild` (and a script's own mock cluster) is not checked: no
card is opened there. The heartbeat is the card's management processor's; the check
does not see the Tensix or Ethernet cores, nor link training, so a card it passes can
still fail or wait in tt-metal's open.

The kernel's reasons for a rejection (`CommandRejected.reason`, from `KMD_REJECT_*` in
the kernel's header; `reason_name` is the lower-case suffix):

| `reason` | `reason_name` | The command |
|---|---|---|
| 1 | `handler` | has a handler above 239 that its source may not send: the host's own commands may carry 240 to 245 and 248 (and `EXIT`), a work cluster's thread 240 and 245 |
| 2 | `flags` | sets the reserved flag bit 0, or the dispatcher's flag (`KMD_FLAG_DISPATCHER`) on a command that is none of the dispatcher's own |
| 3 | `group` | has a group of 0 cores, or one that does not lie inside the cores |
| 4 | `exited` | came after EXIT |
| 9 | `queue` | is queued (`queued=True`) while the kernel's job queue holds 64 commands |
| 13 | `program` | names a program its group's cores do not hold (named for the dispatcher's check; the host refuses such a command first) |
| 14 | `thread` | goes from the host to a work cluster whose thread already has as many commands unanswered as it takes |

`submit` and `submit_many` check handlers and groups before anything is queued, the
host sets no reserved flag, and a stopped run submits nothing, so through this API a
rejection other than 9 (a full job queue), 13 (a program the cores do not hold, where
the host does not check) and 14 (a full thread) means that the host and the kernel
were built from different headers.

## Builds

The dispatcher image (`km-dispatch.bin`) and the native module
(`_km_host.abi3.so`) are used from beside the package if they are there. Otherwise
they are built from the tt-metal tree into a cache directory, `KMR_CACHE` or
`build/komorebi/` in a checkout, keyed by a hash of their sources and the tree:
`python -m komorebi.device.native` builds both and prints their paths.

`komorebi.device.native.metal_tree(tree=None)` is the tree a build uses (`tree`, else
`TT_METAL_HOME`'s, else the runtime package's root; a `BuildError` naming what to set
when there is none), `load_module(tree=None)` imports the native module (building it
first if needed; `km.KomorebiError` for a second tree in one process),
`image_path(tree=None, defines=())` the dispatcher image (a variant image with
`defines` is always built), and `includes()` the include directories of the image and
the module (the ABI's first). A script that builds an X280 image of its own uses
`kmx_directory()` (the kmx library: start-up, `kmx.h`), `cache_directory()`
(`KMR_CACHE`, else `build/komorebi/` in a checkout, else `~/.cache/komorebi`),
`source_key(paths, tree)` (a short hash of the files and the tree's path) and
`build_whole(out, make)` (`make(path)` into a temporary file, moved into place, so an
interrupted build leaves no partial file); `komorebi.builder.flags.build_image(tree,
out, sources, includes=(), defines=())` compiles and links one image.

### Instructions the cores lack

The compute threads are built for a target that includes a float unit (the pack
thread's vector flags imply it), so the compiler may emit instructions the Tensix
cores do not implement. A core that meets one stops without a report and the program
ends in a timeout that names no cause. After the kernels are built and before anything
is loaded, `Session.load` therefore disassembles each thread's linked ELF with the
toolchain's own objdump and raises `km.KernelInstructionError` naming the thread, the
instruction, the function and, from the debug info, the source line. Rejected are the
groups the core's instruction set documents as absent: float divide and square root
(`fdiv`, `fsqrt`), vector integer divide and remainder (`vdiv`, `vrem`), and vector
float divide, square root and their estimates (`vfdiv`, `vfrdiv`, `vfsqrt`,
`vfrsqrt7`, `vfrec7`), and a call of libgcc's 64-bit division (`__udivdi3`,
`__umoddi3`, `__divdi3`, `__moddi3`: a 64-bit word divided by a value that is not a
power of two; slow, and not position-independent), named at its caller. So is a float's
cast to an integer (`fcvt.w.s` or `fcvt.wu.s` that asks for `rtz`): the core has the
instruction and rounds to nearest whatever it asks, so `int(2.75f)` would be 3
([Hazards](hazards.md#a-floats-cast-to-an-integer)). On a Wormhole chip also a Blackhole vector-unit word the core
computes otherwise: `SFPMAD`, `SFPADD` or `SFPMUL` with a negate bit, and `SFPGT`,
`SFPLE`, `SFPMUL24` or `SFPARECIP` written as raw words ([Hazards, a Blackhole
vector-unit word in a kernel](hazards.md#a-blackhole-vector-unit-word-in-a-kernel)).
The result is kept with the build, so a cached build is not checked again. The check itself runs objdump once per thread ELF the first time that
build is seen, about 11 ms each (some 0.06 s for a program's five); the runtime's
compile of a new kernel, which now runs just before it, is most of a first load
(about 0.9 s for example 01). Without the toolchain's objdump, or when the build left
no ELF, the load raises `ProgramError`; without its addr2line, a finding is still
rejected, without its source line. A `/` on floats is the
usual cause: divide by an integer (`div`/`divu` are implemented), multiply by a
reciprocal computed on the host, or, on the vector unit, use a reciprocal with Newton
steps as the projects do ([`recip`](../../projects/raytrace/kernels/sfpu.hpp), exact
division and square root in [`divsqrt.hpp`](../../projects/raytrace/kernels/divsqrt.hpp)).
`KMR_INSN_CHECK=0` turns the check off, for a kernel that never executes the code
found.

### A kernel's stack

A Tensix RISC's local memory holds the firmware's data, then the kernel's data, then
the stack, which grows down from the top. A kernel's stack room is what is left of
that memory above the kernel's own data, not the memory's size: by the builds of the
examples and projects, about 0.7 to 2 KB on Wormhole and 2 to 5 KB on Blackhole.
tt-metal's loader keeps only a fixed minimum for the stack, so a kernel whose frames
reach past its data writes over its own data and the firmware's, and the first sign
is a wrong result or a core that never finishes. After the build and before anything
is loaded (the same in `kmr prebuild`), `Session.load` therefore counts the stack of
every Tensix kernel image from the linked ELFs: the reader (BRISC), the writer
(NCRISC), the compute kernel's three TRISCs, and under the Tensix dispatcher its own
images (out, in, and its compute kernel's engines, thread and watch). It counts each
function's frame from its prologue, the deepest chain of calls from the kernel's
entry, and before it the firmware's own frames, read the same way from the firmware
ELF the kernel was linked against (on Wormhole 96 B on BRISC, 144 B on NCRISC, whose
IRAM trampoline saves its registers there too, 80 B on TRISC 0 and 2, 64 B on TRISC 1;
the firmware enables no interrupt, so nothing else lands there).

- An indirect call reaches each function whose address the image takes (a thread's
  `kmx_main` and `kmx_program`, a wait's ready test: an address stored, passed on or
  jumped through, not one only loaded from or stored to) and may be the call of an
  overlay part, unless the debug lines say it is inlined from a wait's ready test
  (`km::SharedReady`): the part's own call and any call the count cannot place are
  taken as calls of a part. The kernel counted alone takes the part as no frame: its
  need is then a lower bound, printed "at least". Once the parts are built (the
  load's overlays, then each part `run.addon` adds), the kernel is counted again
  with the deepest part at the deepest such call: an upper bound of the need, which
  a run may never meet. A part's own such call (the runtime form's program part
  calling a handler part) goes on into the deepest part the same way; a part met
  again on its own chain is counted once, and the need is then "at least".
- A function met again on its own path (a cycle) is counted twice (the waits' shared
  poll nests once more at run time), and a warning names the two functions; where the
  count is an upper bound with parts that keeps 256 B, the load's log does.
- A call the count cannot follow at all (sp moved by a register, a call outside the
  ELF) is refused as a `ProgramError` naming the function.

When the room of a kernel counted alone is less than the need plus 16 B (one
aligned frame), exact or a lower bound, the load raises `km.StackError`
(`km.DispatcherStackError` for the dispatcher's images), naming the image, its RISC,
both sizes, the chip and the chain ("reader.cpp (BRISC) needs at least 1,392 B of
stack and has 1,344 on Wormhole"). A kernel counted with its parts is refused the
same way under 16 B, although its need is an upper bound: a run reaches it only when
it takes the part's deepest path (a reduce or gather across islands, for the service
reader part), and nothing at the load tells whether one will. The error names the
part, the last functions of its deepest path and the kernel's own largest frame
before the call into the part: make that frame smaller, or the part's path
shallower. Under 256 B (the firmware's own least stack) it warns, naming the image's
room, need and margin, and with its parts says the need is an upper bound. The
load's log has a line of the smallest margin of each RISC, room / need / margin; a
counted build is kept with its numbers, so it is not disassembled again.

### Building with no card

`kmr prebuild script.py [args]` (or `komorebi.builder.prebuild.run(script, args, cards)`)
runs the script in a new process against a mock device: one P150 (`--arch wormhole_b0`:
one Wormhole chip), or with
`--cards 0,1` two P150 cards in a mesh joined by ports 4 to 7 (the mock clusters
ship in the package; `--cluster` names another, a machine's, whose chips are visible
as `TT_VISIBLE_DEVICES` says, as on that machine). `--cards 1` is the two cards'
cluster with card 1 alone visible, as on the machine. A one-card session on a mock
opens with only the mock cluster's ids of `TT_VISIBLE_DEVICES` (none: unset), the
variable put back after, so `TT_VISIBLE_DEVICES=0,1` set for two cards does not
refuse it. Each load builds everything the
card's load would, up to the launch: the kernels, the overlay parts, the host
transfer kernel when the script writes a tensor before it, and on two cards each
island's kernels and the link cores' kernels. A mock run then stands in for the
launch, so the script goes on to its later loads. The build cache is the card's, so
a card run of the script that follows compiles nothing. Every load, on a card or not,
logs one line of it, `built: N found, M compiled (kernels and parts)`, and a
`compiled:` line with the defines of each kernel it had to compile. The count is by
file time: of several processes that build at once, one can be counted for a kernel
another built.

- From the script's first session on, a file written outside komorebi (by the
  script, a module of its own or a library it calls, `np.save` too) goes beside it, to
  `<file>.prebuild`: its reads gave zeros, which the card run's file must not take. A
  file written before any session (a generated header, prepared inputs) keeps its
  name, and so does a source the toolchain reads (`.h .hpp .c .cc .cpp .S .ld`)
  written at any time: a script that writes a source and then builds it builds.
  Komorebi's own writes (the build, the remembered sizes) go where they always do.
- A read of a file that does not exist takes its `<file>.prebuild` when there is one,
  and the file exists for the script (`os.path.exists`, `os.path.isfile`,
  `Path.exists`, `Path.is_file`): a command that reads what an earlier command wrote
  (`accept.py --against one.npz` after `--save one.npz`) runs through. What it reads is the earlier prebuild's zero
  data, so its comparison checks the path and the shapes, not the values; a real file
  is always read before its `.prebuild`.
- A prebuild follows the path of a run in which every command succeeds: the mock
  run's calls return at once with what such a run answers (a wait, a done event of
  1 us, on islands a part for each island its group spans; a wait of a handle never
  submitted, or whose event a wait already returned, is refused as the card's is;
  `run.drain()` the number of events the card's drain waits for, each handle submitted
  since the last drain whose event was not returned, on islands a part an island;
  `run.result()` after the stop, a block
  whose state is done and error none (on islands one, each island's in `.islands`);
  `state()` after the stop each core's dict of zero words, as the card's run gives it
  (on islands each rank's, with its `rank` and `island`; `overlay_epoch` 0 when the
  load has the overlay area), and `state_words()` those words; `inspect(group)` each
  core of the group as the card's decode reads a block of zero words (on islands with
  `rank` and `island`); `trace()` after the stop, the card's trace of the load's cores
  and trace slots,
  its rows zeros, a command's rows none, the trace's `mhz` the mock's 1,000;
  `run.cores` the run's cores, and `run.runs` an island run's alone), every read gives
  zeros of the
  tensor's shape (once the session closed its device, "the device is closed", as on the
  card), `run.run_hostfed` the card's executor on the host with each command checked as
  a submit and done at once, an engine's end (`wait_engine`) registers of zeros, an island run's collective
  (`all_gather`, `all_reduce`, `reduce_to`, `broadcast_from`) a done event an island,
  the island session's waits (`wait_together`, `cross`) their events at once, and a
  call of no known shape gives a stand-in that is 0.0 (and itself through arithmetic
  and bit operators).
  A load's X280 threads are the card's (`run.threads`, `run.thread`: their regions,
  ring, records, ports and ranks as the card's load makes them) on the mock's
  dispatch, whose `work_*` calls (`run.backend.port`) have the card's shapes: a
  started image returns at once and its result block is a clean one, so
  `run.thread_results()` gives each thread state `done`, error `none` and no words; a
  read of its LIM gives what was written there, else zeros; a region reads zeros.
  `run.chain` (and a class's `km.chain` method given to it) is the session's own, on
  one card and on islands: its descriptions, proofs and refusals and its records in
  the mock's DRAM are the card's, so a chain the card's run would refuse stops the
  prebuild at its line; only its submit is the mock's. `run.submit` and
  `run.submit_many` check a command's words, group, holds, rectangles and page bounds
  as the card's do, then queue nothing: on one card by the session's run, on islands
  (two cards or a split card) as the island run sends it, the flat group split by
  island and each island's part checked by its own run, a refusal named by its
  island; a queued command whole on one island, with the island run's refusals;
  `run.load(program, group)` holds the group's cores as the card's (on islands each
  part's island), so later commands are checked against them; a load's `depth`,
  `host_depth` and `event_depth` are refused as the card's dispatcher refuses them. Not
  checked on the mock: a command to an X280 thread (`cluster=`), a chain's submit (the
  chain was checked when built), and every command after a mocked `run.addon` of code.
  `run.addon(program)`, a class, is the session's own: its parts are built and checked, it
  takes its program field and its record, and later commands are checked against it.
  `run.addon(name, parts)` builds its parts against each island's loaded kernels and
  checks them as the card's does (refused alike), writing nothing, so a prebuilt
  script's addons compile nothing on the card; each add has its own `built:` line (the
  next load's line does not count its parts). A script that branches on what it read may
  take another path than on the card and build other loads. An exception from the
  script's own checks on those zeros ends it with `the script stopped at line N after
  K load(s)` and the command exits non-zero (76): the loads after that line were not
  built, so a card job cannot rest on it; the message is cut at 400 characters, but
  for the compiler's first error line, kept whole. The script's own exit and its end
  exit 0, with how many loads it built (a raw `session.launch()` counts as one), except
  a non-zero exit with no load built,
  which exits 77 (a refusal the script caught and said). A failed `assert` in the
  script's own lines is its own check on the zeros, not a stop: `the script's assert
  at line N failed after K load(s)`, and it exits as the script's own exit does (0
  with a load built, else 77); one in a module it calls is a stop (76). A load refused
  by size and built again in a later pass is not a stop. A failed build or load is a failure, as on the card.
- The remembered kernel buffers are read, so the mock opens as the card's next run
  would; the prebuild keeps its sizes in a copy of its own while it runs. A load
  refused by size (a later load larger than the size a card opened at, or an island
  session, which cannot open its card again) ends the pass, and the script runs again
  at the size the card's next run opens at, until a pass opens at that size with every
  load fitting (at most 6 passes; what a load builds depends on the L1 left, such as a
  link core's chunk);
  loads that cannot share one size (one needs more, another fits only in less L1) are
  said with both loads' lines and sizes. At its end the sizes it measured
  (the kernels it built are the card's, so their sizes are too) are written into
  `kernel_buffer.json`, marked as a prebuild's until a card run measures them: a
  prebuilt script's first card run opens right, and its log says "seeded by a
  prebuild"; a size the file already holds, or a larger one, stays.
- The mock cards have two Tensix columns harvested, as a P150 has; a card whose
  grid differs needs its own cluster descriptor (`--cluster`).
- `--arch wormhole_b0` builds for one Wormhole chip of a Galaxy (8 x 10 workers, no
  row harvested: chip 0 of tt-metal's `6u_cluster_desc.yaml` alone, shipped as
  `wormhole.yaml`). tt-metal's own N150 descriptor has a row harvested, a grid
  Komorebi refuses on Wormhole. A load there is refused as on the chip (the grid "is
  not handled"; before it, a class whose tile functions have a word Wormhole runs
  otherwise: [Tile functions](tile.md#on-wormhole)); the feeder harness builds. The sizes it remembers are the chip's own
  (a script's entry names the architecture), never a Blackhole run's.

## Rules the host keeps

- The host never reads or writes a core's memory while the program runs, with one
  exception: the stop flag, when the dispatcher cannot send it. State words and
  the trace are read after the stop.
- While the dispatcher runs, every host wait has a timeout. The X280 runtime is
  closed before any readback, on every failure path, at the process's exit and on
  SIGTERM, always before the device.
- Host stores into the card go in batches: every line, one fence, then a pause of
  `settle_microseconds` before the next store.
- Unread events plus commands in flight never exceed the event ring.
- EXIT goes to every core, after everything in flight has completed.
