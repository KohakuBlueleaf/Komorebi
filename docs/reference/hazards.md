---
title: Hazards and the rules that avoid them
summary: What can go wrong in a program that Komorebi runs and builds without complaint, the rule that makes a program never meet it, and the guard the framework has for it (a refusal, a switch with its cost, or nothing); entries grouped by where a programmer meets them, each linked to the page that describes it at length.
tags:
  - reference
  - hazards
---

# Hazards and the rules that avoid them

A **hazard** is something that goes wrong on the card or in the framework, that a page of
this documentation has seen or states, and that a program never meets when it follows a
rule. It is a category of its own. The README's
[sizes a program works within](../../README.md#limits) are fixed
sizes of the runtime and limits of the card, which a program is written to fit; a hazard
is not a size but something a program does, or does in a certain order. What each page
lists under "Not in this version" is what is not built; a hazard is built, and works
until a program steps on it. Where a hazard costs time to guard against, the guard is a
switch, and the program that turns it off takes the rule on itself.

Each entry has the same four parts. **The hazard** is what goes wrong and what you see.
**The rule** is what a program does to never meet it. **The guard** is what the framework
does about it: it refuses (at the build, at the load or at the submit, with the error
named), or it is a switch (with its default and its cost, in the numbers the page
already has), or it does nothing and the rule is the programmer's. Where the guard says
"nothing", it means nothing: no error will tell you. The last line of an entry names the
page that describes the thing at length.

## Broadcasts, ports and messages

### A word cast followed at once by a cast on the same cores

**The hazard.** At `finish`, each receiver of a broadcast without a buffer clears its
VALID word, and the caster does not wait for that clear. The first cast of its next
command on the same cores can land before it: the clear then wipes the new VALID, that
receiver never sees the cast, and the command gives up at the wait limit. You see a
command that misses its deadline.

**The rule.** A command that casts a word on a broadcast is not followed at once by a
command that casts a word on the same broadcast's cores; something between them (the
host's wait for the first command's event, or a command of other cores) gives every
receiver the time to clear.

**The guard.** A switch, `broadcast_wait` of `km.Program` (and the same keyword at a
class's making), off by default. On (`True`), the kernels are built with
`KM_BROADCAST_WAIT` 1: each receiver marks the caster after its clear and the caster
waits at `finish` for every mark, under the core's wait limit and stop, so the rule is
not needed. Its cost on one p150a: the cast itself unchanged, a command of 2,000 casts
0.2 % longer, a command that is one cast of a word 4.94 against 5.38 µs (+0.44 µs), and
some hundred bytes of kernel text. Off, the rule is the program's. Over islands the
switch covers a part's first core fed across too (it marks its feeder after its clear);
until 2026-11-17 (a past defect, fixed) it did not, and on a split card's line of three
islands, commands sent 8 at a time without a wait gave up in the first rounds with it on.

Described in [a broadcast without a buffer](broadcast.md#a-broadcast-without-a-buffer)
and [Host API, `Program`](host.md#program).

### A broadcast's blocks not taken in order, or not popped

**The hazard.** The sender writes a slot again only when every receiver has popped the
block that was there. A compute kernel that does not pop every block, or leaves out
`broadcast_end`, or a buffer that is not exactly `window * pages` pages, leaves the
sender waiting for markers that do not come: it gives up at the wait limit and the
command misses its deadline.

**The rule.** The blocks of a command go in order on every core of the broadcast, compute
takes and pops every one of them and calls `broadcast_end`, and the buffer is a circular
buffer of exactly `window * pages` pages, used only through the broadcast's calls. A
command with broadcasts names exactly the group the broadcast words were built for.

**The guard.** Every call gives up at the run's wait limit and checks the stop flag; the
give-up names where (`broadcast_done`, `broadcast_valid`, `broadcast_free`) and the block.
Words that do not fit the command or the buffer give up at once as `bad_broadcast`
(`broadcast_begin`), and `broadcast_args` refuses a row whose cores are not consecutive
in NoC0. No card reset is needed. Beyond that, nothing: the rule is the programmer's.

Described in [Broadcast, rules for a program](broadcast.md#rules-for-a-program) and
[when a core stalls](broadcast.md#when-a-core-stalls).

### Commands that use ports or broadcasts in flight together

**The hazard.** A port's count and its arrival slots, and a broadcast's buffer, belong
to one command at a time. Two commands whose groups overlap, in flight together, land
what one sends in the other's slots or ports.

**The rule.** A command that uses ports or broadcasts carries `KM_FLAG_EXCLUSIVE`
(`exclusive=True` in `run.submit`), so overlapping groups are never in flight together.

**The guard.** For ports, `run.submit` refuses a command of a program's `port_handlers`
(the handlers of a class that reduce are in it by themselves) on cores that a port
command without its event still holds, naming both handles, unless it is submitted
exclusive. A thread's submits are not checked. For broadcasts the guard is nothing.

Described in [Ports, emit and reduce](ports.md#on-the-wire) and
[Broadcast](broadcast.md#rules-for-a-program).

### A reduce repeated in a loop of one command

**The hazard.** A sender writes its page straight into its receiver's arrival slot and
adds 1 to the receiver's port (`km_port.hpp`, `emit`); the receiver sets the port's
count to 0 once it has the count it waits for (`arrive`). With a reduce a turn and no
flow control, a sender's next turn can land in a slot the receiver's compute is still
adding (a wrong sum, silently), or its bump, counted before the clear, is lost (the
receiver waits for good: seen on the card, the tree's inner roots waiting in their
port).

**The rule.** A reduce repeated over the same group in one command goes through
`reduce_emit` / `reduce_arrive`, which give the credit. Two reduces over different
groups that take turns on the same cores in one command are not covered: give them
different arrival buffers, or one command each. A pair of `emit` / `arrive` of a
program's own, repeated on one port, needs a credit of the program's own.

**The guard.** From its second turn over one group in one command, a reduce's sender
waits for its receiver's credit, sent once compute has taken the turn before (the
first turn pays nothing). Over islands the credit goes over the link (a posted
`km::add_word`); with no page links the reduce is refused at its second turn, by name at
both ends. A class's `km.reduce` in a range loop is the same reduce a turn.

Described in [Ports, reduce](ports.md#reduce).

### self.rank on a rectangle narrower than the grid

**The hazard.** A class loaded on `rect=(x0, y0, W, H)` runs on the group from the
rectangle's first core to its last along the grid, so `self.rank` is y * G + x (G the
grid's columns), not 0 .. W H - 1. A handler that picks its rows or pages by
`self.rank` reads and writes past its tensors on every core beyond the first row (seen
on the card before page ranges were checked: 6 of 8 cores of a 2 x 4 rectangle wrote
beyond y into the DRAM that follows, and the words that were right were exactly a
quarter).

**The rule.** On a rectangle, place a core by `self.y * W + self.x` (both counted from
the rectangle's origin).

**The guard.** Under `KM_GUARD` (the default) a page call past its tensor's end gives
up by name (`bad_item` in `pagerange`,
[movement](movement.md#a-page-call-past-its-tensors-end)); a range inside the tensor but
on another core's rows is not caught.

Described in [Classes, the lines of a handler](classes.md#the-lines-of-a-handler).

### A second collective in one command

**The hazard.** `km::all_gather` and `km::all_reduce` release an island's ranks with a
marker the leader multicasts into a word each rank waits on. If the marker counted the
releases of one call only, a second collective in the same command (all_gather twice,
or an all_reduce after an all_gather) would find the first call's marker still in the
word: its ranks would return before the pages land.

**The rule.** None of the program's: any number of collectives may follow each other
in one command.

**The guard.** The marker counts the releases of the whole command (1 to 7, then again
from 1), so two releases in a row never share one.

Described in [Islands](islands.md).

### Two broadcasts on one way

**The hazard.** A kernel's multicast reserves its path before its data leaves. The chip's
NoC documentation (`BlackholeA0/NoC/MemoryMap.md`, `NOC_CMD_PATH_RESERVE`): when a router
two or more hops on refuses the reservation, because another broadcast from any initiator
holds the channel there, the multicast "can lose a flit and hang the NoC". It is not
enough that two broadcasts write different cores: their ways may not share a router.

A NoC runs one way round: NoC 0 right and down, NoC 1 left and up, each row and column a
ring (`RoutingPaths.md`). A broadcast goes along its caster's row to the rectangle's first
column in that sense, down (up) it, and along each row. So a caster that stands inside its
line first goes round the whole row or column to the line's first core, through every
other line there. Only a caster at the line's first core stays on its line.

**The rule.** On one NoC, broadcasts in flight together go all along rows or all down
columns, one cast at a time on a line, and each line is one of two kinds:

- its caster is the core where the NoC enters it: the left or top one on NoC 0, the right
  or bottom one on NoC 1. Such lines may stand beside each other on a row or column;
- its caster is any of its cores, and no other broadcast of that NoC is on its row or
  column, on any of the grid's cores.

A broadcast to a rectangle of several rows and columns goes both ways and has the NoC to
itself, but for one whose caster is the rectangle's first corner in the NoC's sense, which
stays inside it. A caster waits for the acknowledgements of a cast before its next, or
links the two. Commands that may not be in flight together are submitted when the other's
have ended: a core goes on to its next command while others are still in the last one.

**What the runtime does.**

- `km::Broadcast` is sent by its line's first core, always.
- A broadcast in turns (`turns=`, the threads of a regular program) is cast by every core
  of its line. A row of it is one line across the grid's panels, so the class keeps the
  rule by itself. **Not guarded:** another program's broadcast on the same NoC and the
  same rows or columns, while a command in turns runs on a part of the grid. A card split
  into islands refuses such a class, whose columns pass through the other islands.
- An all-reduce in a kernel casts its sum only to all ranks of a whole card. A smaller
  group, and any group on a split card, gets a write a rank: two groups' casts would meet.
- The dispatcher's lines go on a channel of their own
  (`NOC_DISPATCH_MULTICAST_WRITE_VC`). On a split card every island has a dispatcher, and
  their ways to the cores go round the same columns: there each line is a write a core. A
  reservation would not do, since a refused one is the hazard itself.
- A class with two handlers that broadcast on one mover, one along rows and one down
  columns, warns at its make (`km.CastsMeetWarning`), naming both lines.

Nothing sees two programs' broadcasts, or a kernel's own `noc_async_write_multicast`: that
one keeps the same rule, on the channel the call takes by default. The hang was not seen
here: 800,000 casts by several casters into one column, 1,000 million casts along rows and
down columns that crossed on NoC 0, and 8,200 million beside 268 million commands sent on
whichever channel was free all ended right. Those are counts and not the documentation's
guarantee.

Described in [Broadcast, rules for a program](broadcast.md#rules-for-a-program).

### The VALID of a block sent without waiting for the acknowledgements

**The hazard.** After `valid_when_sent()` the block's multicast and its VALID are one
linked NoC transaction. The chip's documentation orders the two packets in transit but
states no order in which a receiver's L1 takes two writes to different addresses, so a
receiver could see the VALID before the block.

**The rule.** Keep the default, the acknowledged form, which has a documented guarantee,
unless the program has measured that it needs the other.

**The guard.** A switch of the call, off by default. It is refused at build in dynamic
NoC mode. On the dense linear kernel it gained nothing measurable (4,480.4 us a call at
8192 cubed against 4,488.1), since that product is bound by compute.

Described in [Broadcast, valid when sent](broadcast.md#valid-when-sent).

### The value an atomic add returns

**The hazard.** On the card, the returned value of a non-posted atomic add is sometimes
lost when the tile that answers it submits atomics of its own on the same NoC: the add
lands and the answer never does. With every core keeping its own tail, 2 to 12 of 50 runs
of 10^6 forwards ended with reason 32 (`lost`).

**The rule.** A program counts acknowledgements and never reads a returned value, as the
runtime's ports and group completion do.

**The guard.** For a dynamic run, a switch: the tails live on counter tiles, the last
cores of the run's group (`counters`, 2 by default, 1 to 4), which only answer. A lost
answer still ends the run with reason 32, never with a wrong result. The cost is that the
counter tiles take no message, and 2,112 bytes of L1 on every core for every program: 10^6
forwards take 2.85 ms with 2 counter tiles and 2.81 ms with one. For a program's own
atomics, nothing.

A returned value can also be spoiled: the right number with the bits of a constant set in
it. With 120 cores at one counter it was seen 54 times in about 1.3 million draws where
the counter was the second or fourth word of its 16 bytes, and never in about 650,000
draws where it was the first, nor in as many where it was the third. So a counter whose
returned value is used stands at the first word of its 16 bytes, as all of the runtime's
do; and the number is compared with the count already served, or masked to its queue,
before anything is written by it, so a wrong one ends in a wait's limit and not in a write
outside.

A program does not take its work from such a value. Pages dealt to cores by it, the counter
at a second or fourth word, left a page unmade about once in 50,000 draws: the core took
the spoiled number for the end. Shares from the plan have no such case.

The completion of an ordered program (`km::left_last`, the counter at a first word) uses
the value in one direction alone: a core told that others are still to come is not the
last. Whether all are in it reads from the count itself. This rests on an assumption, that
an answer is never below the right one: at the last core, that would be a command that
never completes.

A returned value can also be overwritten. A NoC atomic sends its old value to the
address its command buffer last named, and only an atomic that names an address sets
it; every `noc_semaphore_inc` returns one too. Until 2026-11-17 (a past defect, fixed),
the runtime's own reservations (a put line's number, a message position) left that
address at their answer word. A semaphore inc made just before, whose answer arrived
after the reservation's, then wrote its old value there. The core took a number that was
not its own, never wrote its line, and every later line on that link core waited behind
it: a decode chain on two cards gave up after one to twelve chains. Each such atomic
now puts the address back at the firmware's word as soon as it has gone
(`km::atomic_return_reset`). A program's own `noc_fast_atomic_increment` that names a
return address does the same. One of these atomics, a dynamic run's message
positions, runs on one island too, since release 0.1.0; there every other atomic of that
core waits for its own answer before the core goes on, so by reading (2026-11-17) no
stale answer can reach a position there.

Described in [Dynamic handlers, counter tiles](dynamic.md#counter-tiles) and
[ports](ports.md#on-the-wire).

### More than 255 requests under one transaction id

**The hazard.** The card counts the requests of a transaction id that are under way, reads
and acknowledged writes alike, in a counter of 8 bits. The 256th makes it 0 again, and 0
is what says that all have landed: `ncrisc_noc_read_with_transaction_id_flushed`,
`ncrisc_noc_nonposted_write_with_transaction_id_flushed` and tt-metal's barriers with an
id return at once, and the kernel goes on with what its L1 held before. The values are
wrong and nothing reports it. It comes and goes with how fast the memory answers: a kernel
that gathered the rows of a product one by one, about 1,000 reads under one id, was right
in 40 of 40 calls that had the card to themselves and wrong in 3 of 40 behind other
commands, by up to 42 % of the largest value. A simulator whose memory answers at once
never shows it.

**The rule.** At most 255 requests of an id are under way. A request is a NoC packet, not
a call: `noc_async_read` and `noc_async_write` make one for each 16 KiB
(`NOC_MAX_BURST_SIZE`; 8 KiB on Wormhole). `noc_async_read`, `noc_async_write` and their
`_one_packet` forms do not look whether there is room after `noc_async_read_set_trid` or
`noc_async_write_set_trid`; tt-metal's `noc_async_read_one_packet_with_state_with_trid`
does. So either the most that a loop asks for under an id is known to be less, and a line
at the id says why, or the loop waits for room before it asks:

```cpp
while (noc_available_transactions(noc_index, id) <= requests) {
}
```

One more than needed (`<=`), because the look may miss the last request. The count goes up
as the CPU's store to the command buffer's `NOC_CMD_CTRL` arrives, and that store may
still wait in the CPU's store queue while a later load, of the count, goes ahead of it. A
load of `NOC_CMD_CTRL` itself does not pass it. So before the first look whether an id has
landed, set another id (`noc_async_read_set_trid(0)`, which polls that register) or read
`noc_cmd_buf_ready`; else an id whose only request is that one can say that all have
landed. Reads of one id are waited for together, so a second id is often the better
answer.

**The guard.** Nothing for a program's own ids. The runtime keeps to the rule: the direct
writes of a chain's root wait for room, a broadcast in turns has at most 480 reads under
way over 15 ids, and page links, fetched pages and message slots stay under 120 by their
sizes. Until 2026-12-26 (a past defect, fixed; not seen to happen) the first two had no
such bound: a root that sends more than 32 KiB to each of 117 cores asks for 351. The
runtime harness counts an id's writes as the card does.

Described in [Chains](chain.md) and [Broadcast](broadcast.md).

### A send with no quota left

**The hazard.** Each core starts a run with `max_live / cores` sends. `send` takes one,
`consume` gives one back to the core where the message ends, and `forward` changes
nothing. A program that sends on some cores and consumes on others runs the senders dry:
`send` returns false and sends nothing, so a message the program does not look for is
lost.

**The rule.** Test the result of every `send`, and keep sends and consumes balanced on
each core: moving quota between cores is the program's business.

**The guard.** A `max_live` below the number of cores is refused before the card opens. A
`send` without quota returns false and sends nothing. Otherwise, nothing.

Described in [Dynamic handlers, how a message travels](dynamic.md#how-a-message-travels).

### Messages assumed to arrive in order

**The hazard.** Messages have no order between them, and the messages of one packet are
handled by handler, not in queue order. A program that depends on an order sees them
handled in another.

**The rule.** A program that needs an order sorts at the receiver.

**The guard.** Nothing.

Described in [Dynamic handlers, not in this version](dynamic.md#not-in-this-version).

### A message to a handler nobody has a case for

**The hazard.** A message carries any handler number below 256. When the handlers are
parts, a message whose handler is not one of the program's dynamic handlers stops the run
before compute sees it: the core gives up with reason 40 (`handler`). When the bodies are
in the program's compute kernel, Komorebi does not check the number at all.

**The rule.** Every handler number sent or forwarded is one of the program's dynamic
handlers, and a body has a case for each.

**The guard.** For parts, the give-up with reason 40. For bodies in the compute kernel,
nothing: a handler the body has no case for is the program's to report.

Described in [Dynamic handlers, a message names its handler](dynamic.md#a-message-names-its-handler)
and [handlers as overlays](dynamic.md#handlers-as-overlays).

### A start-up barrier of the program's own in a dynamic run

**The hazard.** Under slow dispatch the cores of a command start at different times. A
program that adds its own barrier between cores at start-up, with a timeout that does not
allow for that skew, sees cores give up: a timeout of 7 ms let 47 of 119 cores give up.

**The rule.** Allow more than the launch skew in such a barrier (the reservation probe
allows one second).

**The guard.** Nothing.

Described in [Dynamic handlers, how a message travels](dynamic.md#how-a-message-travels).

## Programs, kernels, overlays and switching

### Two commands on overlapping groups that must run in order

**The hazard.** Two commands in flight whose groups share a core may run on that core in
either order, and they overlap even in order: a core's reader takes the next command as
soon as the writer has taken the one before, so the next command's reads start while the
writer still writes the one before. A command that reads a page the command before it
writes, with no wait and no flag between them, can read the old page or a page half
written; the same group is no exception. Measured on one Wormhole chip, 79 ranks, each
adding one to its own page, 50 commands back to back and one wait: 1 to 3 pages short in
4 runs of 5; exclusive, each waited for, or as a chain: exact in 5 of 5.

**The rule.** A command that must run after an earlier one on overlapping cores (one
that reads what the earlier one writes, above all) is submitted with `exclusive=True`,
or after the earlier one's event, or both are calls of one chain (its marks order them).
A program made with `ordered=True` settles the order alone: every core takes the
commands of its groups in the order they were given. It does not settle the overlap: the
program itself waits for the cores whose pages it reads (`km::wait_left`).

**The guard.** The flag is the guard, and it has a cost: the dispatcher submits an
exclusive command only when no command in flight overlaps it (a command reported done
has its writes acknowledged), and host commands behind a held one wait with it, whatever
their groups. Without the flag, `run.submit` and `run.submit_many` of a class's
handler (as a method or as its number and words) warn (`km.CommandOrderWarning`, naming
both commands and the tensors) when it reads a tensor that a command on overlapping
cores without its event yet writes, by the handlers' lines: a tensor, not its pages, so
two commands on different pages of one tensor are named too. A hand program's handlers,
queued commands (`queued=True`), threads, streams and graphs are not checked.

Described in [Host API, `Run`](host.md#run).

### An overlay loaded by one kernel alone

**The hazard.** The reader loads every part of an overlay, and an overlay with a writer
or a compute part needs `load()` called by the reader and by that kernel in the same
command, so that they meet. A kernel that loads alone waits until its wait limit and
gives up (`overlay_meet`); a `call()` without a successful `load()` gives up
(`overlay_find`).

**The rule.** The reader and each kernel that has a part of the overlay call `load()` in
the same command, and a part is called only after a `load()` that returned true.

**The guard.** Every wait is bounded and polls the stop flag, so the command ends in a
give-up, not a hang. Nothing refuses the program before it runs.

Described in [Overlays, the rules](overlays.md#the-rules).

### A go that lands as an overlay's meet runs out

**The hazard.** At an overlay's load the reader waits for the other kernels to park, and
each of them waits for the reader's go, each to its own wait limit. When the meet has
already run to its limit, the go can land in the microseconds between two CPUs' limits:
one CPU takes it and goes on, another has given up. The give-up is named
(`overlay_meet`), and a core may stay in the command.

**The rule.** Load an overlay so that every kernel with a part meets the reader well
inside the wait limit (a meet that runs to the limit is already an error).

**The guard.** Every wait is bounded and the give-up names the meet; nothing closes the
window.

Described in [Overlays, the rules](overlays.md#the-rules).

### A part that keeps something from one call to the next

**The hazard.** The entry of a part zeroes the part's `.bss` at every call. A static
variable of a part is zero at the start of every call, and a part holds no state from one
command to the next.

**The rule.** What a part must keep from one command to the next, it reads from the
buffers' own pointers or from the command; it keeps none of it in a static.

**The guard.** Nothing for a static of the program's own. The builder refuses a part that
defines its own copy of the runtime's state (an object the persistent kernel also
defines), because the kernel's copy is the one that counts; the build's 22 constant
tables of the buffers pass when byte-equal to the kernel's. matmul.h's
`throttled_mop_status` (which matmul MOP is programmed) is set unknown in a math part's
copy at entry and in the resident kernel's after the call, so an inline body's
`matmul_block_math_dynamic_throttle` after an overlay call programs its MOP again;
compiled class code never emits that call.

Described in [Overlays, a part](overlays.md#a-part) and
[dynamic handlers as overlays](dynamic.md#handlers-as-overlays).

### What a group's buffers hold when it switches program

**The hazard.** When a group switches program (`run.load`, or a thread's `kmx_load`), the
cores' buffers are set up again for the new program: whatever the old program kept in
its buffers is gone. A command for the old program on those cores is refused afterwards,
and a data command for a program whose load did not run on a core gives up on compute
(`ProgramStart`, where 42).

**The rule.** A program keeps nothing in its buffers across a switch; its buffers are
empty when the load is submitted, and a command names the program its cores hold.

**The guard.** The load waits until every buffer of either program is empty. The host
refuses a command whose group has a core that does not hold its program (`ValueError`,
before anything is sent); in a run loaded with a dict, the dispatcher refuses the same
from any source (`CommandRejected`, reason 13), and a run whose thread loads has the
host's check off. The contents of the buffers are not saved or checked.

Every CPU also forgets which buffers it filled and drained. After a command given up its
kernels clear the buffers they know; with those of the program before among them, a page
count of before the switch was taken for pages left, and the core stopped, math and pack
waiting for unpack for good, which only a reset of the card ended. Unpack now tells them
too when it ends. The test is
[test_give_up_after_switch.py](../../tests/core/native/one_core/test_give_up_after_switch.py):
the runtime's compute kernel, its three CPUs as threads.

Another way to the same stop was a command that was only slow, with the next one queued.
At the deadline its reader left, took the next command and pushed pages into the same
buffer; compute, busy until then, found pages at its next wait and took them for its own.
The clear then counted more pages taken than sent. A consumer's wait now looks at the
abort word after it has found its pages: the next command's can be there only once that
word is set. The test is
[test_give_up_whole_core.py](../../tests/core/native/one_core/test_give_up_whole_core.py):
all five kernels of a core as threads, each way to be stuck, and the values of the
commands after.

Described in [Host API, a group switches program](host.md#a-group-switches-program) and
[Overlays, a group switches program](overlays.md#a-group-switches-program).

### Programs on the same cores built differently

**The hazard.** The parts of a program run on any group's kernels, and the kernels of the
programs that share cores are one build. Programs that differ in compute options,
optimisation levels or the NoC of a kernel do not fit one build, and programs that
declare a buffer index two ways do not fit one layout.

**The rule.** Programs that share cores, and the programs of a dict, give the same
`compute`, `opt` and `noc`, and declare a shared buffer index identically. In a dict
each program's parts are built with its own buffers' format tables, so its buffers,
`unpack_to_dest_mode` and `dst_full_sync_en` may differ from the other programs'.

**The guard.** Refused: in a dict, `run.load` raises `ProgramError` naming the compute
option and both programs' values (`switch_compute_refusal`), or which symbol of the
groups' kernels differs; a list of programs with a buffer index declared two ways raises
`L1LayoutError` with the L1 budget table. Before the guard named the options, a group
switched to a program of other buffers and Dst mode hung its cores (a Wormhole chip).

Described in [Host API, several programs in one run](host.md#several-programs-in-one-run)
and [movement, the NoC of each CPU](movement.md#the-noc-of-each-cpu).

### A writer once over its code memory built again in the same process

**The hazard.** On Wormhole a writer over its 16 KiB at a writer level is built at the
next one ([overlays](overlays.md#transfers-to-and-from-the-host)). The runtime's ELF
cache (tt-metal v0.81.1, `llrt.cpp` `get_cached_binary`) keeps an empty slot for an
ELF whose image it refused as too large, and a later load of that same ELF in the
process waits on it without end: no error, the host at about 1% CPU in the build. Seen
on 2 islands of the mock, when island 1 asked for the build island 0 had found over.

**The rule.** In one process, a program is not loaded again at a writer level it was
refused at; a script that catches a load's refusal does not load that program again.

**The guard.** Refused by name, on both chips: the session keeps, for its process, each
build the runtime refused as an ELF over its region (its programs' keys, the writer
level, near or not: `kernels.over_key`), and a later load that would hand the runtime
that build again is refused before the runtime sees it, with the first refusal's
sentence ("already refused in this process: ..."): a walk goes on to its next level, a
load at the highest level or on Blackhole raises `ProgramError`. Each island's load
also starts at the level the first island kept, the near build too
(`remembered.writer_near`), and a kept near build that is no longer near is refused
before any build. A program the key does not name (no sources of its own) is not
followed.

Described in [overlays, transfers to and from the host](overlays.md#transfers-to-and-from-the-host).

### Formats another program left on the same cores

**The hazard.** In a run loaded with a list, every core holds every program and nothing
runs between one program's command and the next program's: the unpacker's and the
packer's data formats are what the last command left. A program that sets no format
itself (all its buffers of one format, as the runtime's start-up left them) reads or
packs its tiles in the other program's formats. You see wrong values, NaN among them,
and no error: on the card, example 22's Gate after the dense Linear's K split on the
same cores (Linear's reduce leaves the unpacker on float32).

**The rule.** A compute part in a run of several programs sets the formats it relies on
at the start of its command (`reconfig_data_format`, `pack_reconfig_data_format`), or
before each unpack and pack. A group that switches program has no such hazard: its
load runs the start-up again on the new program's buffers.

**The guard.** For a class in the runtime's form: each command starts by setting the
formats of the runtime's start-up on the program's buffers again (two calls on
compute, no cost above the noise on the card). For a hand-written part, nothing: a hand
program in a list must do the same.

Described in [Programs written as classes, the runtime's form](classes.md#the-runtimes-form)
and [Host API, several programs in one run](host.md#several-programs-in-one-run).

### An instruction the Tensix cores lack

**The hazard.** The compiler may emit an instruction a Tensix core does not implement
(float divide and square root among them, a `/` on floats being the usual cause). A core
that meets one stops without a report, and the program ends in a timeout that names no
cause.

**The rule.** Divide by an integer, multiply by a reciprocal computed on the host, or on
the vector unit use a reciprocal with Newton steps.

**The guard.** Refused at the load: `Session.load` disassembles each thread's linked ELF
and raises `km.KernelInstructionError`, naming the thread, the instruction, the function
and the source line, before anything is loaded. About 11 ms a thread the first time a
build is seen; `KMR_INSN_CHECK=0` turns it off.

Described in [Host API, instructions the cores lack](host.md#instructions-the-cores-lack).

### A float's cast to an integer

**The hazard.** In a compute kernel built with `enable_trisc2_rvv`, pack's C++ casts a
float to an integer by `fcvt.w.s` with rounding toward zero asked. The core ignores what
is asked and rounds to nearest: `static_cast<int32_t>(2.75f)` is 3. The vector
conversions (`vfcvt.rtz.x.f.v`) do round toward zero, and without the option the cast is
software and right ([measured](../../experiments/core/pack_floats/README.md)).

**The rule.** `km::whole(x)` of `komorebi/device/core/km_float.hpp`, from the bits. Where
nearest is meant, `__builtin_lrintf`, or `fcvt.w.s` in assembly with `rne`.

**The guard.** Refused at the load with the instructions the cores lack:
`km.KernelInstructionError` names the function and the source line. `KMR_INSN_CHECK=0`
turns it off.

Described in [Host API, instructions the cores lack](host.md#instructions-the-cores-lack).

### A kernel whose stack does not fit

**The hazard.** A kernel's stack room is what is left of its RISC's local memory above
the kernel's own data, not the local memory's size: about 0.7 to 2 KB on Wormhole and 2
to 5 KB on Blackhole. More globals, a deeper call or a handler entered again from inside
itself take it; frames past it write over the kernel's own data, and the core returns
to garbage or never finishes.

**The rule.** Keep large arrays out of frames, and do not enter a handler from inside
itself.

**The guard.** Refused at the load: `Session.load` counts every kernel image's stack from
its ELF and raises `km.StackError` under 16 B to spare, alone and counted with the
overlay parts it calls (an upper bound of the need, named as one); it warns under
256 B ([Host API, a kernel's stack](host.md#a-kernels-stack)).

### A 64-bit division by a value that is not a power of two

**The hazard.** The cores are 32-bit: a division (or remainder) of a 64-bit word by
anything but a power of two compiles to a call of libgcc's `__udivdi3` (or `__umoddi3`,
`__divdi3`, `__moddi3`). That routine costs hundreds of cycles, and it is not
position-independent: it loads its table at an absolute address, so an overlay part
that calls it differs between its two links and cannot be placed. A count that is a
power of two on one chip and not on another moves the call in and out: Wormhole's 12
DRAM banks against Blackhole's 8.

**The rule.** Divide 32-bit words (one `divu`): narrow the dividend where it is known to
fit, or, for a sum of two 32-bit words such as a first page plus a page count, use
`km_sum_divided(a, b, d, &rest)` of `komorebi/abi/km_abi.h`, which divides it with
32-bit divisions only.

**The guard.** Refused at the load with the instructions the cores lack:
`km.KernelInstructionError` names the call (`__udivdi3`), the thread, and the function
and source line that make it, in every kernel's linked ELF. An overlay part's two-link
comparison refuses it too (`OverlayError`, "not position-independent").
`KMR_INSN_CHECK=0` turns off the first, not the second.

Described in [Host API, instructions the cores lack](host.md#instructions-the-cores-lack).

### A wait that never completes

**The hazard.** A wait in a kernel that nothing ever satisfies (a page that is never
pushed, a marker that never comes, a NoC barrier that never clears) holds its core in
the command. Without the guard no one gets it out: the command misses its deadline, the
dispatcher frees it while the core stays in the wait, and the next command to that core
does not run.

**The rule.** The program's waits complete: every page, marker and acknowledgement a
wait names is sent by some core of the same command, on every path.

**The guard.** A switch, `guard` of `km.Program` (and the same keyword at a class's
making), on by default. On, the kernels keep live words, poll each command's abort word
in every runtime wait and time the runtime's NoC barriers: at a command's deadline the
dispatcher reads the group (`run.inspect` does the same on request), the waits return,
the cores leave, clear their pages and take the next command, and a core that cannot
leave is reset. Its cost on one p150a, example 16's empty command in the kernel form: 373
cycles on one core and 301 on 120 cores (1,012.5 against 639 and 1,149.5 against 848),
in the runtime's form 341 and 286, a sum of 16 tiles 250 to 890, and 9,520 B of kernel
text in the kernel form (34,848 against 25,328) and 6,400 B in the runtime's (30,432
against 24,032); the gate class's command of 120 cores is the same within 1 µs. Off
(`False`, kernels built with `KM_GUARD` 0): none of it. `run.inspect` raises naming the
program, the load's log says once that its commands are not given up at a deadline and
that a hang then costs a card reset, a `CommandTimeout` of such a run says that no core
was asked to leave, and the reset lists (`recover=True`) reset only a core whose own
wait limit ended its kernels. Programs that share the runtime's kernels (a list, a dict,
a merge) must agree, else `ProgramError` names two. A program known right takes the rule
on itself.

Described in [giving up one command](runtime.md#giving-up-one-command),
[Host API, `Program`](host.md#program) and
[recovery](../guides/recovery.md#the-ladder).

### A wait or a loop of the program's own that polls nothing

**The hazard.** A program's own `noc_async_*_barrier` calls have no timeout, and a loop
without a limit never ends. A core that is still in a command 20 ms after the dispatcher
gave it up cannot be reached by the give-up; without the dispatcher's reset list the
core ends the run with `KMD_ERROR_DEADLINE`, and a core stuck inside a compute unit needs
a card reset. The runtime's timed wait for transfers to land does not look at the abort:
its wait limit, or the run's stop, ends it, and the run with it. The plain barriers the
compiler writes itself (after the read of a field, a table's page or a word, and before
a written page's place is given back) are ended by nothing but the landing. Waits for
pages, for room in a buffer and for a message leave at the abort and at the stop.

**The rule.** Every wait of the program's own goes through `poll` with the wait limit and
checks the stop flag, every loop has a limit, and a program never waits on a NoC barrier
for an address it has not checked.

**The guard.** A switch, `recover` of `session.load` (on by default): the dispatcher
resets a core still in the command and loads it again from the list it was handed at
the load, and the run goes on. The list costs the load about 4 ms and 68,864 bytes of
the upload region for the map/collect example. Without the list, or for a core stuck in
a compute unit, nothing.

Described in [Tensix runtime, timed waits](runtime.md#timed-waits),
[giving up one command](runtime.md#giving-up-one-command) and
[recovery](../guides/recovery.md).

### A wait whose code is dropped

**The hazard.** `core.poll` returns a code and records nothing. A helper that turns
a timeout into a bare `false` leaves no give-up word and does not set the stop flag:
the other cores of the group go on waiting for the core's part until the command's
deadline, and the deadline's inspect finds the core in no named wait. When the decode
class's qkv hung twice on its q/k roots (2026-11-16, both runs cost a card reset), the
movers' waits in its header polled with no where and dropped the code, so the rows read
only "reader waits in next, unpack waits in cinput": the dropped code made the log
unreadable, it did not cause the hang, whose cause was not found.

**The rule.** A wait of the program's own records its give-up: `core.wait(ready)`, or
`poll` followed by `gave_up(...)` on any code but `kGaveNone`. A copy inside L1 goes
through `km::copy_l1`.

**The guard.** None for a dropped code: the runtime cannot see it. With `core.wait`
and `km::copy_l1`, the give-up names the kernel, the where and the line.

Described in [Tensix runtime, your own waits and copies](runtime.md#your-own-waits-and-copies).

### A page call past its tensor's end

**The hazard.** `km::write_pages` or `km::read_pages` with a range past the tensor's last
page wrote into the DRAM after it (another tensor's, or the allocator's free space) or
read it, and returned true: six cores of a class whose range was one page too far wrote
beyond their tensor with no sign (2026-11-16).

**The rule.** A page call's range lies inside its tensor's pages (an empty range always
does).

**The guard.** Under `KM_GUARD` (the default) each page call checks its range first and
gives up by name (`bad_item` in `pagerange`, the call's last page in the core's live
words), on one card from the session's list of its DRAM tensors and over islands from
the tensor table's entry ([movement](movement.md#a-page-call-past-its-tensors-end)); on
one card a call in pages of its own size (`km::SizedTensor`) is bounded by the tensor's
bytes in each bank too, as over islands by its part's (before 2026-11-19 only by its
total bytes, so 9 pages of 4,096 B on 18 of 2,048 B wrote 2,048 B past it in bank 0). A
class's command is checked on the host at submit and refused with the line and the
rank. A bank range (`km::BankRange`) is bounded over islands by its own entry and on
one card by the bank bytes of the listed tensor whose bank bytes hold its bank address
(before 2026-11-19 it was not checked on one card: 2 pages of 4,096 B from a tensor's
address in bank 0, 6,144 B a bank, wrote 2,048 B into the next tensor). Not checked on
the card: a tensor made while a run is loaded or at a given address and those past
`Session.page_bounds` (none of them is listed); on one card a page call whose tensor
word is no listed tensor's and a bank range whose bank address lies in no listed
tensor's bank bytes are not checked either. A stream's walk is checked once a command, first page to last. A chain's stamps
read-out (`chain_stamps=True`), which writes each core's page of its flat rank, is
refused at submit when its tensor (a0) is not one of the session's or has fewer pages
of 2,048 B than the group's first + count, on one island and on islands; on the card it
is checked on one card only (over islands a0 is a bank address, not a table entry, so
the host's refusal is the check there). Cost: 228 to 704 bytes of text a mover that makes page calls.

### A NoC write from memory the NoC cannot read

**The hazard.** The NoC cannot read a kernel's `static` variable (it lives in the CPU's
local memory). A write whose source is such memory never completes, and the card answers
no host read: it needs a reset.

**The rule.** The source of a NoC write is in L1 (or another memory the NoC reads), never
a `static` or a stack variable of the kernel.

**The guard.** A switch, off by default: building the program with `KM_CHECK_NOC_SOURCES`
defined stops the writing CPU before such a write. It checks the source of
`noc_async_write` and `noc_async_write_multicast` only: another call that writes from a
source (`noc_semaphore_set_multicast`, for one) is not checked. Its cost is not given. A
lookup of a core past the core table is stopped under `KM_GUARD` (the default) too (its
live where word reads `coreindex`).

Described in [Recover from a command that does not return](../guides/recovery.md#when-a-card-reset-is-still-the-only-way).

### The PCIe tile's address on NoC 1

**The hazard.** A kernel on NoC 1 (NCRISC's by default) that writes to the host's memory
with the PCIe tile's coordinates as NoC 0 gives them sends every write astray on
Wormhole: nothing reaches the host, the writes never complete, and a barrier on them
leaves the core running after the stop (the card then needs a reset). Wormhole's PCIe
coordinates are physical, mirrored on NoC 1 (`NOC_X_PHYS_COORD`); Blackhole's are
translated, the same on both NoCs, and mirroring them there is wrong the other way.

**The rule.** On NoC 1, mirror the PCIe tile's coordinates on Wormhole and not on
Blackhole: `km::kPcieEitherNoc` says which, and the Tensix dispatcher's `td::pcie()`
does both. `km::pcie_noc()` gives NoC 0's form, right on Wormhole's NoC 0 and on
Blackhole.

**The guard.** The runtime's host transfers refuse to build on Wormhole's NoC 1 (a
`static_assert` in `km_transfer.hpp`). A kernel's own PCIe address is not checked: the
host sees no event and no transfer, and no error tells you why.

Described in [the host channel](host.md#the-host-channel).

### The first buffer of a launch of your own on Wormhole

**The hazard.** On Wormhole the buffers' base (the L1 after the kernel buffer, 105,824
with the default one) is 32 bytes past a 64-byte line, and tt-metal places a launch's
first circular buffer there. A launch built through `session.launch()` (a host-side
runner of its own, as the test feeder is) that puts a buffer needing a 64-byte line
first gets it 32 bytes off: a dynamic run whose messages' packet buffer sits there gives
up at once (where `align`, `kWhereMessagesAlign`), and a DRAM read into it lands at the
wrong offset. Blackhole's base is on a line, so the same launch works there.

**The rule.** In a launch of your own, put a pad buffer first, on an index none of
yours uses: `pad = -(session.l1_bytes - session.l1()[1]) % 64`, created with
`launch.cb(cores, index, "uint32", pad, pad, first=True)` when `pad` is not 0. The
session's own loads need nothing: their slots come first and end on a line.

**The guard.** The messages' packet buffer is checked by the reader (the run given up,
with the core named); nothing else in a launch of your own is checked. The runtime's
model of the link cores' put queue (`link_queue_at`) counts from 0 on 64-byte lines,
not from this base; it is only compared between islands, never used as an address, so
it is left as it is.

Described in [the L1 layout](overlays.md#l1-layout).

### A small write whose two addresses differ in their low four bits

**The hazard.** A small write between two cores' L1 is silently wrong when the two
addresses do not share their low four bits. A read is the same: a 32-byte
`noc_async_read` from an address 16-byte aligned into one 8 bytes past a 16-byte
boundary landed 8 bytes off (Wormhole, seen once).

**The rule.** Send a small write between two cores' L1 only with `km::small_write`, slot
to slot.

**The guard.** Under `KM_GUARD` (the default) the runtime's own write calls refuse such
a write before anything moves: `km::write_pages` gives up by name (`bad_transfer` in
`pagesource`, at the caller's line) when its L1 source or its page bytes are not a
multiple of 16, and `km::write_l1`, `km::put_bytes` and `km::write_bytes` refuse an
unaligned source as before. A program's own `noc_async_write` is not seen: it stays
silently wrong. With `KM_GUARD` 0 nothing is checked, byte for byte. Its cost over the
size gate's eight programs: 0 to 576 bytes of a mover's text (chain class +576, swiglu
+196, merged class +144, add overlay +124, linear +80; the gate class and the runtime
class 0; the decode 76 bytes less).

Described in [Tensix runtime, what a program may and may not do](runtime.md#what-a-program-may-and-may-not-do)
and [movement, a page write's source](movement.md#a-page-writes-source).

### Stores to L1 followed at once by a send

**The hazard.** A data-movement CPU's data cache is write-through (four 16-byte lines
over all of L1, tt-metal's `cache.h`), so every store reaches L1, and tt-metal states
that a value one CPU writes and another reads needs only the reader to invalidate.
What a send right after a store could miss is a store still on its way out of the
CPU: `invalidate_l1_cache()` is a RISC-V `fence` on Blackhole, and without it nothing
orders the store before the NoC command or the `cb_push_back` register write that
follows. No document states that either can pass a store in flight, and no run has
shown a send carry old bytes. The direction that is documented is the other one: a
CPU that reads by pointer what the NoC or another CPU wrote into L1 must invalidate
first, or it reads a stale line of its cache.

**The rule.** Fence with `invalidate_l1_cache()` between the stores that build data in L1
and the push or the send that hands it on (one `fence`), and before reading by pointer
what the NoC wrote.

**The guard.** Nothing, and no check is planned. A scan of this repository's kernels
(an L1 store through a pointer, then the first `noc_async_write`, `cb_push_back` or
page or byte write of the runtime in the same function with no `invalidate_l1_cache()`
between) finds 125 such sends, 25 of them in the examples, in kernels that run exact: a
source check would refuse working programs or warn on most examples, and it cannot see
the condition, a send passing a store in flight, that would make one wrong.

Described in [Tensix runtime, what a program may and may not do](runtime.md#what-a-program-may-and-may-not-do).

### What the runtime's loop assumes of a body

**The hazard.** The runtime states four more things a body must not do. A writer body
that returns false after anything but a give-up means the group never completes. Compute
runs on three threads, and they must take the same path. The control block is the
runtime's. The compute kernel does not write to the NoC. The page states these as rules
and names no symptom for the last three.

**The rule.** A writer body returns true when it has nothing to report, and false only
after a give-up. Compute branches only on the command and on what `wait_front` returned.
A body writes the control block only through the runtime's calls, and never writes to the
NoC from the compute kernel.

**The guard.** Nothing.

Described in [Tensix runtime, what a program may and may not do](runtime.md#what-a-program-may-and-may-not-do).

### A buffer half with two producers

**The hazard.** A buffer's received counter takes one producer's count. Compute's packer
keeps its own count of the pages it pushed and writes it whole into the buffer's count,
so a half that compute fills in one command and a mover fills in another gets its count
rewound, and a second producer's pages never reach the wait.

**The rule.** A half has one filling CPU and one draining CPU for the whole load. A
stream that compute writes has its own buffer pair, and a mover's halves are its own: no
other code of that mover pushes or pops them while a stream through them is open.

**The guard.** `Program` refuses a half declared twice, and at `load` it reads the kernel
sources: one that names a half in a filling call and a draining call, or two sources that
both fill or both drain one half, are refused (`ProgramError`). Halves named through a
variable, or moved by `km::move`, are not seen. `km::move` gives up (`bad_item`, at
`data`) when a half's roles change within a load. The tile compiler's `emit` refuses a
buffer "pushed by X and Y". A class refuses a `km.cxx` body whose `cb_push_back` names a
buffer the class pushes itself (a stream's, a field's, a write's page), by its name or
the name the body was given (`tile_buffer`); a push through a variable or a helper is
not seen. A body pushes an own field (`km.own(push=...)`).

Described in [Movement, rules for a program](movement.md#rules-for-a-program) and
[Host API, `Program`](movement.md#host).

### Two handlers that give an index other pages on one core

**The hazard.** At shared indices of other pages
([When a class's buffers do not fit](classes.md#when-a-classs-buffers-do-not-fit)) two
handlers' buffers of one call share indices with other pages and page bytes. Commands of
one set of pages overlap on a core as any commands do, but a command of another set
cannot start its lines while the one before still holds pages at those indices.

**The rule.** Commands of handlers that give an index other pages do not overlap on a
core: the reader does not hand such a command on until the writer has completed every
command before and every index of the old and the new set is empty (the packer stores
its counter late; equal counters say the store has landed), then zeroes their counters;
each other CPU sets its own interfaces and its copies of the counters to zero at the
handler's entry. A run that alternates such handlers pays the change at each command
(about 6 µs a command on 12 and on 120 cores,
[example 34](../../examples/34_shared_buffers/README.md)); runs of one set do not.

**The guard.** The reader's wait is timed and gives up as the runtime's waits do, after
the clean-up of the command before. A class with a chain does not take this way.

### A buffer half drained by compute in one command and by a mover in another

**The hazard.** The draining side has the same counter problem as the filling side.
Compute's unpacker keeps its own count of the pages it popped and writes it whole into
the buffer's count of pages freed; a mover's pop adds to that count. A half that unpack
drains on a reduce's root and the mover sends from on the other ranks (a K split's field
of sums, `km::reduce_emit`) has its count rewound at unpack's next pop after the mover's:
the packer then sees pages free that are not, the next sum is sent early (wrong sums, a
different count of wrong words each run), and with the half full the packer's reserve
waits forever.

**The rule.** After a command in which the mover drained the half, unpack adds the
mover's pages to its own count: `UNPACK((get_local_cb_interface(cb).tiles_acked +=
pages))` under the same condition as the mover's send, as the dense project's K split
does (`projects/dense/kernels/split/compute.cpp`, on a rank other than the root).

**The guard.** A class's field reduce adds the line itself (`sent_field_acked` in
`komorebi.dsl.compile.tiles.reduce`; a test checks the generated text). The load's check of sources refuses a half drained by name in two sources, but
not one drained inside `km::reduce_emit`; a hand kernel that does so: nothing.

Described in [Movement, rules for a program](movement.md#rules-for-a-program).

### A plain buffer drained by two processors

**The hazard.** The count above is not a pair's alone: every circular buffer has one
count of pages freed, and each processor that pops it keeps its own running count and
writes it whole into that word. A plain buffer (`km.Buffer`) of a hand kernel that one
mover drains in one command and compute drains in another (or two movers, or a mover
and compute in the same command) has the count rewound at the second processor's pop:
the producer then sees the buffer still full, and its next reserve waits until the
deadline. The symptom is a hang at the buffer's second use, its first use correct.
Found with a hand tree whose writer took a sync page from a buffer that compute took
the block's arrivals from: every first round ran and the second gave up at its deadline.

**The rule.** A buffer has one draining processor (and one filling one) for the whole
load. A second consumer takes its own buffer. Where one cannot, the processor that pops
after the other adds the other's pages to its own count first, as in the entry above.

**The guard.** None for a plain buffer. The load's source check (`check_pairs`) looks only
at the halves of a pair; a plain buffer drained by name in two sources is not refused.

### A chain's input read before it is written

**The hazard.** In a chain, a record's input waits for the marks of the cores that wrote
it. An input that the call before does not write is covered by no mark, and a core could
read a block before it is complete. Over islands a root marks a core of another
island too, by a posted `km::add_word` once its writes are confirmed
([chain over islands](chain.md#over-islands)).

**The rule.** State each such input as an earlier input or an outside tensor, and give
each call the marks of the call before it.

**The guard.** Refused when the chain is made: `run.chain` proves every input and refuses,
naming the call, the tensor, the tile and the core, a core that reads before anything
tells it complete. It refuses an outside tensor that a call of the chain writes, and, over
islands, a gather whose share a root on another island writes. A chain of
a class's handler calls refuses a read of a tensor an earlier call wrote unless the call
marks it `km.past(t)`, which is then proven.

Described in [The chain, the earlier input](chain.md#the-earlier-input-and-the-direct-input),
[what is refused](chain.md#what-is-refused) and
[Programs written as classes, chains](classes.md#chains).

### A chain's read started before its input's marks

**The hazard.** In a chain of a class's handler calls, a read of a tensor that no call of
the chain writes goes before the record's input is marked (prefetch). A tensor that some
call does write, read so, could be read before that call's cores have written it: you
would see stale words, and no error.

**The rule.** Let the build choose: it prefetches only the tensors no call of the chain
writes. State `prefetch=True` on a read only of such a tensor; `prefetch=False` (on the
chain or on a stream) when a read must wait anyway.

**The guard.** Refused when the chain is made: a read stated `prefetch=True` of a tensor
a call of the chain writes, naming the call, the line and the tensor; a handler whose
inline body takes a tensor and states neither `reads=` nor `writes=` (what it reads is
its own C++), and a `kc.Call` among the class's calls (its tensors are names the build
cannot compare). The automatic prefetch is on by default and costs nothing; off, every
read waits for the input's marks.

Described in [Programs written as classes, chains](classes.md#chains).

### A broadcast's handler in a hand-stated chain on more cores than its rectangle

**The hazard.** A core the broadcast's rectangle leaves out returns from the handler
at its first broadcast line (`included()`), and in a chain's build that return skips the
record's end (`km_chain_end`), which counts the record's marks and, at a group's root,
marks the next record's cores. A chain that gives such a handler a group wider than the
rectangle's (the cores between a rectangle's rows) may leave a mark unmade: its readers
would wait for it. Read from the generated text only; no card has run it, so the hang
is suspected, not seen.

**The rule.** A chain does not call a handler that holds a broadcast on a group other
than the rectangle's whole group of whole rows; give such a handler to `run.submit` as a
command.

**The guard.** For a chain stated with a class's handler calls: refused when the chain
is made, by the read under `if b.sender():` ("a read or write under an if on the command's
words"), every cast being one. For a hand-stated `chain.Call` of the same handler:
nothing; the rule is the programmer's.

Described in [Programs written as classes, chains](classes.md#chains).

### A body's reads and writes stated wrong

**The hazard.** An inline body's `reads=[t]` and `writes=[t]` are the programmer's
statement of what its C++ reads and writes in DRAM; a chain describes the call from
them. A body that writes a tensor stated only in `reads=`, or reads or writes one it
does not state, leaves the chain with a wrong description: a call after it can read the
pages before they are written, or an outside input can change while the chain runs.
You see stale or mixed words, and no error.

**The rule.** State every tensor whose pages the body's C++ touches: `reads=` for what
it only reads, `writes=` for what it writes (both when it does both). A tensor in
`reads=` is written by no call of the chain but the one before; one in `writes=[t]`
is read by the next call alone (or state its pages, `writes=[(t, first, pages)]`, which
must be exactly the pages each core writes).

**The guard.** At the build, `reads=` and `writes=` must name tensor parameters the
body takes (refused at the line). At `run.chain`: a taken tensor stated in neither, a
`reads=` tensor that a call of the chain other than the one before writes, and a read
by a later call of a tensor a body writes anywhere are refused, naming the call, the
line and the tensor. That the C++ does
what is stated: nothing (the build does not read it).

Described in [Programs written as classes, a body's reads and writes
stated](classes.md#a-bodys-reads-and-writes-stated).

### A slice of a constant set's words

**The hazard.** `program.gate.args(..., 4)` gives words that carry the constant values
they state, so `submit_many`, `Graph.command`, a stream's submit and a chain's call run
the handler built for them. Words rebuilt as a plain list (`list(words)`,
`[*words]`, an array) carry nothing and mean the defaults, so the command runs the
default set's handler on words laid out for another. You see wrong results, or a
command that reads past its tensors, and no error.

**The rule.** Hand on the words `args` gave, whole; to change one, call `args` again.

**The guard.** The words keep their set and their handler's name through a slice, a
`copy()` and a plain list added on either side. Words of two handlers or two sets
added together, or a set's words repeated, are refused (`ProgramError`, naming the
handler and both sets). A plain list rebuilt from them: nothing, since a plain list
of words is how every caller stated words before constant sets, and it means the
defaults.

Described in [Programs written as classes, a constant parameter of a
handler](classes.md#a-constant-parameter-of-a-handler).

### Unsigned word arithmetic that wraps

**The hazard.** The words of a handler are unsigned 32-bit, as the C++ they become. A
subtraction below 0 wraps to a large word, so `a - b > 0` is true for every `a` and `b`
unless they are equal; and `a or b`, `a and b` of words are a word in Python and a truth
in C++.

**The rule.** Write `a > b` for the comparison, and `max(a, 1)` or an `if` for the
choice.

**The guard.** For a class: refused when the class is made, with the line and what to
write instead. For a hand-written kernel, nothing.

Described in [Programs written as classes, making and calling](classes.md#making-and-calling).

### A stream that is drained but never ended

**The hazard.** A mover that drains a stream compute fills stops when it has taken as
many pages as the end's count says. A stream no line ends has no count.

**The rule.** End the stream: `.end()` on compute's line, or a `with` block, which is
exactly an `.end()` at that place.

**The guard.** Refused at its line when the class is made (a drain of a stream that
neither `.end()` nor a `with` ends above it, and `.end()` twice).

Described in [Programs written as classes, a stream compute fills and a mover drains](classes.md#a-stream-compute-fills-and-a-mover-drains).

### Sets of a handler on one ring, with blocks that do not divide each other's

**The hazard.** A handler's sets compiled on their first use (`km.ANY`) run on the
template's buffers. Several sets with different blocks then use one ring, and its
position carries over from one command to the next. A block is one item, and an item
never wraps the ring's end (`km::item_fits`). If a mover's earlier commands left the
position at a place that is not a multiple of the next set's block, and the block
does not fit before the end, the mover gives up (`move_offer`) and the command misses
its deadline. Nothing is written wrong.

**The rule.** The pages each half takes in a command are a multiple of the largest
block among the sets in use. For example, a command's tiles split by its pattern into
blocks whose count per half keeps every half's position at a multiple of that block.
Or the sets that differ that way are listed at the make, each with buffers of its own.

**The guard.** At the first submit a set is refused when its pages exceed the load's or
do not divide them (so the ring holds whole blocks). The position across commands is
not checked: the rule is the programmer's. The gate's sets (blocks 2 to 16, 64 tiles
a core, `AAAB`) keep every half at a multiple of 16 pages.

Described in [Programs written as classes, a set compiled on its first use](classes.md#a-set-compiled-on-its-first-use).

### A core whose control area is gone in the middle of a run (open)

**The hazard.** On Blackhole, a core of a running program was found with its control
area reading as zeros: no magic, no tag, every live word 0. That is what a kernel leaves
when it runs its own start again and does not get past it: the start zeroes the area and
writes the magic only after its core table is read. It was seen six times, each time one
core, each time a receiver of a broadcast, and only with the reader as it was before the
entry below (its branch predictor on through an overlay load): 3 times in 160 runs of
`examples/17_leader_overlay` at a slot address that stalls. With the reader as it is now,
those 160 runs have no give-up at all, and no such core was seen. What is not known: what
makes the kernel start again.

**What it did.** A give-up resets every core of the command's group that has not left
the command. "Left" was read from the core's live words alone, so a core with no area
counted as having left, was not reset, and kept the stop from returning; every later
open in the same process then failed, waiting for that core.

**The guard.** A core has left a command only if its control area carries the magic of
this run's kernel and none of its live words holds the command. Any other core is in no
known state: the recovery resets it and loads it again, and the timeout names it ("core
N: its control area is not there (no kernel of this run is running on it): reset and
loaded again"). The Tensix dispatcher checks the magic and the run's tag; the X280
dispatcher the magic alone, since it is not given the tag. With the guard, 3 of 3 such
cores in 160 runs were reset and named, the stop returned, and the next open worked.

### An overlay loaded on Blackhole with the reader's branch predictor on

**The hazard.** On Blackhole, a core whose reader (its BRISC) loads an overlay into a
slot could stall just after the load: the kernel does not go on, the dispatcher gives
the command up and reloads the core, and the run goes on. It was seen with
`examples/17_leader_overlay` at a kernel buffer of 192,192 B: with the slots at two of
the addresses tried, 13 and 22 of 40 runs had a core given up; at the other addresses
none. Which addresses fail follows where the reader's code and the slots lie, down to
the place of one instruction. What is known: the fault needs the BRISC's branch
predictor to be on while the slot's new code is fetched and waited for. With the
predictor off from before the first fetch until after the load, 0 of 160 runs at six
slot addresses were given up, where the unchanged kernel beside them was given up in 35
of 80; with it off only from the cache invalidate on, 6 of 40 still were. What is not
known: the mechanism inside the core. No stall of a processor that only follows a load
(the NCRISC, the TRISCs) has been seen; as a precaution against the same unknown
mechanism, their wait for the load (`overlay_follow`) has the predictor off too, from
before the follower parks until 33 instructions after the go or the give-up.

Once, with the reader as it was, a run of that example ended with one wrong result and
no give-up: one command's values on the broadcast's sender, in a process where cores had
been given up and recovered before. It was not seen again in 262 further completed runs
of that reader made to find it (the results of the given-up commands checked too), nor
in 160 runs of the reader as it is now. It is not explained.

**The rule.** A reader on Blackhole loads an overlay with the predictor off:
`load_tile` sets `cfg0.DisBp` (CSR `0x7c0`, bit 1) before its first fetch and clears it
33 instructions after the load, on every way out. The library does this in one
out-of-line function a kernel; a hand-written reader that fetches code into a slot
itself must do the same. The firmware clears the bit at each start of a core, and the
bit read clear on 119 of 119 cores after a run.

**The cost.** About 2 percent a round on that example, which loads an overlay nearly
every round (10.589 to 10.823 µs a round); a program that loads none pays nothing. A
kernel that loads overlays grows by the window: 336 B and 192 B on the two programs of
the bounds check (`experiments/language/bounds`), whose kernel buffers went up to the next
64 B. The followers' window costs no measurable time (example 17 +0.03 percent a round,
`examples/12_overlays`' calls within 0.01 percent) and 32 to 88 B a processor that
follows a load (a TRISC or the writer, on examples 12 and 17); the bounds check's
programs do not grow by it.

## Tile formats and the matrix unit

### A compute loop that does not check the stop word

**The hazard.** A core whose compute unit (the unpacker, the vector unit, the packer) is
still working when its CPUs are stopped is not brought back by a core reset. A kernel
whose three compute CPUs looped over unpack, the vector unit and pack with no check of
the stop word ran the packer's output over the core's low L1, the runtime's flags
included, and the next open failed with `failed to initialize FW`. A compute kernel built
against the wrong buffer formats left the same state. Each time the card needed a reset.

**The rule.** Every loop that drives the units checks the stop word, and a kernel is built
against the formats of the buffers it reads and writes.

**The guard.** Nothing prevents it. After a `km.GridTimeout` the session does not close
the device, and the runtime resets the cores at the process's exit, which clears a stuck
CPU and not a unit left running.

Described in [how reset works, a core stuck inside a compute unit](../concepts/reset.md) and
[recovery](../guides/recovery.md#when-a-card-reset-is-still-the-only-way).

### A value one compute thread decides, steering a branch all three take

**The hazard.** `Compute::reserve_back` is decided by pack alone: on unpack and math it
returns true at once. A kernel that keeps its result in the flag its loops and branches
test (`ok = compute.reserve_back(...)`, then `if (ok)` around a section) lets pack leave
the body at a give-up while unpack and math go on issuing sections that only pack's
`tile_regs_release` frees. They stall inside the compute unit, where no wait reads the
abort word: the dispatcher cannot give the command up, its core reset does not clear
the unit, and the run ends with `km.GridTimeout` and a card reset (2026-11-16, a class's
products, before its compiler kept the reserve pack's own). In a hand kernel's loop of
reduces, `ok = ok && compute.reserve_back(...)` as the loop's condition did the milder
thing: at a deadline give-up pack left the loop a turn before unpack and math, the DST
handshake stayed one off, and every later command's sums came out wrong with no hang
(2026-11-16).

**The rule.** A value only one compute thread knows guards only that thread's calls.
Pack's reserve is held in a flag of its own (`room`) that guards `pack_reconfig_l1_acc`,
`pack_tile` and `cb_push_back` and nothing else; `tile_regs_acquire`, `commit`, `wait`
and `release`, the unpack and math calls and every loop head stay on all three threads,
steered only by what all three see alike (`wait_front`, which unpack tells the others).
The dense project's K split (`projects/dense/kernels/split/compute.cpp`) is the pattern:
`const bool room = compute.reserve_back(...)`, `room &&` on its packs, the push under
`ok && room`. In a loop of turns the loop goes on the reduce's answer, which all three share,
and the pack is `if (ok && compute.reserve_back(...))`.

**The guard.** A class's generated compute follows the rule at every reserve (a test
checks the generated text: the products, the field reduce, a write stream's push of a
copy, of a tile function's result and of a body's tile, a tile or a sum written to a
page, a drained stream and its end). A body on compute that takes a written page gets
its word as pack's (the page's address, 0 once pack's reserve gave up; the address on
unpack and math): the class compiler refuses a body where that word steers a section,
a copy, a product or a way out (`return`, `break`), and lets it guard `pack_tile`. A
body that packs without testing the word packs into a buffer it holds no room in: the
three threads stay in step, and the pages are the given-up command's, cleared at its
end. A hand kernel: nothing. On Wormhole a core whose compute unit such a stall left not
ready is named by the dispatcher at its start and after its reset of the core
([recovery](../guides/recovery.md#when-a-card-reset-is-still-the-only-way)).

Described in [Tensix runtime, giving up one command](runtime.md#giving-up-one-command).

### A merged state read before pack wrote it

**The hazard.** `km.reduce(self.state, ..., combine=MERGE)` runs the MERGE body once for
each arrival, and each run reads the state the run before wrote in place. The state is
written by pack and read by unpack, which share no variable and run apart: unpack can
read the state of a merge pack has not yet packed, and the root's body after the merge
can read it before the last merge. You see a state that misses an arrival, and no error.

**The rule.** The MERGE body hands a token from its pack to its unpack after it writes
the state (an own field `km.own(push="pack")`: pack pushes a page after its packs,
unpack waits for it and frees it before it reads the state), as the attention pass's
bodies do; the body after the merge waits for the last one.

**The guard.** Refused when the class is made, at the merge's line: a MERGE body
that names no own field compute pushes (`kField<Name>` of a field declared
`km.own(push="pack")` or pushed by compute's bodies) has no token, and the refusal
names the merge's line and the first later line that takes the state. That the body
pushes and waits for the token it names is the programmer's (the build does not read
the C++). A sender's push of the state for mover B comes after the body's packs on
pack itself.

Described in [Programs written as classes, a state merged, not
added](classes.md#a-state-merged-not-added).

### A vector word with a destination register of 12 or more

**The hazard.** While `LaneConfig`'s back door is open, any vector word but `SFPCONFIG`
and `SFPLOADMACRO` with a `VD` of 12 or more stores an instruction template and runs
nothing. A clamp against LReg 12 gave NaN at -127.5 and 1.76e38 at -128 on the card.

**The rule.** Only the init's template stores have a `VD` of 12 or more.

**The guard.** Refused at `emit`: the `back-door` check (and `macro-templates`, which
checks that each template a macro runs is the last word of the init to write it) refuse
the header. A hand-written body has nothing.

Described in [Tile functions, what is refused](tile.md#what-is-refused-and-why) and
[checks](tile.md#checks).

### A vector word that reads a product one cycle too early

**The hazard.** `SFPMAD` (and `SFPADD`, `SFPMUL`) takes two cycles. The next vector word
waits for its result by itself, but not where the chip fails to see that it reads it:
`SFPIADD` and `SFPSHFT` with the result as their `VD`; `SFPSWAP` in any mode but the plain
swap; `SFPSETEXP`, `SFPSETMAN` and `SFPSETSGN` that take a register; `SFPCONFIG` of LReg 0;
some modes of `SFPAND`, `SFPOR` and `SFPSHFT2`; `SFPGT` and `SFPLE`. Those run on the value before. Seen on the
card with `SFPIADD`: wrong values, right ones with a word between.

**The rule.** One word, `SFPNOP` if there is no other, between a product and such a reader
of it. In a macro (`SFPLOADMACRO`) nothing waits, and every reader needs the gap.

**The guard.** A tile function: the `mad-reader` check refuses it at `emit`. A hand-written
body has nothing.

From the ISA documentation's `SFPMAD` page, Instruction scheduling; `SFPGT` and `SFPLE`
from tt-metal's `ckernel_sfpu_recip.h`.

### A copy from buffers of two formats

**The hazard.** `copy_init` keeps the unpacker's data format it finds, so a copy from a
buffer of another format is read in the format the unpacker already holds.

**The rule.** A body that copies from buffers of two formats sets the unpacker's format
before each copy (`reconfig_data_format_srca`), and one that packs two formats sets the
packer's.

**The guard.** For a class: it reconfigures the unpack and the pack before each copy,
product and pack when it mixes tile formats. For a hand-written body, nothing.

Described in [Programs written as classes, a body's own buffer](classes.md#a-bodys-own-buffer) and
[products](classes.md#products).

### A float32 operand and a 16-bit operand copied in one tile function

**The hazard.** A float32 tile is unpacked straight to `Dst`, a 16-bit one through SrcA,
each by its own `copy_init`. A copy run under the other kind's setup never marks SrcA
ready while the math waits on it: the core hangs. Before the commit that added the guard
below, one element-wise tile function with a float32 operand and a 16-bit one
(`x * w`, x float32, w bfloat16) hung the core on both chips (a Wormhole chip until the
whole-box reset; a Blackhole card's command timed out).

**The rule.** A body that copies both kinds runs each copy under its own buffer's
`copy_init`, not only its format's reconfiguration.

**The guard.** For a class: the tile compiler writes each copy's own `copy_init` when a
call copies both kinds (exact on a Blackhole card: 3.8e-8 and 4.4e-8 of the largest
value); one kind keeps one setup before the loop. For a hand-written body, nothing.

Described in [The tile compiler](tile.md).

### Buffers of the two exponent families in one kernel

**The hazard.** The unpacker and the packer hold one exponent width for a kernel's
buffers: the B family's 8 bits (bfloat16, bfp8_b, bfp4_b, bfp2_b) or the A family's 5
(float16, bfp8, bfp4, bfp2). A kernel that reads or writes both reads one of them with
the other's exponent: its values are wrong, with no error.

**The rule.** A kernel's buffers are of one family; float32 and the integer formats go
with either.

**The guard.** Refused when the program is made: `km.Program` names one buffer of each
family ("buffer 2 (bfp8) is of the A family ... and buffer 0 (bfloat16) of the B
family"); a class's product of the two families is refused at its line ("its operands
are of one exponent family").

Described in [Tile formats, the exponent families](formats.md#the-exponent-families).

### The A family with an fp32 Dst

**The hazard.** With `fp32_dest_acc_en`, every A-family datum (float16, bfp8, bfp4, bfp2)
arrives in `Dst` 2^-15 too large, through SrcA or unpacked straight to `Dst` (zero reads
2^-15, infinity 65536); an fp32 `Dst` packed to float16 is garbage, and a pack to bfp8 is
all zeros. Even with a 16-bit `Dst`, float16's subnormals become 0, -0 becomes +0, and a
host-encoded A row whose exponent saturated reads as NaN.

**The rule.** A kernel with an A-family buffer computes in a 16-bit `Dst`
(`fp32_dest_acc_en` off), within float16's normal range.

**The guard.** Refused when the program is made ("buffer 3 (bfp4) ... 16-bit Dst"). A
class of A buffers is built with a 16-bit `Dst`, refuses a float32 tile unpacked to
`Dst`, and its tile functions (which run on an fp32 `Dst`) refuse A tiles. The range
is the programmer's.

Described in [Tile formats, the exponent families](formats.md#the-exponent-families).

### A host-encoded block-float tensor compared with the card's packing

**The hazard.** The host's block-float encode (`session.tensor(..., "bfp8_b", "tile")`,
tt-metal's) rounds each datum once, half to even, to its row's shared exponent; the
card's packer rounds twice, ties away from zero. The same values encoded on the host
and packed on the card differ in the last bit of many datums (235, 377 and 244 of 1024
for bfp8_b, bfp4_b and bfp2_b in one test tile) and sometimes in a row's exponent. A
check that compares the two byte for byte fails, and one that compares values against
a host encode sees an error of the format's last bit.

**The rule.** Compare block-float values with a tolerance of the format's last bit, or
make both sides on one side (both packed on the card, or both encoded on the host).

**The guard.** Nothing, and none is possible at the write. Nothing written is wrong:
the host's encode is tt-metal's, bit for bit, and right for its rounding, as the
packer's bytes are for its own. The difference shows only where a program compares
bytes or values of the two, and that comparison is the program's own code, which the
session never sees; at `session.tensor` it cannot know whether the card will later
pack the same values.

Described in [Tile formats, the host encode and the card's](formats.md#the-host-encode-and-the-cards).

### A block-float page packed by hand with a negative zero

**The hazard.** A block-float datum of sign 1 and magnitude 0 (bfp8 `0x80`, bfp4 nibble
`0x8`, bfp2 `0x2`) is read by the card's unpacker as minus the family's largest value:
-inf in the B family, -65536 in the A family, whatever the row's exponent (Wormhole,
one tile of each of the six formats through a copy and through a product). Bytes
packed by a program's own code (random weights, a converter of another tool's format)
that hold the code make a product give inf or about 3e38 where the host reads 0.

**The rule.** Write block-float bytes from `formats.to_bytes` (or `session.tensor`),
which never makes the code, or pass bytes made otherwise through
`formats.bfp_canonical(raw, bits)` first, which makes each such datum a plain zero and
changes nothing else.

**The guard.** A refusal: `session.write` (and an islands session's write, through
it) refuses block-float pages that hold the code, with a `ValueError` naming the tiles
and `formats.bfp_canonical` (`formats.bfp_check`; about 1.5 ms for 4.7 MB of bfp4_b on
the host). `formats.from_bytes` reads the code as the card does, so a check against
the host's decode sees the same -inf. Blackhole's ISA documentation has no BFP table
and Blackhole has not been measured; the guard is the same on both.

Described in [Tile formats, the host encode and the card's](formats.md#the-host-encode-and-the-cards).

### A turned product's weight written without transposed tiles

**The hazard.** A product marked to put its right operand in SrcB (`x @ km.srcb(w)`)
reads W's tiles as the transposes of W's: a W tensor written plainly gives a wrong
product, and a W stored transposed under an unmarked product too.

**The rule.** The tensor a turned product's W is read from is written with
`session.tensor(..., transposed_tiles=True)`, and only such a product reads it.

**The guard.** Refused at the build: the class names the product's line and the tensor
("the product is turned and tensor w is not stored with its tiles transposed", or the
plain one's "is stored"), from the example tensors the class is made with; and refused
at each submit, from the command's tensor at that parameter ("tensor w is not stored
with its tiles transposed, and ... reads it as W of a turned product"). A W a
command reaches other than as a tensor argument is the programmer's.

Described in [Tile formats, placement](formats.md#placement).

### A tile function with a product and an operand copied beside it

**The hazard.** A tile function that holds a matrix product and also copies a tile into
`Dst` (`x * c + (x @ p) * s`, or `(x @ p) * c.row()`) sets up the copy's unpack and then
the product's (`mm_no_mop_init_short`), whose unpack setup replaces the copy's: each copy
then runs the product's unpack, which marks no SrcB ready, while the copy's math waits for
one; and the math takes the copies before the product, the unpacker the product's
operands first. On a Wormhole chip the core hung, its command timed out ("reader waits in
next, writer waits in move" on every core) and the chip did not open again until the
whole-box reset. tt-llk's Blackhole product setup replaces the same unpack setup.

**The rule.** The product and the element-wise rest are two tile functions in two
handlers: the product pushed into a tensor of its own (`y = a @ w`), the rest reading it
as a stream. A body of products alone (`silu(a @ w1) * (a @ w3)`) is not affected.

**The guard.** Refused at the build, on both chips, at the call's line ("rotate has a
matrix product (`@`) and copies x, c, s into DST beside it ... (the core hangs)").

Described in [The tile compiler, a product in the trace](tile.md#a-product-in-the-trace).

### An A-family tile function's values at the 16-bit Dst's edges

**The hazard.** A tile function of the A family keeps its products' sums and its result
in a 16-bit `Dst`, truncated to 11 significant bits: sums above 65,504 read as
themselves up to 131,008 and saturate there (never infinity), values under 2^-14 read
0 (an operand under 2^-14 is 0 from its unpack), and a result above 65,504 packed to an
fp16 tensor reads as infinity or NaN on the host.

**The rule.** Scale an A-family function's operands so its products' sums and its
result lie between 2^-14 and 65,504, or give its result a float32 tensor, or compute
it in the B family.

**The guard.** Nothing.

Described in [Tile formats, the A family in a tile function](formats.md#the-a-family-in-a-tile-function).

### A product's fp32 sum that cancels to one unit below zero, on Wormhole

**The hazard.** On a Wormhole chip, a product instruction whose fp32 `Dst` sum is
exactly -1 in its last place writes -16 units of its exponent instead. The last place is
the 23rd fractional bit at the largest exponent among the instruction's terms, so the
wrong value is about -16 times its largest term. The product's later instructions add
the rest of the sum on top, so one rare value is off by a negative power of two, the
same on every run. No fidelity and neither form of a sum (a float32 field, `Dst`) is
immune. HiFi4 meets it most often: its fourth phase leaves low bits 12 binades below the
first phase's, against 7 binades at HiFi3.

**The rule.** Inspect a clear outlier against float64. A `Dst` that starts at a positive
power of two above every running sum of the product, subtracted afterwards, never meets
it: that is the exact cure, and it costs those binades of the sum's 24 bits.

**The guard.** Nothing. `komorebi.tools.wormhole_products` models a Wormhole product bit
for bit, erratum included.

Described in [Tile formats, the bits a product multiplies](formats.md#the-bits-a-product-multiplies).

### A tile function's sqrt, reciprocal and division outside their domain

**The hazard.** `km.sqrt(x)` is `x * rsqrt(x)` and `km.reciprocal(y)` the unit's
estimate refined by two Newton steps, neither guarded: `km.sqrt` of a negative value,
`km.rsqrt` of 0 or a negative value and `km.reciprocal(0)` (so `x / 0`) give what the
words compute, not the IEEE answer (tt-metal's `sqrt_tile` and `div_binary_tile` test
those cases; the unit program does not). `km.sqrt(0)` is 0.

**The rule.** Give `km.sqrt` values of 0 or more and `km.rsqrt`, `km.reciprocal` and a
divisor values away from 0, or write the guard in the expression (`km.maximum(x, 0.0)`),
or use the inline body of the library's call.

**The guard.** Nothing.

Described in [Tile functions, what a tile function may contain](tile.md#what-a-tile-function-may-contain).

### A float word given a float's bits

**The hazard.** A `scale: float` parameter takes the number and packs its float32 bits
itself. A caller that still passes the bits, as an `int` word took them
(`bits(2.0)`, 1073741824), gives the number 1073741824.0: the command runs and every
value it scales is wrong. A float word that is past float32's range is refused; one
that float32 rounds (0.1) is the rounded value, as a float32 tensor's would be.

**The rule.** Pass a float word the number (`Steps.scale(x, y, 2.0, 2)`); keep bits
for an `int` word whose body reads them.

**The guard.** A value that is not a number, or past float32's range, is refused at
submit, naming the parameter. An int is a number and is not refused.

Described in [Classes, the command words](classes.md#making-and-calling).

## X280 threads

### A thread that never polls the stop flag

**The hazard.** The runtime's stop is a word the cores must poll. A core that never polls
it never returns, its cluster stays stuck, and only a reset of the whole card brings it
back: the host's wait raises `ThreadFailed` (`stuck`) and the next session needs the
reset.

**The rule.** Every loop in a thread terminates: bound it by a count, or poll
`kmx_stop_requested()`. Say where the thread is with `kmx_progress(where)`.

**The guard.** The library's own waits (`kmx_parallel`, `kmx_join`, `kmx_parallel_all`,
`kmx_serve`) end at the thread's deadline, and the stop flag and the deadline are seen
inside library calls. A core stuck outside them: nothing.

Described in [X280 threads, writing one](../threads.md#writing-one) and
[limits](../threads.md#limits).

### A misaligned access in thread code

**The hazard.** A 64-bit load or store into a region at an offset that is not a multiple
of 8, or a 32-bit one not a multiple of 4, is not emulated: the runtime's trap handler
halts the core, and one such load was seen to stall the core with no trap at all.

**The rule.** Use offsets that are multiples of 8 for 64-bit accesses and of 4 for
32-bit ones. `kmx_region` returns 64-byte aligned memory.

**The guard.** Nothing.

Described in [X280 threads, limits](../threads.md#limits).

### A region read or written without the hand-over

**The hazard.** The cluster reads its DRAM bank through its cache, and a NoC write does
not pass through that cache. A thread that reads what the grid or the host wrote without
dropping its cached lines reads stale ones; a dirty line left in the cache and written
back later lands over bytes pushed or fetched since (one once failed the next load's
bank check).

**The rule.** `kmx_invalidate(id)` before the thread reads what the grid or the host
wrote, `kmx_flush(id)` after it wrote what they will read. A push lands on a range that
holds no dirty line, and its receiver invalidates the range before reading it.
`kmx_fetch_clean` is for a range none of whose lines is in the cluster's cache.

**The guard.** The library flushes every region when `kmx_main` returns. `kmx_fetch` drops
the range's lines before the copy and `kmx_store` writes them back first (a sweep, or
`kmx_evict` from 160 KiB on, about 20 µs whatever the range). Otherwise, nothing.

Described in [X280 threads, what a thread can touch](../threads.md#what-a-thread-can-touch) and
[reading and writing another bank](threads.md#reading-and-writing-another-bank).

### A call that belongs to core 0, made on another core

**The hazard.** `kmx_spawn`, `kmx_join`, `kmx_parallel`, `kmx_parallel_all`, `kmx_serve`,
`kmx_port_run` and the ring calls are core 0's. Called from cores 1 to 3, or inside
`kmx_parallel`, they command the library error `parallel` and return `KMX_STOPPED`.

**The rule.** Only core 0 calls them.

**The guard.** The library refuses them with that error.

Described in [X280 threads reference, C](threads.md#c-include-kmxh).

### Events a thread submitted and did not wait for

**The hazard.** The event of a command `kmx_program` submitted and did not wait for is
kept for a later `kmx_poll` or `kmx_wait`, but only the newest 32 are kept; older ones
are dropped.

**The rule.** A program that needs every event takes them inside the call that submitted
the commands (`kmx_wait` each, or `kmx_poll` until `KMX_NONE`).

**The guard.** A stash of 32 events (`KMX_STASH`); beyond it, nothing.

Described in [X280 threads reference, commands to a thread](threads.md#commands-to-a-thread).

### A thread's command taken as done when it timed out

**The hazard.** A command a thread submits to a core group and that does not finish by
its deadline is given up, the run going on: `kmx_wait` returns `KMX_OK` with an event of
kind `KM_EVENT_TIMEOUT`, not `KM_EVENT_DONE`. Before 2026-11-16 such a command ended the
whole run.

**The rule.** A thread checks each event's `kind` before it uses what the command
wrote.

**The guard.** `kmx_load`, `kmx_fetch` and the other calls that wait for their own
command return `KMX_BAD` on its timeout; a raw `kmx_wait` returns the event as it is.

Described in [X280 threads reference, what the host sees](threads.md#a-thread-in-a-run-of-several-programs).

### A tell taken for a message

**The hazard.** A tell overwrites the line it lands in: a side that looks less often than
the other tells sees only the newest, and the tells in between are lost. Tells to a core
that is not running a command that looks for them stay in the line, and the core's next
look sees one if it is newer.

**The rule.** Tell what a newer tell replaces, and use ask and answer, paired by sequence
number, for what must not be lost. One kernel of a Tensix core sends on its port, never
both; an X280 core sends only to the cores it serves; tell a core only while it runs a
command that looks for it.

**The guard.** An ask and its answer are paired by sequence number, one ask outstanding
at a time. For the rest, nothing.

Described in [Ports, X280 ports](ports.md#x280-ports) and
[X280 threads, X280 ports](../threads.md#x280-ports).

### Globals and libc in a thread's image

**The hazard.** The image has no `.bss` and links no libc. A global without a non-zero
initialiser, or a struct assignment or a large zero initialiser that the compiler turns
into a `memset` call, does not link.

**The rule.** Give each global a non-zero initialiser and
`__attribute__((section(".data")))`, and write no code that needs libc.

**The guard.** The build refuses: the image does not link.

Described in [X280 threads reference, the image](threads.md#the-image) and
[writing one](../threads.md#writing-one).

### A class's command from a thread on a tensor other than the make's

**The hazard.** A handler's function in a class's thread header writes the address of
the tensor the class was made with into each tensor parameter's word. A thread that
means the command for another tensor gets the make's tensor: it reads or writes the
wrong pages, and nothing fails.

**The rule.** For another tensor, give it at the make in `thread_tensors=` (it joins the
load's words) and fill the command with `<function>_with(...)`, which takes each tensor
parameter's load-word place; or make the class with that tensor.

**The guard.** `<function>_with` returns `KMX_BAD` for a tensor of another kind than the
make's (page bytes, format, layout or place), and takes its pages words from the named
tensor. A word set by hand after either function (`command->a<n>`) is not checked.

Described in [classes, X280 threads](classes.md#x280-threads).

### An X280 clock above the default under matrix load

**The hazard.** At 1,750 MHz the card lowers its core voltage when the Tensix grid is
under full matrix load, and the X280 side loses loads: the dispatcher trapped in 9 of 18
such runs.

**The rule.** Keep the session's clock at its default of 1,350 MHz, or one of 1,000,
1,250 and 1,500.

**The guard.** A switch, `pll_mhz` of `Session`: 1,750 is an opt-in and never the default,
and safe use is the caller's claim. What the default gives up: a host-fed command at
depth 16 costs 1.228 µs at 1,000 MHz and 0.726 at 1,750.

Described in [Host API, `Session`](host.md#session) and the README's
[sizes](../../README.md#limits).

### A dispatcher image from before the state tail's flush

**The hazard.** A dispatcher image from before this version leaves dirty lines of its
state area in the X280 cache, and they can land once over a tensor of the next session on
that card: a result silently wrong, once.

**The rule.** Rebuild the image (`python -m komorebi.device.native`); on a card such an image ran
on, reset the card once, which clears the lines.

**The guard.** Nothing for lines an older image left. The current image flushes its whole
state area and tail at every exit and drops them from the cache at its start.

Described in [recovery, when a card reset is still the only way](../guides/recovery.md#when-a-card-reset-is-still-the-only-way).

## Islands and links

### A page read with tt-metal's own call

**The hazard.** A page read through `noc_async_read_page` reads its own island's DRAM
only. A kernel that calls it, or builds a tensor's address itself
(`InterleavedAddrGen`), works on one card and reads the wrong pages over islands.

**The rule.** A kernel reads and writes a tensor's pages through `km::read_pages` and
`km::write_pages` (and the byte calls), with the tensor as a `km::Tensor`.

**The guard.** Refused at a load of islands with the tensor table: a program whose reader
or writer source, or a file it includes by a quoted path beside it, names one of these
calls (comments and strings aside) raises `ProgramError` with the file, the line and the
call to use. A line that says `// km: own island` (the call means the core's own
island's bank) passes, as does every line of a program built with
`Program(own_island_pages=True)` (the marker's variant, for a whole program), and the
load's log counts those lines; the marker on a line with
no such call is refused too, naming the line. A call made through a macro of an included library, or
an address built without these names, is not seen. On one island nothing is looked at.

Described in [Islands, a kernel's page reads and writes](islands.md#a-kernels-page-reads-and-writes).

### A class's group across an island's edge

**The hazard.** A rectangle that fits one island (with no `rect=`, an island's rank
cores) is each island's own, so a handler that reads `self.x` or `self.y` on a group
that spans two islands gives the second island's ranks the first's places: two cores
write the same page and another stays unwritten (120 ranks across the edge wrote 118
pages, 2026-11-16).

**The rule.** For places across the edge, make the class with a `rect=` taller than
island 0 (one rectangle over the islands) or give `km.UPTO(rect=)` a rectangle that runs
on to the next island: `self.x` and `self.y` are then places in the whole rectangle.
`self.rank` and `self.size` are the group's and `self.core` the flat rank, so a class
that works by them is exact across the edge, and so is a reduce in groups of S
(`km.reduce`, `km.all_reduce`) whose group spans islands.

**The guard.** A broadcast's command whose group is not its rectangle's is refused at
submit, naming its line. A handler that reads `self.x` or `self.y` and no broadcast is
not checked: its group may be any.

Described in [Islands, classes on islands](islands.md#classes-on-islands).

### A float reduce whose group spans islands

**The hazard.** A reduce in groups of S (`km.reduce`, `km.all_reduce`) whose group spans
islands folds each island's part and then crosses once, so its float sums are added in
another order than one island's tree and may round differently: the decode layer on two
cards with groups of 15 across rank 118 had 996 of 65,536 output words differ from one
card (the largest 0.0065 relative; an example, not a bound).

**The rule.** Where words must equal one island's, place the groups so none spans an
island's edge (start the command so an island's first rank begins a group), or reduce
integers or with an exact combine.

**The guard.** None: the result is a correct sum in another order.

Described in [Islands, classes on islands](islands.md#classes-on-islands).

### A put that is never waited for

**The hazard.** `km::put_bytes` of a page another island holds appends a record to the
CPU's batch, which is sent only when the next record does not fit, when a record is for
another island, or at `km::put_wait`. A batch left by an earlier command is dropped. Two
puts to the same bytes from different cores have no order.

**The rule.** End each command that puts with `km::put_wait`, or use `km::write_bytes`,
which waits. Keep `source` until its write is done when the page is this island's. Two
cores never put to the same bytes.

**The guard.** Under `KM_GUARD` (the default) over islands, a reader or writer whose
batch of the command is still unsent when its body returns gives up by name before
the command ends: `bad_transfer` in `putunsent`, "handler H left a put batch unsent at
its end (no km::put_wait): its bytes were not written"; the command is given up at its
deadline and the run goes on. A batch left any other way (a body that does not return
through the worker) is found at the next command's first put, which gives up the same
way, naming "an earlier command". A put to this island's own page (a NoC write the
command does not wait for), `source` reused early, and the order of two cores' puts:
nothing. A range that leaves its page, or an offset or a byte count that is not a
multiple of 4, or a `source` whose low four bits differ from the offset's, is refused
(`bad_transfer` at `ask`). With `KM_GUARD` 0 nothing is checked.

Described in [Islands, a kernel's page reads and writes](islands.md#a-kernels-page-reads-and-writes).

### A collective given up mid-way

**The hazard.** A collective over islands (`km::all_reduce`, `km::reduce_to`,
`km::all_gather`, `km::broadcast_from`, or the host's `run.` calls) given up mid-way
leaves its tensors NOT WHOLE: some pages already summed or copied, others not, the
copies of the islands no longer the same. A reduce's partials are then half summed and
a second reduce over them adds wrong numbers. It also leaves each leader's counts
table counting pages that were sent for it and never taken off, which would let a
later collective of that leader go on before its pages came.

**The rule.** After a collective is given up, write again, from the host, every tensor
it was reducing, gathering or broadcasting, then call `run.clear_collectives()`,
before any other collective. The clear waits for every command, then waits until no
line is anywhere in the links and sets back every rank's page ports (below), then
raises every core's generation. It does not restore any data: it only says the
tensors are whole again.

**The guard.** Each core holds a generation in a DRAM page the host reads and writes (1
at the load). A command's leader reads it as its collective begins:
- A leader that gives up inside a collective writes the generation into its mark. Its
  next collective, the ones already queued behind too, gives up at once, by name ("a
  collective was given up on this load and the host has not yet cleared it; the tensors
  it was reducing are not whole: write them again, then run.clear_collectives()").
- The first collective a leader leads under a new generation starts its counts table
  at 0.

The meeting and release words need nothing: they hold markers of their command, which
no later command's marker equals. The page ports are set back when the command is
given up (its page lines settled).

**The host's collectives.** An older rule of the dispatcher applies to them: only a
program's handler (1 to `KM_HANDLER_USER_MAX`) may be given up at its deadline, the
run going on. A command of the runtime's handlers is never given up there; one that
reaches its deadline ends the run. `run.all_reduce()`, `run.reduce_to()`,
`run.all_gather()` and `run.broadcast_from()` are such commands (the service overlay's
REDUCE and GATHER). Queued after a give-up and before the clear, their leaders refuse at
once, but the other ranks have met and wait for them, so the command would reach its
deadline and end the run. So once the host has seen a command given up at its deadline
on a load whose movers call a collective, these calls are refused at the call, before
anything is queued, in the same words, until `run.clear_collectives()`. The refusal
names each leader marked under the generation, earliest stage first: the stage it had
reached, its give-up's code and wait, and the command's sequence, kept in its generation
row with its mark. It does not say which leader began it: at a deadline every leader
gives up together. A program's own handler is not refused at its submit, since the host
knows per load, not per handler, which handlers call a collective; its leaders refuse
on the device, after the deadline's wait.

One gap stays: a host collective already queued when the give-up comes, or queued
before the host has read the give-up's event, falls under the older rule and ends the
run.

**The links before the raise.** A collective's page lines into another island's copy
(its tree's shares) are not among the lines a give-up settles: the settle waits only
for a CPU's own page reads and puts. A share's line still in a link core's queue, or
in a relay island's forward room, when the collective is given up is served after it,
adds its pages to the far leader's counts table and its confirmation to the sender's
page port. Landing after the raise, it would be taken by a later collective for its
own, which would go on before its pages came. So the clear, with nothing running,
decides from counters that no line is anywhere in the graph before it raises:
- **READ.** Every link core of every island writes its words that count lines (a
  QUIET command of the link service, `KM_PAGES_QUIET`), and every rank its CPUs' own
  put words (ENTRY with `KM_ENTRY_QUIET`). The host checks, over every link core:
  each queue's lines numbered are each page CPU's lines taken; the put lines a link
  core sent across are the arrivals the link core across took, and none of them is
  pending there (an arrival leaves once its pages landed and its confirmation went
  out); the gets it sent across are the gets the far page CPUs answered; each ring's
  words written are its words sent; each far place's lines sent are its credits back,
  none with pages counted; each forward room's packets sent on are its credits back
  and its packets landed are its packets passed on; and on every rank each put line
  numbered is confirmed (the confirmation itself landed). The graph is quiet when two
  READs in a row read the same words and all of them balance. Nothing assumes a line,
  a ring or one hop.
- **SETTLE.** Then every rank sets back its page and put ports, so a confirmation
  counted after its command's own settle leaves no surplus. Each leader's counts table
  starts at 0 at its first collective under the new generation, after the raise.
- **The limit.** A rank whose own line was held when its command was given up is
  still settling it and takes no command: the READ waits for it (see below, a
  runtime command to a core still settling). Not free within the clear's `timeout`,
  the clear fails by name (the island, the cores that did not take the probe and
  where each waits): no rank is settled, the generation is not raised, the host's
  collectives stay refused, and the run goes on; call the clear again once the line
  passes. Then the host reads again until the `timeout`. A line that never balances
  (held or lost, or a number handed out whose line was never written) fails the clear
  by name, with the island and link core or the rank and the counts that differ, in
  the same way. Such a load cannot be made safe: load it again.

How long a clear takes: about two READ passes when nothing is held, and up to a
core's wait limit when a line is held, since the settling core takes the READ only
when its line passes or its own wait ends. When a link core's own wait ends, the next
command to it ends the run by the older rule (a link core has no reset list); a rank
whose wait ended is reset and loaded again at the next give-up of a command to it,
when the load kept its reset lists.

The READ and the SETTLE are built only into a load with links whose movers call a
collective (`KM_COLL_QUIET`, from the same scan of the movers as the refusal); on any
other load the clear waits for every command and raises the generation, and its
kernels carry none of them.

The landing of a get's pages is known only to the asker's own count: the get's line
is counted above (sent across against answered), and its pages are covered by the
asker's settle, which waits for its flight. Not covered: the deliveries of dynamic
runs and the message links, which have their own confirmation path and carry no
collective. A load without links (one island) only raises.

Described in [Islands, collectives across islands](islands.md#collectives-across-islands).

### A runtime command to a core still settling a given-up command

**The hazard.** A core leaves a command given up at its deadline at once, but before
it takes the next one it settles: a consumer clears its buffers, and on a load with
links each CPU waits for its own page lines and puts to be confirmed. Those waits
are bounded only by the load's wait limit, and the core takes no command meanwhile.
A runtime command (a tensor's read or write, a load, the pages' commands, ENTRY, a
host collective) is never given up at its deadline, so one sent to a core still
settling ends the run, even though the run would have gone on. `run.drain()` waits
only for the host's commands, not for the cores.

**The rule.** After the host has seen a command given up at its deadline, no runtime
command goes to cores that are not known free.

**The guard.** From a give-up the host has seen (on any island of a run over
islands, since a settle waits on the islands its lines crossed to), every runtime
command first sends a NOP to the cores it addresses, again while the NOP is given up
at its deadline, until one completes; those cores are then known free until the
next give-up seen. A NOP is a program's command: given up, the run goes on. The
probes' give-ups are not the user's: the run forgets them, and they are counted apart
from the give-ups that refuse the host's collectives. The probes take the command's
own time (its timeout, else one load deadline; within `run.clear_collectives()`,
the time left of the clear's timeout); not free in that time, the command
is refused by name before it is sent, naming the cores that did not take the probe
and where each waits, and the run goes on. Nothing is sent while no give-up was seen.
The refusal of a host collective reads its leaders' rows within one deadline; when a
core is still settling it names the islands that gave up and says the leaders were
not read. A core whose own wait ended while it settled is the older rule's end, not
the probe's: a rank is reset and loaded again by the probe's give-up (with the load's
reset lists, the default), said in the session's log with the cores named, since its
state started again; a link core keeps no reset list, so the probe turns late and the
run ends, and the command's error names that core and its wait. A rank on a load that
keeps no reset list (a card split into islands) is not reset: the probe sees it ended
and stops at once, and the command fails naming it; that load cannot go on with it.

### A NoC write of a hand kernel to a core of another island

**The hazard.** A NoC address made with tt-metal's own `get_noc_addr(x, y, address)`
reaches a core of the kernel's own card only. On two cards a write to coordinates
meant for the other card lands on this card's core with those coordinates; on a split
card it reaches the other island's core outside the links' order.

**The rule.** Reach another island's rank only with the km calls (`km::write_l1`,
the page and byte calls, the ports); make a core's address with `core.core_noc(index,
address)`, `index` a core of this island's table.

**The guard.** Under `KM_GUARD` (the default) `core.core_noc` stops the CPU before it
makes the address when `index` is past the core table or names no core (live where
`coreindex`; the host's time-out names it). An index inside this island's table, and a
raw `get_noc_addr`: nothing.

Described in [Islands, a kernel's page reads and writes](islands.md#a-kernels-page-reads-and-writes).

### A put given up after it reserved ring slots

**The hazard.** A putting core that gives up after it reserved slots in a page CPU's ring
leaves them unfilled. The ring sends in order, so it stays stopped there: later puts
through it do not go.

**The rule.** Treat a give-up of a put as the end of that load of the program: the
stopped ring is cleared by the cores' recovery or by the next load.

**The guard.** Nothing at the call.

Described in [Islands, pages across a link](islands.md#pages-across-a-link).

### A message writer's give-up while it reserves outbox room

**The hazard.** A core sending messages to another island reserves positions in its link
core's outbox. If it gives up before the outbox had room for them, or before the
reservation's answer came back, the positions stay unfilled. The link core sends in
order, so after its wait limit it gives up there (`link_gap`) and that link's service
ends for the load. A give-up after the room was found marks the positions, and the link
core passes them.

**The rule.** Treat such a give-up as the end of that load of the program: the next
load starts the link's service again.

**The guard.** The link core's `link_gap` give-up names the place it stopped.

### A page call across given up with its lines still out

**The hazard.** A get or a put across a link names its pages in a line that a link core
serves later, from the asking core's L1 (a put) or into it (a get), and counts at the
CPU's page port. A command given up at its deadline while such a line is out leaves it
behind. The page's buffer is then cleared and reused while the link core may still read
or fill it, so another island's tensor or this core's next page may get wrong data.
The port's count and the put's confirmation words are left as the given-up wait had
them. A line number taken from the link core and never written stops every later line
through that link core.

**The rule.** Give a command that crosses a deadline its lines' service can meet. Treat a
given-up command that crossed as a fault of the load, not as an ordinary miss.

**The guard.** Under `guard` (the default), the given-up command's end on each reader and
writer first waits, bounded by the wait limit, until every line that CPU sent was
served. The pages stay in their buffers meanwhile. Then the page port's count and
want and the put's confirmation words are reset for the next command. A line not
served in time stops the core, so its buffer is never reused, and the row names the
command, the island, the first page and the pages left. A line number taken and never
written is named too ("took line N of the link core toward island I and never wrote
it"). The stop then ends: its EXIT, waiting for cores that ended by their own give-up,
is left done, and `run.stop` raises naming them, not a time-out. With `guard=False`, the
six ask waits watch only the stop flag, not a deadline: a command whose line is never
served stays in its wait until `run.stop`. Nothing is waited for or reset after it, and
the load's log says once that commands are not given up. Such a load is warned, not
refused: guard off is the programmer's choice on islands as on one card.

Described in [Islands, pages across a link](islands.md#pages-across-a-link).

### A DRAM address built for one NoC and written through the other

**The hazard.** A DRAM bank has a different NoC place for each NoC. A write through NoC 0
to the place built for NoC 1 completes, but its bytes are not seen in the page meant.
Until 2026-11-17 (a past defect, fixed), a command's page put two links away on a split
card with two wires a pair was built by a CPU on NoC 1 and written by the forwarding CPU
on NoC 0: its pages went to the right bank's NoC 1 port at the right offset (translated
18-22 where 18-23 was meant, for bank 7) and were lost. A card probe of that write over
every bank changed neither the page meant nor any of six tensors allocated next to it,
so no other tensor of the island was seen to take them.

**The rule.** A kernel builds a DRAM address for the NoC of the CPU that issues the
write.

**The guard.** In the runtime, one name (`kForwardLink`, `forward_noc`) gives both the
forwarding CPU and the NoC its packets' DRAM addresses are built for. A program's own
write with an address built for the other NoC is not seen.

Described in [Islands, pages across a link](islands.md#pages-across-a-link).

### Two islands' batches on one landing page

**The hazard.** A `km::put_bytes` batch lands on a page of its holder's DRAM before the
holder writes its records. Until 2026-11-17 (a past defect, fixed), that page was
chosen by the holder and the putting CPU alone, and the CPU numbers repeat on every
island: two neighbours of one holder whose same core and CPU sent batches at once
wrote one page, and one batch's records were never written while the command ended
exact. On a split card's 2 x 2, 16 ranks of islands 1 and 2 putting toward island 0 at
once lost words in every one of 1,000 rounds (6,042 of 13,952 in the first).

**The rule.** A landing page belongs to one holder, source island and putting CPU.

**The guard.** In the runtime, the source island is part of the page
(`n * n * 512` pages of 2 KiB on each island), and a session whose DRAM cannot hold
them is refused by name.

Described in [Islands, a kernel's page reads and writes](islands.md#a-kernels-page-reads-and-writes).

### Pages crossing between two cards beside heavy copies in DRAM (open)

**The hazard.** Two Blackhole cards can hang when pages cross between them while the
other cores copy from DRAM to DRAM as fast as they can. No kernel is at fault and no
wait names a cause: the network on the chip (the NoC) stops moving. The time-out that
follows reports ordinary commands, a copy among them, with "cores: none named" or cores
that wait for data. Met and measured on 2026-12-25, both ways at once: on each card one
core asks its link cores to carry 288 pages of 4 KiB from this card's DRAM into the other
card's, and 117 cores copy 16 MiB from DRAM to DRAM, again and again. `session.cross` and
`km::read_pages` of another island's pages have the link cores read DRAM the same way;
they were not measured beside such copies.

| What ran, 10 s at most | Rounds |
|---|---|
| both together | hung after 15 |
| both, each link CPU held to 3 open reads of 4 pages | hung after 171, 18 and 3 (three runs) |
| so held, the copies alone | 36,156, every page right |
| so held, the crossing pages alone | 44,397, every page right |

What the NoC's own counters showed in the two hangs after which every core, DRAM and
Ethernet tile was read: NoC 0 is empty on both cards and so is NoC 1 of one card. On NoC
1 of the other card, DRAM tiles owe answers to the link cores' reads; in the hang of the
load above they also hold writes of the copying cores that arrived in part, and nearly
every core has one write it cannot send. Either card can be the one. The size of a link
CPU's buffer and the number of reads it keeps open do not decide it: with fewer open
reads a milder load ran 29,500 rounds and the load above still hung. The cause is not
known.

**The rule.** Do not run both at full rate: let the crossing finish before a large copy
starts, or the copy before the crossing. Give every command a deadline and every wait a
time-out, so that a hang ends as an error. That does not save the run: in each of these
hangs the kernels did not return after the stop, so the process has to end, and the cards
were reset before the next one.

**The guard.** None. A deadline names the commands that did not finish, not this cause.

Described in [Islands, pages across a link](islands.md#pages-across-a-link).

### A line read across as it lands

**The hazard.** A link core's lines (an ask, a put, a far or a delivery line, 64 bytes)
are written into their slot by a NoC write while a page CPU on the pair's other link
core may read the slot across the NoC, and a copy read so need not be one line: the torn
copies seen held the new line's first and last 16 bytes around the old line's middle
(the line 32 asks before, in the same slot); the width a write lands in is not
documented. Until 2026-11-17 (a past defect, fixed), a line was taken when its first and
last words both held its number, so such a copy was taken: that CPU's share of the pages
went to the old asker's core, into the buffer address the old line named, and added 1 to
its port. A page could so land in another asker's buffer, a wrong word there if that
buffer was already in use again. On two cards, a two-page far read of the decode's X
(one page from each of two page CPUs) then waited for its second page until its command
was given up: about one process in two of a two-card PagedLayer chain (a diagnostic
build of the hunt counted 2 to 6 torn copies a process; the runtime reads a torn copy
again and counts nothing).

**The rule.** A line is written whole and read whole: no program writes into the link
service's slots.

**The guard.** In the runtime, a line's last word is its number folded with every other
word (1 to 14, each added by exclusive or, then a product and a shift), and every reader
takes a line only when that word checks, whether it reads across or in its own L1; a copy
with any one word old always fails it and is read again, as a line not yet landed is
(with several words old, it passes by chance once in some 2^32 copies). Until 2027-01-03
each word was only rotated by 5 before its exclusive or. Two old words then cancel where
the one's difference is the other's shifted, and a line's middle 16 bytes hold both a
count of pages and an address, which in tensors side by side grows with it. Such a copy
passed once in some 500,000 puts of mixed sizes between two cards: a page CPU sent the
older line's share (128 pages of 512 were to be its own, it sent 32, and the put was
given up after its time limit), or its pages to the older line's address, which nothing
told. A line changed in place (a
put confirmed with no page, a far line spoiled or done, a delivery's pieces) is sealed
again. A packet of commands across (128 bytes, the X280 dispatchers' link) carries its
number in every 16-byte row that holds words, and the link core that sends it and the
far dispatcher take it only when every row shows it. The cost on two cards: PagedLayer's
chain at k = 1 in bfp8_b takes 16,104 us against 14,856 (8.4 %), its far asks being in
series on the link cores.

Described in [Islands, pages across a link](islands.md#pages-across-a-link).

### A card opened alone in a process that opened a mesh

**The hazard.** Closing a session of several cards leaves tt-metal's context set up for
the process. A later open with other parameters in the same process, such as one card
with its default kernel buffer, re-initialises that context. The re-initialisation
covers every card the process's driver opened, not only the one asked for. Once (2026-11-16, a
one-card open of card 0 after cards 0 and 1 as a mesh), that open timed out waiting for
the Ethernet core 27-25 to become active ("try resetting the board"). The process then
crashed at exit, and both cards refused every later open, in fresh processes too, until
a board reset. A process that closes a mesh and exits has never shown it.

**The rule.** One process opens either cards as a mesh or a card alone, never both. Run
the other kind in a new process.

**The guard.** A refusal at open (`KomorebiError`, "open it in a new process"), for a
card alone after a mesh and for a mesh after a card alone, before any device call.

Described in [Islands, the session](islands.md#the-session).

### An island's part waited for before the other islands' parts are stored

**The hazard.** A command reaches its card only at its run's `store()` or at a wait on
it. If parts of one exchange are queued on each island's own `Run` and the first is
waited for, the other islands' parts reach their cards only after that wait ends. The
waited part's cores then wait for pages or confirmations that cannot come, and give up
at their limit. Seen 2026-11-16 in a two-card layer driven by hand: island 0's leader
always gave up, island 1's always finished.

**The rule.** Store every island's part before waiting for any of them.

**The guard.** `IslandRun.submit` queues a command's parts unsent; `IslandRun.wait` and
`send` store every island's queued commands together, and so do the session's waits on
some islands only (`wait_together`, a write or read through one island's run, the table
row of a tensor made while a run lives): a command queued before them starts on every
island it touches. Commands queued on `run.island(i)` and waited for one island at a
time are the caller's to store first (`run.send()`).

Described in [Islands, the session](islands.md#the-session).

### An X280 rank's give-up in a run across islands

**The hazard.** An X280 rank that gives up in a dynamic run whose group spans both
islands (`KMX_GAVE_*`: a forward or send to a rank no core has, an inbox without room
within the wait, a far ring place unconfirmed, the stop) ends the run at once with
`MessagesGaveUp` naming the X280 rank (the dispatcher reads the ranks' lines every
pass). The runtime's stop that follows reached the ranks on X280 cores 1 to 3 while
they still ran, and core 0, which returns from its wait for them at once on a stop,
cleared the thread's windows; a rank then wrote its stopped status line through a
cleared window, faulted and never returned. The X280 then stayed unusable until a card
reset (`tt-smi -r`): a later load failed ("X280 boot_tiles failed"), the next session's
open too ("X280 runtime not ready (reset_required)"). The same can happen to any stop
that reaches ranks 1 to 3 before the run's end does, on one card too.

**The guard.** At a thread's exit core 0 clears its windows only after cores 1 to 3
have left their service, waiting 2 s at most; a rank's status line and far line are
not written through a cleared window. A core that has not left by then is named in
the thread's result (`stayed`, error `stayed`) and the windows are left open, so the
runtime's close names the core still running, and the error raised says so ("the X280
runtime could not restore its clusters at the close; the card may need a reset: ...").
On cards 0 and 1 (2026-11-18): a forced X280 rank give-up across both islands raised
`MessagesGaveUp` naming the rank, both closes restored their clusters, and a second
load in the same session ran to its end; a host abort mid-run on one card and across
closed clean and a new session ran.

**The rule.** In a run across islands an X280 rank forwards and sends only to the
ranks the run has, and tests each call's result.

Described in [Dynamic handlers, X280 ranks](dynamic.md#x280-ranks).

### A given-up command's report that names another command's records

**The hazard.** When a command of a run over islands is given up, the host reads each
other island's dispatcher's last timeout block and keeps it when its group is this
part's, without checking which command the block belongs to. A dispatcher keeps only
its last timeout, so when a command queued behind on the same group is given up too
(a refused second collective), the report of the first can name a leader's record of
the second ("refused (stale)"). Seen on 31 Wormhole islands (2026-11-20). The result
words and the run are not affected: only which command the report says.

**The rule.** After two give-ups on one group in a row, take a far leader the first
report names as possibly the second command's.

**The guard.** None yet.

### A give-up over many islands that takes seconds

**The hazard.** On a give-up event each island's run reads the inspect block of every
other island's dispatcher, about 10 ms a read. Over 31 Wormhole islands a reduce given
up at a 0.5 s deadline took 10.5 s from its submit to the raise of
`run.clear_collectives()`, 9.7 s of it in those reads (31 x 30); over two islands,
0.54 s (2026-11-20). The run goes on; only the host's time is spent.

**The rule.** Over many islands give a command's deadline room for this, and do not
count a give-up's time as the card's.

**The guard.** None yet.

## The host

### A process that leaves the card half closed

**The hazard.** The X280 runtime must be closed while the device is open. A process that
ends with it open leaves its programs running on the X280, and a process killed with
SIGKILL cannot close anything; one that closes the device first can leave the card
needing a reset.

**The rule.** Close the session; with `device=`, close the session before the device.
One process holds a card from its first open until it exits.

**The guard.** The session closes itself at the process's exit and on SIGTERM (it exits
with status 143), and the exit paths try again if a clean-up raises. A second process that
opens a card another holds gets `km.CardBusy` naming the holder, in place of an unbounded
wait. A card whose driver heartbeat stands still, or whose sysfs entry or device node is
missing, is refused at the open with `km.CardNotReady`, before tt-metal's open. An open
of a Blackhole that no live process holds first ends the X280 programs a process left
running, and the driver ends a mesh's link routers as their process dies; where the
programs cannot be ended, the refusal says so with the reset.

Described in [Host API, `Session`](host.md#session) and
[recovery](../guides/recovery.md#when-a-card-reset-is-still-the-only-way).

### An environment variable added while the runtime starts

**The hazard.** tt-metal issue 64717. The runtime's Tracy library starts a listener
thread as soon as it is loaded (with the native module), and that thread reads
`TRACY_ONLY_IPV4` and `TRACY_ONLY_LOCALHOST` with `getenv` before it binds its port.
glibc's `getenv` is not safe against a `setenv` that adds a name: the add may move the
environment and free the array the read is walking. The device open adds names (MPI's
start alone adds 25 in a single process), so on a busy machine, where the listener runs
late, a process can die by SIGSEGV in a background thread at its start, before the
runtime logs "Opening user mode device driver" and with no Python stack (seen twice
among cold prebuilds at a load near 100; held 300 ms by a test shim, 6 of 10 mock opens
crashed).

**The rule.** In a program of your own: add nothing to the environment between the
native module's load and the end of the runtime's start, or load it first and let the
framework's wait (below) run.

**The guard.** The framework sets the names it adds (the mock's cluster descriptor
among them) before the native module loads. The load waits, writing nothing, until the
process has a listening socket it did not have before (Tracy's, so its reads are done),
at most 2 s (a normal start waits about 9 ms); on the time-out it goes on and says so
in one line. `card_check` and `host_check` give each child its own `TRACY_PORT` (a free
port, never handed out twice by one run), unless the user set one, so that every
child's Tracy can listen however many start at once; a port the tools chose is marked
(`KMR_TRACY_PORT_CHOSEN=1`), and a child's own child gets a new one in its place. The
framework itself never sets `TRACY_PORT`. A process in which the runtime's
libraries were already loaded before Komorebi's module (for example `ttnn` imported
first) is not covered by the wait.

Described in [Run off the card](../guides/run-off-the-card.md#the-two-fast-checks).

### A session that follows its kernels

**The hazard.** A session not given `kernel_bytes` opens its card again at its first
load when the kernels need another kernel buffer, and writes into each tensor again
what it was given. It keeps the host arrays given to `session.tensor`, `session.write`
and `tensor.write` by reference until that load, so an array changed in between is
written as it is then, and bytes written through `tensor.buffer` itself are not
written again. Where it cannot open the card again (a run already loaded, a session
on a given device, an island or mesh session), the load is refused.

**The rule.** Until the first load, do not change an array once it is given to the
session, and write tensors through `session.tensor`, `session.write` or
`tensor.write`. A session that loads a second, larger program gives `kernel_bytes`
the size the refusal names, or runs the script again: the refusal is remembered and
the next run opens at that size.

**The guard.** The load decides from a bound of the kernel config taken from the
build before tt-metal lays it out (that check logs a fatal line): per group the most
runtime argument words over its cores and the common ones, the semaphores by the
highest id, the circular buffer configs by the highest index, the packed text, and one
line of alignment; it is 16 bytes over tt-metal's size in the mock builds measured. A
bound under the buffer whose layout is over still logs that line, then reopens. The
refusals: `km.KernelSizeError` (or `km.L1BudgetError` for a
smaller buffer) naming why and the size that holds the kernels; `km.KomorebiError`
when a tensor comes back at another address. A changed array or a write through the
buffer: nothing.

Described in [Host API, the kernel buffer](host.md#the-kernel-buffer).

### A tensor or a thread's region touched while the kernels run

**The hazard.** A persistent grid never returns until the stop, and the device API waits
for it. A tensor written or read through the device API while a run is loaded waits 60
seconds and then raises a `RuntimeError`. A read through the host channel does not wait
for the cores, so it also reads an output a kernel is still writing.

**The rule.** Make every tensor before `load`. While a run is loaded, read through
`session.read` only what no kernel writes any more (an output whose command's event has
arrived). Read a thread's region (`run.thread.read`) only after `run.stop()`.

**The guard.** An L1 tensor read without the host channel while a run is loaded raises
`km.ChannelError`; `run.thread.read` before the stop raises. For an output a kernel is
still writing, nothing.

Described in [Host API, tensors](host.md#tensors),
[the host channel](host.md#the-host-channel) and
[debug a command that does not finish](../guides/debug-a-command-that-does-not-finish.md#what-to-check-first).

### An L1 tensor made while a run is loaded

**The hazard.** tt-metal's allocator knows the tensors in L1 and not a program's
buffers. It checks one against the other when a program is launched, and never again: an
L1 tensor made later is laid from the top of L1 down, and when the room is used up, over
the buffers and the code slots of the run that lives. Nothing fails there. A result is
wrong or a command does not return, at some later command.

**The rule.** Make L1 tensors before `load`, whose table then says what is left. For one
that must come later in a run whose cores change programs, give `buffers=` at the load:
without it the run leaves 64 KiB and takes the rest.

**The guard.** `session.tensor(...)` and `session.empty(...)` ask the launched program
where its buffers end on the tensor's own cores, in every kind of run, on every island,
and until the last island of a split card has stopped. A tensor that would lie below is
freed and refused with `km.L1RoomError`, before anything is written. For a buffer made
with tt-metal's own calls beside the session, nothing.

Described in [Host API](host.md#a-class-added-to-a-live-run).

### A host read of a core the program does not use

**The hazard.** On firmware 19.13.1 a raw host read of a core's L1 hung PCIe and
rebooted the host, twice.

**The rule.** Read a core through `run.inspect` or through a tensor. Komorebi's own host
reads touch only cores the loaded program runs on, after their kernels returned, or a
core held in reset.

**The guard.** None for a read made outside Komorebi.

Described in [Recover from a command that does not return](../guides/recovery.md).

### A tensor's address kept after the tensor is dropped

**The hazard.** A tensor's DRAM is freed when its Python object is dropped. An address
taken from it (`tensor.address`) and handed to a command or a thread later points at
whatever a later tensor or load placed there: the command reads or writes that, and
nothing reports it (seen: a helper returned only a source tensor's address, the load's
regions took the freed DRAM, and every output of the fetch was wrong).

**The rule.** Keep the tensor itself alive (a name, a list) for as long as any command
or thread may use its address.

**The guard.** None.

Described in [Host API, tensors](host.md#tensors).

### A question to tt-metal's runtime asked with no device open

**The hazard.** A host call that needs no open device asked tt-metal's runtime for the
card's architecture (`MetalContext::instance().get_cluster()`). Asking builds the
runtime's cluster, which opens every card the process can see and holds each card's
lock until the process exits. Two tests that run off the card made that call
(2026-11-19): the test process held card 0, so every check that opens cards 0 and 1
was refused with `CardBusy`, and the test's own open waited on the locks of the card
jobs running beside it and never ended. Run with every open of a card device made to
fail, exactly those two tests of 36 tried to open cards 0 and 1; without the call, none
did.

**The rule.** A fact about a card (its architecture, its memory map, its grid) comes
from the device the session has open and is passed as an argument to what needs it. No
call made before an open, and no function that works without a session, touches
tt-metal's runtime context.

**The guard.** The regression's lanes that run on the stand-in card (the CPU tests, the
`tree` tests, the host checks, the card list's prebuild) run under
`packaging/ci/off_card.sh`: in a mount namespace of their own whose `/dev/tenstorrent`
is empty. A real open there finds no device and tt-metal stops it at once with "No chips
detected in the cluster"; with the call above put back, exactly those two tests fail so
in 19 s. It does not guard a test run by hand outside the script, a call answered by a
stand-in card's cluster, or the driver files under `/sys`, which hold no lock.

## tt-metal's own calls between chips, and a Galaxy of Wormhole chips

Komorebi runs a Wormhole chip in part (a session on one chip, and islands of chips
under the Tensix dispatcher) and does not use tt-metal's fabric. These entries
are what was seen on a Galaxy of 32 Wormhole chips (firmware bundle 19.15.0, driver
2.11.0) with stock tt-metal, ttnn 0.82.0, and with hand kernels at tt-metal v0.81.1, in
2026-11. They are here because a program that uses such a machine beside Komorebi, or a
link kernel written for it, meets them. None of them is reported to tt-metal by this
project; where tt-metal's tracker already has one, its number is given.

### `ttnn.point_to_point` under a two-dimensional fabric

**The hazard.** tt-metal issue 63623 (open). With `FabricConfig.FABRIC_2D` the call
returns and `ttnn.synchronize_device` never does: seen for one tile between two
neighbouring chips, on a 2 x 4 and on a 1 x 8 mesh, 2 of 2 runs; with `FABRIC_1D` and
`Topology.Linear` the same runs end correctly, 3 of 3. The op's kernels build the route
with the one-dimensional call on a header cast to the one-dimensional type
(`writer_send.cpp`, `reader_receive.cpp`); a two-dimensional header keeps its route in
other fields, which they never set. The receiver's first packet does not arrive, and
both ends wait for each other. `close_mesh_device` does not return either; the process
has to be killed, which leads to the entry after the next.

**The rule.** Use `point_to_point` only under a one-dimensional fabric (`all_gather`
under it was also correct in every run here). Give every wait on the device a time
limit.

**The guard.** None: Komorebi does not call tt-metal's fabric.

### `ttnn.point_to_point` of bfloat16 tiles under a one-dimensional fabric

**The hazard.** The transfer ends without an error and four of its last eight tiles are
wrong (tiles N-7, N-5, N-3 and N-1 of N; they hold the data of tiles 0 to 3), the same
in every trial: seen at 128, 512, 2,048, 3,200 and 8,192 tiles, not at 64, 96, 192 or
256. The op allocates its intermediate tensor in tiles (pages of 2,048 bytes) and its
kernels write it in packets of 4,096 bytes, so for some sizes the last packets of the
first four DRAM banks run 2,048 bytes past it, onto the first tiles of the output that
was allocated next. A size model of this gave the wrong tiles of 18 of 18 runs, and an
intermediate tensor with spare rows, passed in by the caller, made every size correct.
float32 tiles and bfloat16 in row-major layout (a page is a packet) were correct.

**The rule.** Check what such a transfer delivered, or pass an `intermediate_tensor`
with rows to spare. In a kernel of your own, size a buffer by the page size the kernel's
address arithmetic uses, not by the tensor's own page.

**The guard.** None for tt-metal's op.

### A process killed while the two-dimensional fabric's routers run

**The hazard.** A process that opened a mesh with `FABRIC_2D` and is killed (SIGTERM,
with no op running at all) leaves the chips unusable: every later open of them, with
the fabric off too, fails with "Timed out waiting for ETH heartbeat ... Stuck at ...".
The routers on the Ethernet cores stop only when the host tells them to, and a killed
host does not; they hand the core back to its base firmware only after 10,000 idle
passes. The same kill with `FABRIC_1D` open left the chips usable, and so did a clean
close of a two-dimensional open. A reset of one chip did not clear it (three chips of
eight were seen stuck); a reset of the whole group did.

The one-hop forms differ. With `FABRIC_1D_RING` open over all 32 chips of a Wormhole
Galaxy (islands on 8 of them, nothing loaded; one try of each signal): a SIGTERM ran
the session's exit hook, which closed the mesh in 1 s, and the next open was as quick
as one after a clean close (the fabric up in 7.4 s). A SIGKILL closed nothing: the
routers kept running, and the next open found every Ethernet core of the 32 chips
still running ("active ethernet dispatch core ... detected as still running, issuing
exit signal", 512 times) and stopped them itself; the fabric was up in 18.5 s instead
of 7.4. Both left the chips usable: a run over the 8 islands after each was exact, with
no reset.

A kernel of one's own on an active Ethernet core was tried the same way (two Wormhole
chips, one link, no fabric; the kernel ran until a stop word, a host heartbeat silent
for 5 s, or tt-metal's `exit_erisc_kernel` in its launch message; the host process
killed with SIGKILL; one try of each, the last twice). An open with no fabric 8 s
later, after the kernel had stopped on the silent heartbeat, logged "Read unexpected
run_mailbox value: 0x40" and "failed to complete an early exit ... continuing", then
opened. An open with no fabric at once took 0.5 s, logged the same, and the kernel had
stopped on tt-metal's exit signal: an open without the fabric sends it too. An open with
`FABRIC_1D_RING` at once sent its exit signals and was up in 7.0 s. After each, a
16-byte ping over the link took 0.815 µs there and back, as before the kill; no reset.

**The rule.** Close such a mesh, do not kill it; after a kill, reset every chip the
process had open. A kernel of your own on an Ethernet core needs a way to stop that does
not depend on the host being alive: watch `exit_erisc_kernel` in the launch message (as
tt-metal's fabric router does), and a host heartbeat.

**The guard.** None.

### One chip reset beside chips that were not

**The hazard.** After `tt-smi -r` of one chip of a Galaxy, or of one tray's chips, the
links from the reset chips to their neighbours that were not reset may stay untrained.
The reset itself is done in seconds; the tool's own start-up after it, the driver's
discovery of all 32 chips, and every tt-metal open that holds such a neighbour then
wait on "ETH training" (seen: 10 minutes in `tt-smi`, and a tt-metal open with a budget
of 900 s).

**The rule.** Reset the chips of a Galaxy together (`tt-smi -glx_reset`, about 35 s); on the
machine these entries come from, a reset of one chip was not usable at all. Check the
links of the whole machine after any reset before using them. Run every tool that
opens the chips under a time limit.

**The guard.** None.

### A chip whose DRAM reads wrong after a reset

**The hazard.** After one reset of the whole machine, one chip of 32 read one of its 12
DRAM bank views wrongly: 219 to 1,852 wrong words in 256 MB of random data, over the
whole view, one data bit in 98.6% of them, and 89% of the wrong bits differed between
two reads of the same data. All-zero, all-one, alternating and address-in-word data read
back clean, so a test with a fixed pattern does not find it; the chip's DRAM status word
and its error counters were the same faulty or not. It had not been there before that
reset, and it was gone after the next one (0 wrong words in 11.8 GB over all 12 views,
and in every chip of the 32). It came again on 2026-12-24: after a reset two chips that
had read right before it read bank 1 wrong, 12 and 2 words of 12 GB read twice, one data
bit each (bit 6, bit 20), and after the next reset every chip read its 12 GB right. It
reads as a margin of that power-up's training of one DRAM channel.

**The rule.** After a reset, check the whole DRAM of each chip with random data (`kmr
dram-check --card N --all`, 75 s with 31 chips at once), and reset again if a chip fails:
256 MB of the chip with 2 wrong words read right. Where a reset is not
possible, leave out the faulty view: with a tensor interleaved over 12 views, that is
every twelfth page.

**The guard.** No automatic guard: `kmr dram-check --card N` is the check, random data
written through the host channel and read back twice, wrong words by bank and bit
([install](../install.md#checking-a-cards-dram)). It runs on Wormhole chips too, and
names the reset that is right for the machine.

### A completion word sent after its data over an Ethernet link

**The hazard.** A link kernel on a Wormhole Ethernet core that sends a chunk and then a
small word that says "the chunk is there" (the pattern of tt-metal's own
`eth_send_bytes_over_channel`) can have the word arrive first: with sends of 32 KB, 510
of 512 chunks had their word land before their last data, by up to 2.6 µs. A send
larger than one Ethernet frame (1,500 bytes) is cut into frames, and the word is not
ordered after them. Sends of 1,024 and 1,504 bytes were in order.

**The rule.** Say that a chunk has arrived with a remote register write through the
same transmit queue, and have the receiver read that register: 0 of 8,192 chunks were
early at any send size from 16 bytes to 32 KB, at the same rate.

**The guard.** None: Komorebi has no link kernel for Wormhole yet.

### A core read from the host outside tt-metal

**The hazard.** A script read one Tensix core's register over the NoC through the
driver's Python binding every half second, with physical coordinates on chips whose NoC
translation is on and with no tt-metal process open. The chip stopped answering on PCIe
(the kernel logged errors on its port for 21 s); a reset of that chip failed ("NOC0 is
hung") and the whole machine had to be reset. The read is the probable cause, not a
proven one: the same register read through tt-metal's own host call on an open device
ran for 40 s without harm.

**The rule.** Read a core's memory and registers from a kernel on the chip, or through
tt-metal's host calls on a device it has open. Telemetry through the chip's management
processor was read throughout without harm.

**The guard.** None for a read made outside Komorebi (the same rule as
[a host read of a core the program does not use](#a-host-read-of-a-core-the-program-does-not-use)).

### Time taken from the clock a Wormhole chip reports

**The hazard.** A Wormhole core's wall clock, the count a kernel reads to time itself,
ran at 985.5 million ticks a second (three chips against the host's clock, on one of
them a kernel storing its count for 19.5 s) while the chip's telemetry reported 1,000 MHz, busy and idle
alike. A rate or a time computed from ticks at the reported clock is 1.47% off. On a
Blackhole P150A the two agree (1,349.99 and 1,350.05 MHz measured at 1,350 reported).

A second hazard is in the 64-bit read. A Wormhole tile has one latch for the clock's
high word, set by any RISC's read of the low word: with the five RISCs of a tile
reading the clock, a read of the low word and then of the latched `WALL_CLOCK_H` gave a
value 2^32 ticks (4.36 s) ahead, 58 times in 60 s on 79 tiles.

**The rule.** On Wormhole, measure the tick rate against the host's clock once, and
convert ticks with it. For a 64-bit count read the live high word (at
`WALL_CLOCK_L + 4`) before and after the low word, and take the low word again when
the two differ.

**The guard.** None for the rate. `km::wall64` reads the count that way (0 such values
in 5,530 carries of the low word on one chip).

### Code rewritten in a Wormhole core's L1 after it ran

**The hazard.** Each processor of a Wormhole Tensix core has an instruction cache over
L1 (512 bytes on the second data-movement processor, NCRISC; 2 KiB on BRISC). Code
written over an address the processor already executed keeps running as the old
version: measured on one core of a Galaxy's chip (2026-11-19), 100,000 of 100,000 calls
returned the first version's value, on NCRISC, BRISC and TRISC0 alike. tt-metal clears
the caches at every kernel launch, so code written once before its first call is seen.

**The rule.** After the last store of new code, BRISC writes the core's
instruction-cache invalidate register with the bit of the processor that will run it
(0 wrong in 300,000 rounds with NCRISC's bit). NCRISC cannot do this itself (below).

**The guard.** The runtime's overlay code does the rule: the reader, on BRISC, writes
the invalidate before it releases the other processors into new code. Measured on two
Wormhole chips of a Galaxy with the Tensix dispatcher (2026-11-19), every result exact:
overlays on 12 and on 79 cores (40 and 160 commands), a leader's overlays with and
without a part added by `run.addon` (100,000 rounds each), two programs together and on
groups of their own, 2,000 program switches on 10 cores and 400 on 79 (code rewritten
in the same slots), and a class added to a live run (`run.addon` of a `Program`) on 40
cores beside the loaded class on 39: 1,000 calls of each. The hangs first taken for this
hazard were the image layout of the next entry.

### An overlay fetch that does not land on Wormhole (open)

**The hazard.** A leader's overlays on the 10 cores of one column
(`leader_overlay.py --rect 0,0,1,10 --choices cycle`, with and without `--addon shift`)
hung in 4 of 725 runs on three chips of a Galaxy with the Tensix dispatcher
(2026-11-19). At the command's deadline the column's readers waited for an overlay
part's reads to land, or in the broadcast or the meeting after it, their compute in
`cinput`; in one run all ten readers waited on the same 128-byte part, each reading bank
0. No overlay record was being written and no reader had reached the cache invalidate.
The run ended with its timeout, and the chip opened again for the next run.

The same loop with seven lines more in the reader's give-up from that wait (four NoC
read counters written to free words of the overlay area) ran 2,100 times on seven chips
with no hang, where 4 in 725 would give about 12; 100 runs on a Blackhole P150A with the
Tensix dispatcher gave none either. Whether the changed reader code moved the hazard or
the runs were lucky is not known, and the cause was not found.

**The rule.** None known.

**The guard.** None: the command's deadline ends such a run with a timeout.

### A writer near the 16 KiB of code a Wormhole core's NCRISC holds

**The hazard.** The writer kernel runs on NCRISC, which on Wormhole runs its code from
16 KiB of its own memory. A writer over it does not build (`overflows region:0 limit
of 0x4000 bytes`); one just under it stops building at the next change of the runtime
or of a handler. The runtime's own code is most of it: the chain step classes' writer
was 17,992 B at `Os`.

**The rule.** A writer that grows past the 16 KiB moves up a writer level; at the
highest, keep a margin of 1 KiB or more.

**The guard.** On Wormhole the writer is built at `Os`, with the waits out of line. A
writer over the 16 KiB is built again at the next writer level, which runs more of its
paths after a command's work from the service overlay's writer part in L1
([overlays](overlays.md#transfers-to-and-from-the-host)); each retry costs a build of
the program's kernels (3 to 4 s), once: the level is kept. The step classes' writer is
16,140 B at level 3; the dense classes and cast_steps fit at level 0. A load states its
writer's margin and level, and warns under 1,024 B at the highest level
(`load.WRITER_MARGIN`). `swiglu_rows.py card` loads at level 4 (15,016 B);
`swiglu_direct.py` is still over at level 4, its wide direct writer by 968 B (its
moves, which no level takes out).

Described in [Overlays, transfers to and from the host](overlays.md#transfers-to-and-from-the-host).

### A Wormhole writer part at O2 from writer level 4

**The hazard.** At writer level 4 the service overlay's writer part runs a chain
record's marks (`km::chain_mark`). Built at `O2` on Wormhole, a chain's command was
given up now and then: 3 runs of 3 of `swiglu_direct.py`'s example programs on a chip
(the next record's cores waiting in their moves), 0 of 3 with the part at `Os`. The same
source at `O2` passes on Blackhole, and Wormhole's parts at levels 1 to 3 run at `O2`.
Why is not known yet. Measured since: plain 7 of 7 given up; any image change, even one
TRISC only with the movers byte-identical, 0 of 13.

**The guard.** From writer level 4 the writer's parts are built at the writer's own
level, `Os` on Wormhole (`kernels.PART_OWN_LEVEL_FROM`).

### Overlay images laid out for 8 DRAM banks on a chip with 12

**The hazard.** The host writes every overlay part to DRAM as 8 copies, one a bank, and
a core fetches its copy from bank `core % 8` at the part's row. The image is a tensor
spread over the chip's banks, page `p` in bank `p % B`. With `B` = 8 (Blackhole) the
copy in bank `b` at row `r` is the part of row `r`. With `B` = 12 (Wormhole) it is the
page of host row `(12 r + b) // 8`: right for row 0 and for banks 0 to 3 of row 1, and
another part's image or zeros from row 2 on. The fetch completes whatever it read, and
the core enters what it fetched as code. Measured on one chip of a Galaxy (2026-11-19):
the service overlay's part, 8,640 bytes at row 6, read as zeros in all 8 banks, and its
slot in L1 held 2,160 zero words of 2,160; two programs in one run left 8 of 10 cores
not returning. The chip's next opens failed until the whole box was reset. With the
rows laid out by the device's bank count in a copy of the scripts, the same two runs
gave 40 and 20 commands with every result exact.

**The rule.** A layout that names a page by its bank takes the bank count from the
device (`session.dram_banks`), never a literal.

**The guard.** Every layout read by bank takes the open device's count: a row is `B`
pages, the copies in banks 0 to 7, so part `r`'s copy in bank `b` is page `B r + b`; on 8
banks the image is byte for byte the earlier one. A device of fewer than 8 banks is
refused by name at the load. A CPU test reads every part from every core against a
simulated memory of 8 and of 12 banks, the earlier layout kept as the case that reads
wrong on 12. The refusal of the entry above stays until a chip proves each ability. A
core does not check what it fetched before it enters it; a proposal, not built: a
16-byte tag after each part in its page (number, part, bytes, the sum of its words),
fetched as one more line and compared before the go, some tens of cycles a part.

### Circular buffers placed on Blackhole's boundary on a Wormhole chip

**The hazard.** tt-metal starts each circular buffer of a core on the DRAM alignment: 64
bytes on Blackhole, 32 on Wormhole. A program switch checks that the buffers a core holds
are where the program's record says; the records were laid out on 64-byte boundaries, so
on Wormhole a record could name other addresses than tt-metal gave the buffers, and every
core of the group gave up at its first load ("gave up (overlay) in programswitch"),
measured with two programs on groups of their own.

**The rule.** A layout that predicts where tt-metal places a buffer takes the chip's
boundary (`chips.cb_align`), never a literal.

**The guard.** The switch layouts and an added class's take the card's boundary; a CPU
test lays buffers out on both. Sizes rounded to 64 bytes elsewhere stay right on both.

### A Wormhole core's configuration space reached from NCRISC

**The hazard.** NCRISC has no access to its core's configuration registers. A kernel
on NCRISC that wrote the instruction-cache invalidate register stalled at that store,
and one that only read a register there stalled at the load; BRISC and TRISC0 doing the
same finished. The host's time limit ended each program; the next tt-metal open of the
chip cleared the core, with no reset.

**The rule.** Code that runs on NCRISC never reads or writes the core's configuration
space. What needs it (a cache invalidate, a reset of another processor) is done by
BRISC.

**The guard.** None.

### A Blackhole vector-unit word in a kernel

**The hazard.** Hand-written vector-unit code (tt-llk's `TTI_` words) written for
Blackhole can hold words a Wormhole core runs otherwise. `SFPMAD`, `SFPADD` and
`SFPMUL` with `instr_mod1` bit 0 or 1 set (`NEGATE_VA`, `NEGATE_VC`) build on Wormhole
too, and Wormhole clears the two bits: the result comes out unnegated, with no error.
`SFPGT`, `SFPLE`, `SFPMUL24` and `SFPARECIP` are not in Wormhole's instruction set;
written as raw words they reach the core all the same.

**The rule.** On Wormhole, negate through a sign-complemented copy (`SFPMOV` with
`instr_mod1` 1), and write comparisons and reciprocals in Wormhole's own words (the
tile compiler's forms: [Tile functions, On Wormhole](tile.md)).

**The guard.** Refused at the load on a chip whose table says so
(`chips.Chip.insn_refusal`; Wormhole's): the instruction check disassembles each
thread's linked ELF and raises `km.KernelInstructionError`, naming the word, the
thread, the kernel's source line and this entry. The tile compiler's own Wormhole
words never trip it. A word whose operands are computed at run time (tt-llk's `TT_`
form) is stored, not encoded, and the check does not see it.

### A tile function's comparison with every register live on Wormhole

**The hazard.** Wormhole has no `SFPGT`, which the tile compiler writes for `<`, `>`,
`<=`, `>=` and `==` of two values (`==` as two of them). Its Wormhole form needs a work
register (LReg 0 to 6) free at the word; where every register holds a value, as in a
wide row's argmax `where(row == m.col(), cols.row(), 1e9)` (the row's chunk, its
per-row value and the column field all held), there is none.

**The rule.** On Wormhole compare a difference with 0: `row + (m * -1.0).col() == 0.0`
(a sign test, no register; for finite values the same truth, but a +0 of the row
equals a -0 per-row value there, and an infinity equals nothing). The argmax written so is exact on a Wormhole card
for rows of 4, 5 and 14 tiles.

**The guard.** Refused at the load on Wormhole (`chips.Chip.tile_refusal`), naming the
program, the tile function, the operation and this entry; Blackhole builds it as
written.

### A link packet for a far Wormhole chip's DRAM

**The hazard.** A fabric packet carries its target as a NoC address on the far chip,
and the far router writes it there through NoC 1. The sender builds that address with
tt-metal's `safe_get_noc_addr(x, y, address, edm_to_local_chip_noc)`. On Wormhole that
call mirrors a coordinate below 16 into NoC 1's frame, so DRAM bank 0's core (0, 11)
becomes (9, 0). Measured on a Galaxy (2026-11-19, chips 16 to 17, `link_rate --target
dram`): 16,384 packets of 4,352 bytes were sent and counted, and all 69,632 words the
host read back from the bank were wrong. Chip 17 then showed 15 active Ethernet
channels instead of 16, and every later fabric open of the pair failed ("Physical
Discovery Error") until the whole box was reset. Where the packets landed was not
proven. NoC 0's (9, 0) is an Ethernet core. The same packets into a Tensix core's L1
(translated coordinates, 16 or more, not mirrored) were exact.

**The rule.** On Wormhole no link packet targets a DRAM address of the far chip. A
page bound for far DRAM lands in a far core's L1, and that core writes it into its own
chip's DRAM.

**The guard.** The chips table's `link_far_dram` is false on Wormhole. There the
session refuses `send_pages` into a tensor and `cross()` by name, before anything is
queued; pages into a far core's L1 (`send_pages(core=...)`) still cross. A class's
handler that writes a tensor at every call (a write stream or a page write in no if,
loop body or branch) is refused at `run.submit`, by name and before anything is queued,
when the command's group holds ranks of an island that holds no page of that tensor:
place the tensor by hint so each rank writes its own island's pages (`split=`,
`group=` over the command's group), or submit a group inside the islands that hold it.
Reading such a tensor across the link is exact. Any other put into a tensor another
island holds (a write under an if, an island that holds some of the pages, a kernel's
own put), and an ask answered into DRAM, are decided on the card: its island build
there has `KM_LINK_NO_FAR_DRAM`, and the core gives up before the line reaches its link
core. The error names it `refused` in `fardram` with the island; a give-up the refusal
leads to (the move that waited for the write) does not replace it. Asks into L1 and
`km::write_l1` cross.

The collectives over islands (`km::all_reduce`, `km::reduce_to`, `km::all_gather`,
`km::broadcast_from`) write a copy's pages into the other islands' DRAM. On such a
build their pages for a neighbour land in the L1 of that island's leader of the
command, and the leader writes them into its own DRAM (`km_ask.hpp`, `land_run`):
- The sender reads a run of pages from its own DRAM into a staging slot. It writes
  them into a free slot of the leader's landing (`km::write_l1`, landed at return),
  then the slot's header: the share and the generation in one word, the tensor, the
  first page and the count.
- The leader writes the slot's pages into its own copy (or its scratch) and waits
  until those writes are flushed. Only then does it clear the header, write the
  credit into the sender's word for that slot (its generation, whole, landed at
  return), and count the pages for their share in its counts table. A slot is never
  reused while its pages are still being written out of it.
- Every wait of a tree (its counts, a free slot, the last credit) serves the
  landings meanwhile. A wait that only waited would hold the neighbour that waits on
  its credits.
- The tree itself, its shares, and the fold on the movers are unchanged.

The landing is in the island table on every core of the island, because a command's
leader is its first rank there. It holds:
- two slots for each of the four ports;
- for each slot, a 32 B header and as many whole pages as fit, up to 32 KiB;
- a staging slot and a 32 B credit for each slot.
It follows the core's generation row
([a collective given up mid-way](#a-collective-given-up-mid-way)), which also counts
the slots it dropped.
Everything is at 32 B, because a Wormhole DRAM read wants its L1 end at the DRAM
address's offset in 32 B.

The landing is made only by a load whose movers call a collective (comments and
strings aside, the files they include beside them too). It is sized from half the
L1 the load's buffers leave. The load's listing names it, and it says when a slot
holds one page, the floor. A load that cannot hold two slots of one page a port is
refused by name.

The host's `run.all_reduce()`, `run.reduce_to()`, `run.all_gather()` and
`run.broadcast_from()` run through the same code in the service overlay. On a load
without the landing they are refused at the call, by name, before anything is
queued.

`km.all_gather` in a chain puts into the far DRAM itself (`km_chain.hpp`), so it is
refused at its call on such a chip.

A class's `km.reduce` and `km.all_reduce` are not these collectives. They
reduce tiles through the ports, and a part or sum for another island goes by
`km::write_l1` into that rank's L1 arrival slot. Their movers call none of the four,
so the load makes no landing for them, and they need none. They do need the page
links: on Wormhole a class in the kernel form whose writer is over its 16 KiB at the
highest writer level is built without the far paths, and a command whose reduce group
crosses an island's edge is refused at its submit. Make such a class with
`form="runtime"`: its handlers' code is in parts in L1, its movers keep the page links,
and its reduce across islands is exact (two Wormhole chips, 156 ranks, 2026-11-20).

A collective given up mid-way leaves slots full and credits in flight, besides what
[a collective given up mid-way](#a-collective-given-up-mid-way) says of every chip.
These never count for a later collective:
- **The generation.** A leader puts the generation it read as its collective began
  in every header and every credit it sends. A slot of another generation is
  dropped: cleared, with no credit and no count, and counted in a word
  `run.landing_drops()` reports by island and core. A credit is taken only when it
  equals the generation. Credits are written whole, not added, so no sum of older
  credits can equal it, after any number of give-ups.
- **One write.** The generation sits in the header's first word, beside the share.
  The header's four words, its first 16 B, land in one write, so a header that lands
  over a stale one is not read half new.
- **The clear.** After `run.clear_collectives()` every slot and credit sent before
  is of another generation. A leader begins with its slots free.

On this runtime only a give-up at the dispatcher's deadline lets the run go on: the
host reports the command as given up ("the run goes on; at the deadline") and names
each core's wait. A give-up at a core's own wait limit stops that core, and the host
reports the command as timed out, with the run stopped.

One case is left: an older write that lands on a slot or a credit after a newer one.
The newer slot or credit is lost, and the collective gives up at its deadline, named
at the wait. It never gives a wrong result.

Every wait of the landing gives up by name (`land`): a free slot, the last credits,
a share's pages, a slot written into DRAM, a header that names no page here. Each
names the island, the port, and the command.

The fold stays on the movers, and it is the slow place. In the measurements of the
islands' tree, adds on the writer cost 2.5 to 11 ms for a 320 KiB block over 31
islands, against 559 µs for the tree up with Tensix adds. A fold on Tensix is the
next design, for both chips.

### A line of three Wormhole chips opened as one mesh

**The hazard.** tt-metal v0.81.1 opens no 1 x 3 mesh of Wormhole chips. With three
chips of a line visible, auto-discovery makes the system mesh 2 x 1, and the open of
1 x 3 fails ("requires 3 devices, but only 2 devices are available"). A 1 x 3 mesh
graph descriptor (`TT_MESH_GRAPH_DESC_PATH`) fails earlier: "For WORMHOLE_B0
architecture, if both mesh dimensions are odd, they must both be 1". A 1 x 4 mesh of
the same line opens, and packets cross two and three links exactly.

**The rule.** Three Wormhole chips in a line are opened as a 1 x 4 mesh with one chip
left unused, or as meshes of two.

**The guard.** None.

### A two-dimensional fabric form under Komorebi's link packets

**The hazard.** Under any two-dimensional or torus fabric configuration tt-metal adds
its two-dimensional routing mode to every data-movement kernel, and the packet header
becomes one whose one-dimensional route call is empty. Komorebi's link packets set
their route with that call, so under such a form they would go out unrouted. Read in
tt-metal v0.81.1 (`tt_metal.cpp`, `fabric_edm_packet_header.hpp`), 2026-11-20; not
run.

**The rule.** Komorebi's link packets run only under `FABRIC_1D_RING` or `FABRIC_1D`.

**The guard.** An island session opens only those two forms (the ring form first where
the machine's pairs hold a cycle) and names the form it kept in its log.

### A Wormhole chip whose cores stay busy after a run (open)

**The hazard.** Twice in 38 runs of `examples/12_overlays/as_class/overlays_class.py`,
and about twice in 17 runs of `projects/dense/islands.py --shape sq8192`, a run on one
chip of a Galaxy ended with its stop's grid timeout (a command given up, then
"waiting for physical cores to finish" on a row's cores), and the next open of that
chip timed out on the same cores until the whole box was reset (2026-11-19). Once a
load stopped at a chip whose core 0's compute unit was not ready, its instruction
FIFOs full, which no reset by software clears (2026-11-20). The cause was not found.

**The rule.** None known. Run such scripts on a chip no other job needs.

**The guard.** The load names a compute unit that is not ready (`StartError`, "the
card needs a reset") before it runs anything.

### A DRAM bank that flips one bit

**The hazard.** One chip of the Galaxy used here (chip 16 in PCI order) reads wrong
from DRAM bank 0, the lower GiB of channel 0: bit 21 only, mostly one of two reads,
mostly 0 to 1, at no address twice (2026-11-20). A tensor with a page there is wrong
with no error.

**The rule.** Leave such a chip out of every session: it is not an island of the 31.

**The guard.** None: Komorebi does not check DRAM.

### A Galaxy session with TT_VISIBLE_DEVICES set to some of its chips

**The hazard.** The islands open over several cards opens every chip tt-metal sees as
one fabric mesh and gives a chip not asked for no island. With `TT_VISIBLE_DEVICES`
hiding one chip of a 32-chip Galaxy (31 visible), auto-discovery makes the system mesh
14 x 2 and the open fails ("requires 31 devices, but only 28 devices are available"),
every time; with the variable unset the same 31 cards open (2026-11-20).

**The rule.** For a session over most of a Galaxy, leave `TT_VISIBLE_DEVICES` unset, or
include every chip of the board.

**The guard.** The open raises `km.ChipsHidden`, naming the hidden chips, with
tt-metal's failure chained.
