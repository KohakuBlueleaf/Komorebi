# 20 message overlays

A message's handler loads where the message arrives. This is the program of
[14_message_handlers](../14_message_handlers/README.md), its three handlers `lookup`,
`value` and `report`, with each handler's body an overlay: a compute part that a core
loads into a slot when a message for it arrives and the core does not hold it. The
program has no kernels of its own; Komorebi's reader, compute and writer run the message
loop, and the program gives one source per handler:

| Source | Handler | What it does |
|---|---|---|
| `kernels/lookup.cpp` | `lookup` | seeds the run (the `RUN` command's handler); at a key's owner, looks the key up, and forwards to the next rank (still `lookup`) or to the value's owner as `value` |
| `kernels/value.cpp` | `value` | adds the value to the thread's sum; forwards to the next key's owner as `lookup`, or to the thread's origin as `report` |
| `kernels/report.cpp` | `report` | counts the thread's sum and probes, and consumes it |

Each source defines one function, called for a packet's messages of its handler:

```c++
void km_message(km::Messages& messages, km::Packet& packet) {
    for (uint32_t index = 0; index < packet.count; index++) {
        const volatile tt_l1_ptr uint32_t* incoming = packet[index];
        ...
        messages.forward(message[kMsgValue] % count, message, kHandlerValue);
    }
    UNPACK((results[kResValues] += packet.count));  // the state: in L1, one core adds
}
```

A part keeps nothing between calls. What example 14 kept in its compute kernel's locals
(each core's counts and sums) is here 16 words of an L1 tensor per core, its address the
program's compute argument 0 (`messages.arg(0)`); the unpack core adds to it. The checks
are example 14's: the host replays every thread in numpy and compares each core's counts
per handler, its forwards to itself, its reported sums and probes.

```python
program = km.Program(
    "message_overlays",
    kernels=None,  # the runtime's: each handler's body is a part
    args=lambda core: ([], [], [results.address]),  # the handlers' state in L1
    handlers=KERNELS / "handlers.h",
).dynamic("lookup", "value", "report", parts=KERNELS, **options(args))
program.slots(count=args.slots)
```

With three slots, a core loads each handler once, when its first message arrives. With
two or one, a core that meets a handler it does not hold loads it in place of the one it
used least recently; `--loads` counts the loads of every core after the run (the overlay
area's epoch, three steps a handler). `--stray` adds one seed for handler 9, which the
program does not have: the run stops where it arrives, with the reason `handler` and the
message's word 0, and the script checks exactly that. See
[Dynamic handlers](../../docs/reference/dynamic.md#handlers-as-overlays).

## Running it

```
cd examples/20_message_overlays
python message_overlays.py                                   # 1000 threads, 10 steps
python message_overlays.py --threads 10000 --steps 43 --repeat 10 --loads
python message_overlays.py --threads 10000 --steps 43 --slots 2 --loads
python message_overlays.py --count 3 --threads 138 --steps 300 --slots 1 --loads
python message_overlays.py --count 6 --deadline 1 --stray
python message_overlays.py --threads 10000 --steps 43 --repeat 3 --loads --addon
```

## Measured

2026-12-25, AICLK 1,350 MHz before and after every run, 64-byte messages, queues of 16,384 messages, `max_live` 16,384. Times are the `RUN`
command's, from its submit by the dispatcher to its completion after the quiet end; a
message is one handling (a lookup, a value or a report). Every run exact against the
replay. One core is a group of 3 cores (one rank and two counter tiles).

| Case | Example 14 (bodies compiled in) | As parts, 3 slots | 2 slots | 1 slot |
|---|---|---|---|---|
| 120 cores, 10000 threads of 43 steps: 1,013,360 messages (7,292 to their own core), median of 10 (1 slot: of 3) | 3.09 ms, 328 M messages a second | 4.13 ms, 245 M a second, 354 loads | 4.24 ms, 239 M a second, 6,700 loads | 4.94 ms, 205 M a second, 58,799 loads |
| 1 core, 138 threads of 300 steps: 82,938 messages, median of 3 | 19.88 ms, 324 cycles a message | 24.84 ms, 404 cycles, 3 loads | 24.85 ms, 31 to 48 loads | 29.39 ms, 478 cycles, 2,623 loads |

```
python ../14_message_handlers/message_handlers.py --threads 10000 --steps 43 --repeat 10
python message_overlays.py --threads 10000 --steps 43 --repeat 10 --loads [--slots 2]
python message_overlays.py --threads 10000 --steps 43 --repeat 3 --loads --slots 1
python message_overlays.py --count 3 --threads 138 --steps 300 --repeat 3 --loads [--slots 2|1]
python ../14_message_handlers/message_handlers.py --count 3 --threads 138 --steps 300 --repeat 3
```

- With a slot for each handler, the handlers as parts cost 1.0 ms on the grid and 5.0 ms
  (25 %) on one core, though a core loads each once: the reader groups every packet by
  handler, and compute calls a part a group.
- With two slots on the grid a core loads 57 times in the run, one load in about 150
  messages, for 0.1 ms more.
- With one slot the 2,623 loads on one core take 4.6 ms, 1.7 µs each.
- A packet's handlers that the core holds go first. Without that order, when every message
  went through DRAM, the runs with two slots loaded 20,249 times on the grid against
  13,230.
- `--addon` (card 0, 2026-11-16): report is not loaded. The program's handlers are
  lookup and value, and `run.addon("report", ..., message=True, number=3)` adds report
  to the live run before `RUN` as dynamic handler 3, overlay 3
  ([code added to a live run](../../docs/reference/overlays.md#code-added-to-a-live-run)).
  Three runs were exact, with 10,000 reports each, in 11.11 ms and 354 loads. Without
  `--addon`, in the same hour and on the same build: 11.05 ms (10.97 to 11.17), 354
  loads.
- `--stray`: core 0 gives up with `where` `handler`, `seen` 0x90001 (handler 9, mark 1),
  and the dispatcher ends the run at its deadline.
