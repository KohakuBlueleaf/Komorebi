# 37 message batch

A handler takes the messages of a packet together. A few ranks hold a two-layer network
in their L1; the other ranks send it questions, and each packet's questions, up to 32,
are the rows of one tile: they are evaluated at once and answered one by one.

A question's way is one run of four handlers:

| Handler | Where | What it does |
|---|---|---|
| `ask` | the asking rank | asks for the question's input row in DRAM ([example 36](../36_message_fetch/README.md)) |
| `read` | the asking rank | puts the row (128 bfloat16 values, 256 bytes) in the message's body and sends it to a rank of the network |
| `evaluate` | a rank of the network | a batch: the bodies into a field's rows, `y = relu(x W1) W2`, each row's 8 values into its message, back to the asker |
| `keep` | the asking rank | keeps the answer in its L1 and asks the next question |

`load`, a plain handler of the same class, fills the weights from DRAM before the run;
they stay in L1. The lines are explained in
[a packet's messages together](../../docs/reference/classes.md#a-packets-messages-together).

## Running it

```
cd examples/37_message_batch
python network.py                                   # 4 ranks hold the network
python network.py --servers 4 1 16 --window 1 8 32  # ranks with it, questions out a rank
```

## Measured

2026-12-25, one card, AICLK 1,350 MHz, 118 ranks, each asking rank 96 questions.

**Right.** Against float64, over 10,944 questions, the largest error is 0.0018 of the
largest output and the rms error 0.00035. That is the hidden layer's rounding to
bfloat16: the same network in numpy with only that rounding differs by 0.0018 and
0.00034.

**The time of a batch** on the network's rank, from the packet in hand to the last answer
handed over:

| Questions in the batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| µs | 3.20 | 3.57 | 4.46 | 6.01 | 9.31 | 15.75 |
| µs a question | 3.20 | 1.79 | 1.11 | 0.75 | 0.58 | 0.49 |

About 2.8 µs is the tile work, the same for any count; each question adds 0.40 µs, its
256 bytes copied into the tile and its answer copied out.

**The run**, questions a second (thousands) by the ranks that hold the network and the
questions each asking rank has out:

| Ranks with the network | 1 out | 8 out | 32 out |
|---|---|---|---|
| 1 | 774 | 779 | 779 |
| 4 | 2,990 | 2,992 | 2,985 |
| 16 | 5,252 | 10,315 | 10,175 |

A rank with full batches answers 0.78 million a second, one batch in 41 µs, of which the
evaluation is 15.75. The rest is the messages: each answer goes to another rank, and
each such line is a reservation, a write and a commit of the rank's writer
([what a queued hop costs](../../docs/reference/dynamic.md#what-a-queued-hop-costs)).
