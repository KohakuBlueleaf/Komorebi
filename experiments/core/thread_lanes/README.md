# A thread's lines in lanes

What the two segments of [path.py](../../../examples/35_threads/path.py)'s thread cost on
one core, run six ways: with float arithmetic in software, as threads were compiled when
this was measured; with the float instructions the core has, and three makes of the
divide and the root; in the vector registers of pack's CPU; and for 32 rays at once in
the lanes of the vector unit.

```
python experiments/core/thread_lanes/lanes.py
```

The segments are the lines between two stops: **the cell step** (the ball of the ray's
cell, and the next cell) and **the scattering** (light, colour, the point, the random
word's mix, points of the unit cube until one is in the sphere, the new way). 1,024 rays
of each, in packets of 32, as the threads hold them: messages of 128 bytes in L1, and the
scene's cells in a table.

| File | What it has |
|---|---|
| [scalar.hpp](kernels/scalar.hpp) | a ray at a time, the lines as the thread compiler writes them |
| [registers.hpp](kernels/registers.hpp) | the cell step in pack's vector registers, 8 rays at a time |
| [unit.hpp](kernels/unit.hpp) | both segments in the vector unit's lanes |

One card, 2026-12-25, 1,350 MHz, cycles for 32 rays, the median of 32 packets:

| Way | Cell step | a ray | Scattering | a ray |
|---|---:|---:|---:|---:|
| software float | 54,241 | 1,695 | 249,196 | 7,787 |
| float instructions, the library's divide and root | 25,168 | 787 | 80,364 | 2,511 |
| float instructions, Newton divide and root | 6,496 | 203 | 13,976 | 437 |
| **float instructions, a thread's divide and root now: exact** | 10,048 | 314 | 24,966 | 780 |
| pack's vector registers | 3,107 | 97 | | |
| the vector unit's 32 lanes | 1,827 | 57 | 5,702 | 178 |

| The lanes' cycles | Load | Lanes | Store |
|---|---:|---:|---:|
| cell step: 11 words a ray in, 2 out | 1,189 | 206 | 432 |
| scattering: 22 in, 13 out; 5.6 tries a packet | 2,304 | 634 | 2,754 |

No way gives another ball or another cell than numpy's fp32 or fp64 for any of the 1,024
rays. The distances are off by 7.9e-5 at most (1.6e-5 rms), the new ways by 1.9e-5, and
every random word is equal.

- **The core has float instructions**: add, subtract, multiply, compare and convert, but
  no division and no square root. `enable_trisc2_rvv` makes the compiler use them, and
  threads are compiled so since ([pack_floats](../pack_floats/README.md) has what each
  instruction gives, and the exact divide and root).
- **Exact costs 111 cycles a cell step** over Newton's estimate, for three divisions and
  a root. The scattering here divides each random word by 2^24; a thread's line does that
  by a product.
- **The lanes' cost is the copying**, about 100 cycles for a word of 32 rays into `Dst`
  and 214 back. Dividing by the way again costs less there than bringing in the distances
  to the walls: three words more in and out are 900 cycles, all of the step's work 206.
- **They pay from 9 rays on** in the cell step and 13 in the scattering, against the
  float instructions one ray at a time.
- `sfpi`'s constants crash the compiler in a build with `enable_trisc2_rvv` (sfpi 7.89.0,
  with the precompiled header), so the lanes are in the build without it and its vector
  copies in assembly.
