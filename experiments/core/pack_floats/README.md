# What pack's CPU gives for a float

A Blackhole core's compute CPUs have float instructions, which the compute option
`enable_trisc2_rvv` lets the compiler use on pack. This says what each of them gives,
against numpy's fp32 and bit for bit, and what the lines of a thread
([thread programs](../../../docs/reference/thread-programs.md)) give, which must be what
Python gives with `np.float32`.

```
python experiments/core/pack_floats/floats.py          # each instruction, and software
python experiments/core/pack_floats/lines.py           # a thread's lines, on a card
python experiments/core/pack_floats/lines.py --host    # the same C++ on this machine
python experiments/core/pack_floats/cost.py            # a product, a divide, a root
```

One card, 2026-12-25. One NaN counts as another: the CPU makes 7fc00000, x86 ffc00000.

## The instructions

`floats.py` runs each over every pair of 84 edges (zeros, denormals, the least and the
largest numbers, infinities, NaN, halves, around 2^23, 2^24, 2^31, 2^32, 2^126, both
signs), over 983,040 random bit patterns, and over as many numbers of 2^-16 to 2^16.

| Operation | Against numpy's fp32 |
|---|---|
| `fadd.s`, `fsub.s`, `fmul.s` | equal, but a denormal is read as a zero and given as one |
| `feq.s`, `flt.s`, `fle.s` | equal, denormals too |
| `fcvt.s.w`, `fcvt.s.wu` (an integer to a float) | equal |
| **`fcvt.w.s`, `fcvt.wu.s` toward zero** | **rounds to nearest**: 2.75 gives 3 |
| `vfcvt.rtz.x.f.v`, `vfcvt.rtz.xu.f.v` | equal to `int(x)` |
| `vfcvt.x.f.v` | the nearest integer, half to even |
| `fmin.s`, `fmax.s` | Python's `min` and `max`, but for a NaN and for zeros of both signs |
| `fmadd.s` | neither one rounding nor two: 132,930 of 983,040 sums are not `a * b + c` |
| `fdiv.s`, `fsqrt.s` | the CPU has none; a kernel that holds one is refused at its load |
| the compiler's software float | equal in everything, denormals too |

The C library's `exp` and `log` are within 0.9 units of the last place, its `sin` and
`cos` within 1.3, whichever of the two does their arithmetic. **From an angle of 201 on
its `sin` and `cos` are wrong** in either build (`cos(9637)` is -inf), so a thread's
bring an angle over 128 to an eighth of a turn themselves: within 2.5 units, up to the
largest float.

## A thread's lines

[km_float.hpp](../../../src/komorebi_native/include/komorebi/device/core/km_float.hpp)
has what is not one instruction:

- **`a / b` and `math.sqrt`**: an estimate in floats less than one unit off, then the
  remainder in integers, whose low 32 bits are all of it, says whether the next number
  is nearer. Outside 2^-48 to 2^48 (2^-63 to 2^62 for the root) the C library's.
- **`int(x)`** from the bits; **`a % b`** by integer remainders, exactly; **`a // b`**
  from what `%` leaves, as numpy does it (`1 // 0.1` is 9).
- **No line is rearranged.** The runtime compiles kernels with `-ffast-math`, which makes
  `x / 3.0` a product, `a / c + b / c` one quotient and `a * b + c` an `fmadd`.
  `KM_FLOATS_BEGIN` turns that off around the threads' code. It must not reach code of
  the vector unit, which then does not compile.

`lines.py` runs 27 lines over 12,582,912 pairs: the edges, random bit patterns, numbers of
2^-16 to 2^16, pairs whose quotient or root lies next to the middle of two floats, and
pairs whose quotient lies under 2^-126.

| Lines | Blackhole, not numpy's | of them without a denormal | software (Wormhole's) and the host |
|---|---:|---:|---:|
| `a / b`, `sqrt(a)`, `a / 3.0`, and `a / c` carried by a `go` | 0 | 0 | 0 |
| `int(a)`, `floor(a)`, `abs(a)`, `min`, `max`, a merge by `km.max` | 0 | 0 | 0 |
| `==`, `!=`, `<`, `<=`, `>`, `>=`, `not a < b`, `1 if a else 0`, NaN and infinities too | 0 | 0 | 0 |
| `a + b`, `a - b`, `a * b`, `a * b + c`, `a // b`, `a % b`, `a / c + b / c`, a merge by `km.add` | some | 0 | 0 |
| `a / 1024.0`, a product as by every power of two | some | 0 | 0 |

(The software ran on this card over 8,388,608 pairs, the host 262,144.)

`cost.py` times a loop on one core whose turn needs the last one's result: a turn with an
addition takes 4 cycles, a product 2 more, a divide 62 more and a square root 59 more.

A cell step of path tracing, three divisions and a root among it, takes 314 cycles so,
203 with an estimate alone and 1,695 in software
([thread_lanes](../thread_lanes/README.md)).
