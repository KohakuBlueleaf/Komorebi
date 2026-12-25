// The floats of a thread's lines, numpy's fp32 bit for bit on every chip and the host;
// but the float instructions of Blackhole's CPUs read and write a denormal as a zero.
#pragma once

#include <stdint.h>

#include "km_bits.hpp"

// Around a thread's lines: without the runtime's -ffast-math, x / 3 is no product and
// a * b + c two roundings. Code of the vector unit does not compile inside.
#if defined(__riscv)
#define KM_FLOATS_BEGIN         \
    _Pragma("GCC push_options") \
        _Pragma("GCC optimize(\"no-fast-math\", \"fp-contract=off\")")
#define KM_FLOATS_END _Pragma("GCC pop_options")
#else
#define KM_FLOATS_BEGIN
#define KM_FLOATS_END
#endif

// Whether this CPU's floats are instructions: pack's with the compute option
// enable_trisc2_rvv. It has none for `/` and the root, which the compiler emits still.
#if defined(__riscv_flen)
#define KM_FLOAT_INSTRUCTIONS 1
#else
#define KM_FLOAT_INSTRUCTIONS 0
#endif

// Kept in L1 beside the code, a section each: the stack shares 4 KB with the rest.
#if defined(__riscv)
#define KM_IN_L1(name) __attribute__((section(".text.km_" #name)))
#else
#define KM_IN_L1(name)
#endif

// One copy in the kernel, wherever it is called: a core's kernel buffer is small.
#define KM_ONCE __attribute__((noinline))

#if KM_FLOAT_INSTRUCTIONS
// The option takes link-time optimisation from pack's object. What that did for the
// stack: the runtime's constant pointers folded away, kernel_main part of _start.
namespace ckernel {
    extern volatile tt_reg_ptr uint32_t* pc_buf_base KM_IN_L1(pc_buf);
    extern volatile tt_reg_ptr uint32_t* regfile KM_IN_L1(regfile);
    extern volatile tt_reg_ptr uint32_t* mailbox_base[4] KM_IN_L1(mailbox);
}  // namespace ckernel

inline __attribute__((always_inline)) void kernel_main();
#endif

KM_FLOATS_BEGIN

// Where math.sqrt, exp and log note an error, which nobody reads. The C library's own
// brings its whole state along, 1.7 KB, more than a compute CPU has.
extern "C" __attribute__((weak)) int* __errno() {
    static int noted KM_IN_L1(noted);
    return &noted;
}

#if KM_FLOAT_INSTRUCTIONS
// What the C library's exp, log, sin and cos call for their arithmetic: the
// instructions, not libgcc's software.
extern "C" {
__attribute__((weak, used)) float __addsf3(float a, float b) {
    return a + b;
}

__attribute__((weak, used)) float __subsf3(float a, float b) {
    return a - b;
}

__attribute__((weak, used)) float __mulsf3(float a, float b) {
    return a * b;
}

__attribute__((weak, used)) float __floatsisf(int32_t x) {
    return static_cast<float>(x);
}

__attribute__((weak, used)) float __floatunsisf(uint32_t x) {
    return static_cast<float>(x);
}

// The C library's own, in integers.
float __divsf3(float a, float b);
float __ieee754_sqrtf(float x);
}
#endif

namespace km {

    inline float float_of(uint32_t bits) {
        return __builtin_bit_cast(float, bits);
    }

    inline uint32_t bits_of(float x) {
        return __builtin_bit_cast(uint32_t, x);
    }

    // int(x), mod 2^32; 0 of an infinity or NaN. From the bits, the one place a float
    // becomes an integer: the CPU's conversion rounds to nearest whatever is asked.
    inline uint32_t whole(float x) {
        const uint32_t bits = bits_of(x);
        const int32_t up = static_cast<int32_t>(bits >> 23 & 0xFF) - 150;
        const uint32_t digits = (bits & 0x7FFFFF) | 0x800000;
        uint32_t size = 0;
        if (up < 0) {
            size = up > -24 ? digits >> -up : 0;
        } else if (up < 32) {
            size = digits << up;
        }
        return bits >> 31 != 0 ? 0u - size : size;
    }

    inline float magnitude(float x) {
        return float_of(bits_of(x) & 0x7FFFFFFF);
    }

    inline float floor_of(float x) {
        if (!(magnitude(x) < 8388608.0f)) {  // 2^23: a whole number already
            return x;
        }
        const float toward_zero = static_cast<float>(static_cast<int32_t>(whole(x)));
        return toward_zero > x ? toward_zero - 1.0f : toward_zero;
    }

#if KM_FLOAT_INSTRUCTIONS
    // c - a * b and a * b + c as the CPU makes them: the product to 27 digits at
    // least, where IEEE's keeps all 48. For the two estimates below, nothing else.
    inline float left_of(float c, float a, float b) {
        float out;
        asm("fnmsub.s %0, %1, %2, %3" : "=f"(out) : "f"(a), "f"(b), "f"(c));
        return out;
    }

    inline float added(float a, float b, float c) {
        float out;
        asm("fmadd.s %0, %1, %2, %3" : "=f"(out) : "f"(a), "f"(b), "f"(c));
        return out;
    }

    // The 24 digits of a normal number, as a whole one.
    inline uint32_t digits_of(uint32_t bits) {
        return (bits & 0x7FFFFF) | 0x800000;
    }

    // a / b, rounded as IEEE's: an estimate less than a unit off, then the remainder,
    // whose low 32 bits are all of it, tells the nearer. No quotient lies halfway.
    KM_ONCE inline float quotient(float a, float b) {
        const uint32_t from = bits_of(a), by = bits_of(b);
        const auto far = [](uint32_t bits) {  // not of 2^-48 to 2^48: nor 0, nor NaN
            return (bits >> 23 & 0xFF) - 79 >= 96;
        };
        if (__builtin_expect(far(from) || far(by), 0)) {
            return __divsf3(a, b);
        }
        const float rough = float_of(0x7EF32400 - by);  // 1 / b to 5e-2, then 1.3e-3
        const float y = rough * left_of(2.00129393f, b, rough);
        float near = a * y;  // to 1.3e-3, then 1.7e-6
        near = added(left_of(a, near, b), y, near);
        near = added(left_of(a, near, b), y, near);
        const uint32_t digits = digits_of(from), divisor = digits_of(by);
        const uint32_t dividend = digits << (digits < divisor) << 23;
        const uint32_t rest = dividend - digits_of(bits_of(near)) * divisor;
        if (__builtin_expect(2 * rest + divisor > 2 * divisor, 0)) {
            return float_of(bits_of(near) + (static_cast<int32_t>(rest) > 0 ? 1 : -1));
        }
        return near;
    }

    // The square root, rounded as IEEE's, in the same way.
    KM_ONCE inline float root(float x) {
        const uint32_t from = bits_of(x);
        if (__builtin_expect((from >> 23) - 64 >= 126, 0)) {
            return __ieee754_sqrtf(x);  // negative, 0 and NaN among them
        }
        const float rough = float_of(0x5F1FFFF9 - (from >> 1));  // 1 / root to 3e-2
        const float half = 0.35197613f * rough * left_of(2.38924456f, x * rough, rough);
        float near = x * (half + half);  // to 7e-4, then 7e-7
        near = added(left_of(x, near, near), half, near);
        near = added(left_of(x, near, near), half, near);
        const uint32_t units = digits_of(bits_of(near));
        const uint32_t square = digits_of(from) << (24 - (from >> 23 & 1));
        const uint32_t rest = square - units * units;
        if (__builtin_expect(rest + units - 1 >= 2 * units, 0)) {
            return float_of(bits_of(near) + (static_cast<int32_t>(rest) > 0 ? 1 : -1));
        }
        return near;
    }
#else
    inline float quotient(float a, float b) {
        return a / b;
    }

    inline float root(float x) {
        return __builtin_sqrtf(x);
    }
#endif

#if defined(__riscv)
    // An angle of 128 or more as quarter turns, mod 4, and the rest of it, at most an
    // eighth of a turn either way: the C library here has no right one from 201 on.
    KM_ONCE inline float turned(uint32_t bits, uint32_t& quarters) {
        // The binary digits of 2 / pi, after 32 zeros. Those before `at` make whole
        // turns, so the low 96 bits of the product with the 96 from there are all.
        static const uint32_t kDigits[] KM_IN_L1(digits) = {
            0,
            0xA2F9836E,
            0x4E441529,
            0xFC2757D1,
            0xF534DDC0,
            0xDB629599,
            0x3C439041,
            0xFE5163AB
        };
        const uint32_t digits = (bits & 0x7FFFFF) | 0x800000;
        const uint32_t at = (bits >> 23 & 0xFF) - 120, down = at % 32;
        const auto word = [&](uint32_t k) {
            const uint32_t* from = kDigits + at / 32 + k;
            return down == 0 ? from[0] : from[0] << down | from[1] >> (32 - down);
        };
        uint64_t turn = static_cast<uint64_t>(digits * word(0)) << 32;
        turn += static_cast<uint64_t>(digits) * word(1);
        turn += static_cast<uint64_t>(digits) * word(2) >> 32;
        quarters = static_cast<uint32_t>((turn + (1ull << 61)) >> 62);
        turn -= static_cast<uint64_t>(quarters) << 62;
        const bool back = turn >> 63 != 0;
        turn = back ? 0 - turn : turn;
        uint32_t power = 97;  // of 2^-30, the high word's last bit
        for (; turn >> 62 == 0 && power > 1; power -= 2) {
            turn <<= 2;
        }
        const float rest = static_cast<float>(static_cast<uint32_t>(turn >> 32));
        const float angle = rest * 1.57079633f * float_of(power << 23);
        return back ? -angle : angle;
    }

    inline bool wide(uint32_t bits) {
        return (bits & 0x7FFFFFFF) - 0x43000000 < 0x3C800000;
    }

    KM_ONCE inline float sine(float x) {
        const uint32_t bits = bits_of(x);
        if (!wide(bits)) {
            return __builtin_sinf(x);
        }
        uint32_t quarters;
        const float rest = turned(bits, quarters);
        const float size = quarters & 1 ? __builtin_cosf(rest) : __builtin_sinf(rest);
        return ((quarters >> 1 ^ bits >> 31) & 1) != 0 ? -size : size;
    }

    KM_ONCE inline float cosine(float x) {
        const uint32_t bits = bits_of(x);
        if (!wide(bits)) {
            return __builtin_cosf(x);
        }
        uint32_t quarters;
        const float rest = turned(bits, quarters);
        const float size = quarters & 1 ? __builtin_sinf(rest) : __builtin_cosf(rest);
        return ((quarters + 1) & 2) != 0 ? -size : size;
    }
#else
    inline float sine(float x) {
        return __builtin_sinf(x);
    }

    inline float cosine(float x) {
        return __builtin_cosf(x);
    }
#endif

    // What is left of |a| over |b|, exactly, with a's sign, as C's fmod; NaN where a is
    // an infinity or NaN, or b is 0 or NaN. A step takes 8 digits of the quotient.
    KM_ONCE inline float left_over(float a, float b) {
        const uint32_t sign = bits_of(a) & 0x80000000;
        const uint32_t from = bits_of(a) ^ sign, by = bits_of(b) & 0x7FFFFFFF;
        if (from >= 0x7F800000 || by == 0 || by > 0x7F800000) {
            return float_of(0x7FC00000);
        }
        if (from < by) {
            return a;
        }
        // The digits as whole numbers, a denormal's of the least power.
        uint32_t power = from >> 23 != 0 ? from >> 23 : 1;
        const uint32_t least = by >> 23 != 0 ? by >> 23 : 1;
        uint32_t rest = (from & 0x7FFFFF) | (from >> 23 != 0 ? 0x800000 : 0);
        const uint32_t divisor = (by & 0x7FFFFF) | (by >> 23 != 0 ? 0x800000 : 0);
        for (rest %= divisor; power > least && rest != 0;) {
            const uint32_t step = power - least < 8 ? power - least : 8;
            rest = (rest << step) % divisor;
            power -= step;
        }
        if (rest == 0) {
            return float_of(sign);
        }
        const uint32_t up = 24 - bit_length(rest);
        if (up >= least) {  // a denormal
            return float_of(sign | rest << (least - 1));
        }
        return float_of(sign | ((least - up - 1) * 0x800000 + (rest << up)));
    }

    // a % b as numpy's: exact but for its last sum, with b's sign.
    inline float remainder(float a, float b) {
        const float left = left_over(a, b);
        if (left == 0.0f) {
            return float_of(bits_of(b) & 0x80000000);
        }
        return (left < 0.0f) != (b < 0.0f) ? left + b : left;
    }

    // a // b as numpy's: from what `%` leaves, so 1 // 0.1 is 9.
    KM_ONCE inline float floored(float a, float b) {
        if (b == 0.0f) {
            return quotient(a, b);
        }
        const float left = left_over(a, b);
        float whole_part = quotient(a - left, b);
        if (left != 0.0f && (left < 0.0f) != (b < 0.0f)) {
            whole_part = whole_part - 1.0f;
        }
        if (whole_part == 0.0f) {
            return float_of((bits_of(a) ^ bits_of(b)) & 0x80000000);
        }
        const float down = floor_of(whole_part);
        return whole_part - down > 0.5f ? down + 1.0f : down;
    }

}  // namespace km

KM_FLOATS_END
