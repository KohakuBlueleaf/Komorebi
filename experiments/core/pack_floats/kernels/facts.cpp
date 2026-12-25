// Each float instruction of pack's CPU, or without them the compiler's software float,
// over a page of operands; the results' bits to the output page.
#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "../../../../src/komorebi_native/include/komorebi/device/core/km_float.hpp"
#include "layout.hpp"

#ifdef TRISC_PACK
KM_FLOATS_BEGIN

namespace {

    inline float number(uint32_t bits) {
        return __builtin_bit_cast(float, bits);
    }

    inline uint32_t bits(float x) {
        return __builtin_bit_cast(uint32_t, x);
    }

#define KM_FLOAT_CXX(name, expression)                                              \
    __attribute__((noinline)) uint32_t name(uint32_t a, uint32_t b, uint32_t c) {   \
        const float x = number(a), y = number(b), z = number(c);                    \
        (void)y, (void)z;                                                           \
        return expression;                                                          \
    }

    // The C library's, on the instructions or on the software of the build.
    KM_FLOAT_CXX(exponential, bits(__builtin_expf(x)))
    KM_FLOAT_CXX(logarithm, bits(__builtin_logf(x)))
    KM_FLOAT_CXX(sine, bits(km::sine(x)))
    KM_FLOAT_CXX(cosine, bits(km::cosine(x)))

#if defined(__riscv_vector)

    // Of the operands' bits a and b in registers fa and fb; `out` an integer register.
#define KM_TO_INT(name, text)                                                       \
    inline uint32_t name(uint32_t a, uint32_t b, uint32_t c) {                      \
        float x = number(a), y = number(b), z = number(c), t;                       \
        uint32_t out;                                                               \
        asm volatile(text                                                           \
                     : [out] "=&r"(out), [t] "=&f"(t)                               \
                     : [x] "f"(x), [y] "f"(y), [z] "f"(z), [a] "r"(a)               \
                     : "v1", "v2");                                                 \
        return out;                                                                 \
    }
#define KM_TO_FLOAT(name, text) KM_TO_INT(name, text "; fmv.x.w %[out], %[t]")
#define KM_VECTOR(name, text)                                                       \
    KM_TO_INT(                                                                      \
        name,                                                                       \
        "vsetivli zero, 1, e32, m1, ta, ma; vfmv.s.f v1, %[x]; " text               \
        "; vmv.x.s %[out], v2"                                                      \
    )

    KM_TO_FLOAT(add, "fadd.s %[t], %[x], %[y]")
    KM_TO_FLOAT(subtract, "fsub.s %[t], %[x], %[y]")
    KM_TO_FLOAT(multiply, "fmul.s %[t], %[x], %[y]")
    KM_TO_FLOAT(fused, "fmadd.s %[t], %[x], %[y], %[z]")
    KM_TO_INT(equal, "feq.s %[out], %[x], %[y]")
    KM_TO_INT(less, "flt.s %[out], %[x], %[y]")
    KM_TO_INT(at_most, "fle.s %[out], %[x], %[y]")
    KM_TO_FLOAT(least, "fmin.s %[t], %[x], %[y]")
    KM_TO_FLOAT(most, "fmax.s %[t], %[x], %[y]")
    KM_TO_FLOAT(from_signed, "fcvt.s.w %[t], %[a]")
    KM_TO_FLOAT(from_unsigned, "fcvt.s.wu %[t], %[a]")
    KM_TO_INT(to_signed, "fcvt.w.s %[out], %[x], rtz")
    KM_TO_INT(to_unsigned, "fcvt.wu.s %[out], %[x], rtz")
    KM_VECTOR(vector_signed, "vfcvt.rtz.x.f.v v2, v1")
    KM_VECTOR(vector_unsigned, "vfcvt.rtz.xu.f.v v2, v1")
    KM_VECTOR(vector_nearest, "vfcvt.x.f.v v2, v1")

#else

    KM_FLOAT_CXX(add, bits(x + y))
    KM_FLOAT_CXX(subtract, bits(x - y))
    KM_FLOAT_CXX(multiply, bits(x * y))
    KM_FLOAT_CXX(fused, bits(x * y + z))
    KM_FLOAT_CXX(equal, x == y)
    KM_FLOAT_CXX(less, x < y)
    KM_FLOAT_CXX(at_most, x <= y)
    KM_FLOAT_CXX(least, bits(y < x ? y : x))
    KM_FLOAT_CXX(most, bits(y > x ? y : x))
    KM_FLOAT_CXX(from_signed, bits(static_cast<float>(static_cast<int32_t>(a))))
    KM_FLOAT_CXX(from_unsigned, bits(static_cast<float>(a)))
    KM_FLOAT_CXX(to_signed, static_cast<uint32_t>(static_cast<int32_t>(x)))
    KM_FLOAT_CXX(to_unsigned, static_cast<uint32_t>(x))
    KM_FLOAT_CXX(vector_signed, 0)
    KM_FLOAT_CXX(vector_unsigned, 0)
    KM_FLOAT_CXX(vector_nearest, 0)

#endif

    using Operation = uint32_t (*)(uint32_t, uint32_t, uint32_t);

    template <Operation Of>
    void all(const uint32_t* in, volatile uint32_t*& out) {
        for (uint32_t k = 0; k < layout::kCount; k++) {
            *out++ = Of(in[k], in[layout::kCount + k], in[2 * layout::kCount + k]);
        }
    }

    template <Operation... Each>
    void operations(const uint32_t* in, volatile uint32_t* out) {
        static_assert(sizeof...(Each) == layout::kOperations);
        (all<Each>(in, out), ...);
    }

}  // namespace
KM_FLOATS_END
#endif

void kernel_main() {
    const uint32_t nonce = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(layout::kCbIn, layout::kCbOut);
    cb_wait_front(layout::kCbIn, 1);
    const uint32_t in_address = get_tile_address(layout::kCbIn, 0);
    const uint32_t out_address = get_tile_address(layout::kCbOut, 0);
#ifdef TRISC_PACK
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_address);
    operations<
        add, subtract, multiply, fused, equal, less, at_most, least, most, from_signed,
        from_unsigned, to_signed, to_unsigned, vector_signed, vector_unsigned,
        vector_nearest, exponential, logarithm, sine, cosine>(
        reinterpret_cast<const uint32_t*>(in_address), out + layout::kHead
    );
    asm volatile("fence" ::: "memory");
    out[0] = nonce;
    asm volatile("fence" ::: "memory");
    (void)out[0];
    cb_reserve_back(layout::kCbOut, 1);
    cb_push_back(layout::kCbOut, 1);
#else
    (void)in_address;
    (void)out_address;
    (void)nonce;
#endif
}
