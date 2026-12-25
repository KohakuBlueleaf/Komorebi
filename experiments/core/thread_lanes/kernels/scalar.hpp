// The two segments of path.py's thread a ray at a time, as the thread compiler writes
// them; `Math` says how a division and a square root are made.
#pragma once

#include <stdint.h>

#include "../../../../src/komorebi_native/include/komorebi/device/core/km_float.hpp"
#include "layout.hpp"

#if !KM_FLOAT_INSTRUCTIONS
extern "C" float __divsf3(float, float);
extern "C" float __ieee754_sqrtf(float);
#endif

namespace scalar {

    using Word __attribute__((may_alias)) = uint32_t;

    constexpr float kNone = 1e30f;
    constexpr uint32_t kOutside = 4096;

    struct Vector {
        float at[3];
    };

    inline uint32_t bits(float x) {
        return __builtin_bit_cast(uint32_t, x);
    }

    inline float number(uint32_t x) {
        return __builtin_bit_cast(float, x);
    }

    // The compiler library's: rounded to nearest, in integers.
    struct Library {
        static float divide(float a, float b) {
            return __divsf3(a, b);
        }

        static float root(float x) {
            return __ieee754_sqrtf(x);
        }
    };

    // An estimate from the bits and Newton steps, in products and sums.
    struct Newton {
        static float divide(float a, float b) {
            float y = number(0x7EF311C7 - (bits(b) & 0x7FFFFFFF));
            const float size = number(bits(b) & 0x7FFFFFFF);
            y = y * (2.0f - size * y);
            y = y * (2.0f - size * y);
            y = y * (2.0f - size * y);
            const float q = a * y;
            const float near = q + (a - q * size) * y;
            return b < 0.0f ? -near : near;
        }

        static float root(float x) {
            float y = number(0x5F3759DF - (bits(x) >> 1));
            const float half = 0.5f * x;
            y = y * (1.5f - half * y * y);
            y = y * (1.5f - half * y * y);
            y = y * (1.5f - half * y * y);
            return x * y;
        }
    };

    // A thread's: the same estimates, then rounded as numpy's by the remainder.
    struct Exact {
        static float divide(float a, float b) {
            return km::quotient(a, b);
        }

        static float root(float x) {
            return km::root(x);
        }
    };

    inline float dot(const Vector& a, const Vector& b) {
        return a.at[0] * b.at[0] + a.at[1] * b.at[1] + a.at[2] * b.at[2];
    }

    template <typename Math>
    inline Vector unit(const Vector& a) {
        const float size = Math::divide(1.0f, Math::root(dot(a, a)));
        return {{a.at[0] * size, a.at[1] * size, a.at[2] * size}};
    }

    inline uint32_t mix(uint32_t x) {
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        x *= 0x846CA68Bu;
        return x ^ x >> 16;
    }

    inline uint32_t step(uint32_t x) {
        x ^= x << 13;
        x ^= x >> 17;
        return x ^ x << 5;
    }

    inline float part(uint32_t random) {
        return static_cast<float>(random >> 8) * (1.0f / 16777216.0f);
    }

    template <typename Math>
    inline float meet(const float* sphere, const Vector& origin, const Vector& way) {
        if (sphere[3] == 0.0f) {
            return kNone;
        }
        const Vector off = {
            {
                origin.at[0] - sphere[0],
                origin.at[1] - sphere[1],
                origin.at[2] - sphere[2]
            }
        };
        const float half = dot(off, way);
        const float inside = half * half - dot(off, off) + sphere[3] * sphere[3];
        if (inside <= 0.0f) {
            return kNone;
        }
        const float far = -half - Math::root(inside);
        return far > 0.001f ? far : kNone;
    }

    template <typename Math>
    inline uint32_t next_cell(uint32_t cell, const Vector& origin, const Vector& way) {
        float nearest = kNone;
        uint32_t after = kOutside, stride = 1;
        for (uint32_t axis = 0; axis < 3; axis++) {
            const uint32_t at = cell / stride % 16;
            const float along = way.at[axis];
            if (along > 0.0f) {
                const float far = (
                    Math::divide(static_cast<float>(at + 1) - origin.at[axis], along)
                );
                if (far < nearest) {
                    nearest = far;
                    after = at + 1 < 16 ? cell + stride : kOutside;
                }
            } else if (along < 0.0f) {
                const float far = (
                    Math::divide(static_cast<float>(at) - origin.at[axis], along)
                );
                if (far < nearest) {
                    nearest = far;
                    after = at > 0 ? cell - stride : kOutside;
                }
            }
            stride *= 16;
        }
        return after;
    }

    template <typename T>
    inline void get(const volatile Word* from, T& value) {
        Word* to = reinterpret_cast<Word*>(&value);
        for (uint32_t k = 0; k < sizeof(T) / 4; k++) {
            to[k] = from[k];
        }
    }

    template <typename T>
    inline void put(volatile Word* to, const T& value) {
        const Word* from = reinterpret_cast<const Word*>(&value);
        for (uint32_t k = 0; k < sizeof(T) / 4; k++) {
            to[k] = from[k];
        }
    }

    // One cell: its ball met (word far), or the next cell (word cell).
    template <typename Math>
    [[gnu::noinline]] void walk(const float* cells, uint32_t* frames) {
        for (uint32_t ray = 0; ray < layout::kLanes; ray++) {
            volatile Word* frame = frames + ray * layout::kFrameWords;
            Vector origin, way;
            uint32_t cell;
            get(frame + layout::kOrigin, origin);
            get(frame + layout::kWay, way);
            get(frame + layout::kCell, cell);
            const float far = (
                meet<Math>(cells + cell * layout::kCellWords, origin, way)
            );
            if (!(far < kNone)) {
                cell = next_cell<Math>(cell, origin, way);
            }
            put(frame + layout::kFar, far);
            put(frame + layout::kCell, cell);
        }
    }

    // A ball met: its light and colour, the point, a way off it.
    template <typename Math>
    [[gnu::noinline]] void scatter(const float* cells, uint32_t* frames) {
        for (uint32_t ray = 0; ray < layout::kLanes; ray++) {
            volatile Word* frame = frames + ray * layout::kFrameWords;
            Vector origin, way, carried, light, ball;
            uint32_t random, cell;
            float far;
            get(frame + layout::kRandom, random);
            get(frame + layout::kOrigin, origin);
            get(frame + layout::kWay, way);
            get(frame + layout::kCarried, carried);
            get(frame + layout::kLight, light);
            get(frame + layout::kCell, cell);
            get(frame + layout::kFar, far);
            const float* sphere = cells + cell * layout::kCellWords;
            for (uint32_t k = 0; k < 3; k++) {
                light.at[k] = light.at[k] + sphere[7] * carried.at[k];
                carried.at[k] = carried.at[k] * sphere[4 + k];
                origin.at[k] = origin.at[k] + far * way.at[k];
            }
            random = mix(random);
            uint32_t word = random;
            float size = 2.0f;
            while (size > 1.0f || size < 0.0001f) {
                for (uint32_t k = 0; k < 3; k++) {
                    word = step(word);
                    ball.at[k] = 2.0f * part(word) - 1.0f;
                }
                size = dot(ball, ball);
            }
            size = Math::divide(1.0f, Math::root(size));
            for (uint32_t k = 0; k < 3; k++) {
                const float normal = Math::divide(origin.at[k] - sphere[k], sphere[3]);
                ball.at[k] = ball.at[k] * size + normal * 1.0001f;
            }
            way = unit<Math>(ball);
            put(frame + layout::kRandom, random);
            put(frame + layout::kOrigin, origin);
            put(frame + layout::kWay, way);
            put(frame + layout::kCarried, carried);
            put(frame + layout::kLight, light);
        }
    }

}  // namespace scalar
