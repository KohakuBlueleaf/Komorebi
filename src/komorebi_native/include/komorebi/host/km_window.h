/* The function behind a window of _km_host (Device.window), for a native library that
 * writes through one without linking tt-metal: Window.port() gives both as numbers. */
#pragma once

#include <stdint.h>

/* Writes `count` words at byte `offset` of `window`, in any order. All are on their way
 * when it returns. */
typedef void (*KmWindowWrite)(
    void* window, uint64_t offset, const uint32_t* words, uint64_t count
);
