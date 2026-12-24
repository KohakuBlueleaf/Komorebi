// Page reads probe, compute: nothing to do.
#include <stdint.h>

#include "api/compute/common.h"
#include "komorebi/device/km_worker.hpp"

void kernel_main() {
    km::Compute compute;
    compute.run([](const km_command_t&) {});
}
