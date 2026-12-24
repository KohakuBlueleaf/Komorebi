// Page reads probe, reader: random pages of a DRAM tensor, `window` in flight, each
// slot's read under a transaction id; nothing looks at them.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "komorebi/device/km_worker.hpp"
#include "probe.h"

namespace {

    uint32_t mix(uint32_t value) {
        value ^= value >> 16;
        value *= 0x7FEB352Du;
        value ^= value >> 15;
        value *= 0x846CA68Bu;
        return value ^ (value >> 16);
    }

    uint32_t id_of(uint32_t slot) {
        return 1 + slot % kIds;
    }

}  // namespace

void kernel_main() {
    km::Reader reader;
    reader.run([&](const km_command_t& command) {
        if (km::handler(command) != kHandlerRead) {
            return;
        }
        const uint32_t reads = command.a0, window = command.a1;
        const uint32_t pages = command.a3, bytes = command.a4;
        const InterleavedAddrGen<true> table = {
            .bank_base_address = command.a2, .page_size = bytes
        };
        const uint32_t to = get_write_ptr(kCbPages);
        uint32_t state = mix(reader.args().me + 1);
        uint32_t issued = 0, landed = 0;
        while (landed < reads) {
            while (issued < reads && issued - landed < window) {
                const uint32_t slot = issued % window;
                noc_async_read_set_trid(id_of(slot));
                noc_async_read(
                    table.get_noc_addr(state % pages), to + slot * bytes, bytes
                );
                state = mix(state + issued);
                issued++;
            }
            if (!reader.wait([&] {
                return (
                    ncrisc_noc_read_with_transaction_id_flushed(
                        noc_index, id_of(landed % window)
                    )
                );
            })) {
                break;
            }
            landed++;
        }
        noc_async_read_set_trid(0);
    });
}
