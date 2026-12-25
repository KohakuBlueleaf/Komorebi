// Generic reader of a dynamic program: a dynamic handler takes this core's queue;
// every other command is a NOP here.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#if defined(KM_DELIVER)
#include "komorebi/device/messages/km_deliver.hpp"
#endif
#if defined(KM_MESSAGES_FETCH)
#include "komorebi/device/messages/km_fetch.hpp"
#endif
#include "komorebi/device/messages/km_messages.hpp"
#include "komorebi/device/km_worker.hpp"

void kernel_main() {
    km::Reader reader;
    const uint32_t messages_handlers = reader.arg(0);
    const bool filled = km::messages_zero_fill(
        reader
    );  // before READY: nobody sends yet
#if defined(KM_MESSAGES_FETCH)
    km::FetchReads::clear();
#endif
    reader.run([&](const km_command_t& command) {
        if (KM_IS_DYNAMIC(messages_handlers, km::handler(command))) {
#if defined(KM_MESSAGES_FETCH)
            km::messages_reader(reader, command, filled, km::FetchReads());
#else
            km::messages_reader(reader, command, filled);
#endif
        }
    });
}
