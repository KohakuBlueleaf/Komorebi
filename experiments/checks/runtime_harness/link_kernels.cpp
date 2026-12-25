// A link core's movers: the runtime's loop, and for a RUN's service command the
// runtime's message service (km_link.hpp). KMSIM_LINK: the CPU's link, 0 the reader's.
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "checks.hpp"
#include "komorebi/device/links/km_link.hpp"
#include "komorebi/device/km_worker.hpp"

namespace {

    // As km_pages.hpp's pages_serve, by a handler of the cases' own: a build without
    // the page path refuses its handler.
    template <typename Kernel>
    bool serve(const Kernel& kernel, const km_command_t& command, uint32_t word) {
        if (km::handler(command) != scen::kHandlerServe) {
            return true;
        }
        const uint32_t code = km::link_messages(kernel, command);
        if (code != km::kGaveNone) {
            kernel.gave_up(
                word, code, km::kWherePages, km::slot(command), command.sequence
            );
        }
        return code == km::kGaveNone;
    }

}  // namespace

#if KMSIM_LINK == 0
void kmsim_link_core_reader_main() {
    km::Reader reader;
    km::pages_held = {1, 0, 64, 1, 0, 2};
    reader.run([&](const km_command_t& command) {
        serve(reader, command, km::kStReader);
    });
}
#else
void kmsim_link_core_writer_main() {
    km::Writer writer;
    km::pages_held = {1, 0, 64, 1, 1, 2};
    writer.run([&](const km_command_t& command) {
        return serve(writer, command, km::kStWriter);
    });
}
#endif
