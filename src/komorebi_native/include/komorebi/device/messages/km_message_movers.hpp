// The movers of a class with handlers beside its message loop: what the runtime's
// reader and writer (kernels/messages/) do before READY and for a RUN, as calls.
#pragma once

#include <stdint.h>

#if defined(KM_LINKS)
#include "km_blocks.hpp"
#elif defined(KM_DELIVER)
#include "km_deliver.hpp"
#endif
#if defined(KM_MESSAGES_FETCH) && defined(COMPILE_FOR_BRISC)
#include "km_fetch.hpp"
#endif
#include "km_messages.hpp"
#include "../km_worker.hpp"

namespace km {

    // The reader's start, before READY (nobody sends yet): its queue and its fetches'
    // area zeroed. False: a write stalled.
    template <typename ReaderType>
    inline bool messages_open(ReaderType& reader) {
        const bool filled = messages_zero_fill(reader);
#if defined(KM_MESSAGES_FETCH) && defined(COMPILE_FOR_BRISC)
        FetchReads::clear();
#endif
        return filled;
    }

    // The reader's part of a RUN: this core's queue and, with KM_MESSAGES_FETCH, the
    // pages compute asks for (`filled`: messages_open's).
    template <typename ReaderType>
    inline void messages_take(
        ReaderType& reader, const km_command_t& command, bool filled
    ) {
#if defined(KM_MESSAGES_FETCH) && defined(COMPILE_FOR_BRISC)
        messages_reader(reader, command, filled, FetchReads());
#elif !defined(KM_MESSAGES_FETCH)
        messages_reader(reader, command, filled);
#endif
    }

    // The writer's part of a RUN: this core's messages (another card's: KM_LINKS in
    // blocks, KM_DELIVER by the link service). True: the run ended.
    template <typename WriterType>
    inline bool messages_give(WriterType& writer, const km_command_t& command) {
#if defined(KM_LINKS)
        return messages_writer(writer, command, Blocks(writer, command));
#elif defined(KM_DELIVER)
        return messages_writer(writer, command, DeliverOut());
#else
        return messages_writer(writer, command);
#endif
    }

}  // namespace km
