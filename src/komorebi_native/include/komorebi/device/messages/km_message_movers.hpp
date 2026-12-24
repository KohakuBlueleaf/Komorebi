// The movers of a class with handlers beside its message loop: what the runtime's
// reader and writer (kernels/messages/) do before READY and for a RUN, as calls.
#pragma once

#include <stdint.h>

#if defined(KM_LINKS)
#include "../links/km_link.hpp"
#elif defined(KM_DELIVER)
#include "km_deliver.hpp"
#endif
#if defined(KM_MESSAGES_FETCH) && defined(COMPILE_FOR_BRISC)
#include "km_fetch.hpp"
#endif
#include "km_messages.hpp"
#include "../km_worker.hpp"

namespace km {

    // The reader's start, before READY (nobody sends yet): its queue, its fetches' area
    // and a link core's region (KM_LINKS) zeroed. False: a write stalled.
    template <typename ReaderType>
    inline bool messages_open(ReaderType& reader) {
        const bool filled = messages_zero_fill(reader);
#if defined(KM_MESSAGES_FETCH) && defined(COMPILE_FOR_BRISC)
        FetchReads::clear();
#endif
#if defined(KM_LINKS)
        const LinkArgs link = link_args(reader);
        // each link core (its connection is opened after this)
        if (link_core(islands_at(reader.args().control), reader.args().me)) {
            link_zero(link, messages_args(reader).message_bytes);
        }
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

    // The writer's part of a RUN: this core's messages (another island's: KM_LINKS by
    // link core 0, KM_DELIVER by the link service). True: the run ended.
    template <typename WriterType>
    inline bool messages_give(WriterType& writer, const km_command_t& command) {
#if defined(KM_LINKS)
        return messages_writer(writer, command, LinkOut(writer));
#elif defined(KM_DELIVER)
        return messages_writer(writer, command, DeliverOut());
#else
        return messages_writer(writer, command);
#endif
    }

}  // namespace km
