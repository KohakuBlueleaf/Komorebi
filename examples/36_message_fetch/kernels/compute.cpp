// Message fetch example, compute: a thread asks for the page its state names; its core
// goes on with other messages, and the thread goes on as `read` when the page is in L1.
#include <stdint.h>

#include "api/compute/common.h"
#include "komorebi/device/messages/km_messages.hpp"
#include "komorebi/device/km_worker.hpp"
#include "fetch.h"

void kernel_main() {
    km::Compute compute;
    const uint32_t results_address = compute.arg(km::kMessagesCArgs);
    compute.run([&](const km_command_t& command) {
        if (km::handler(command) != kHandlerWalk) {
            return;
        }
        const uint32_t threads = command.a0, steps = command.a1;
        const uint32_t table = command.a2, pages = command.a3, bytes = command.a4;
        const uint32_t moves = command.a5;
        const bool waits = command.a6 != 0;
        km::Messages messages(compute, command);
        const uint32_t rank = messages.rank(), count = messages.count();
        uint32_t reads = 0, reports = 0, sum = 0, state = 0, wrong = 0, rejected = 0;
        uint32_t message[kMessageWords] = {};
        if (messages.seeding()) {
            for (uint32_t index = 0; index < threads; index++) {
                message[kMsgOrigin] = rank;
                message[kMsgState] = mix(rank * threads + index + 1);
                message[kMsgSteps] = steps;
                rejected += !messages.send(rank, message);
            }
            messages.seeded();
        }
        auto wanted = [&] {
            return km::FetchPages{table, bytes, message[kMsgState] % pages};
        };
        // The thread's page, `words`: its first and last words name it, one between is
        // the thread's.
        auto take = [&](const volatile tt_l1_ptr uint32_t* words) {
            const uint32_t page = message[kMsgState] % pages, last = bytes / 4 - 1;
            wrong += words[0] != page || words[last] != ~page;
            const uint32_t word = words[1 + (message[kMsgState] >> 7) % (last - 1)];
            message[kMsgSum] += word;
            message[kMsgState] = mix(message[kMsgState] + word);
            message[kMsgSteps]--;
            reads++;
        };
        // After a page: the end, another rank, or the next page from here.
        auto leaves = [&] {
            if (message[kMsgSteps] == 0) {
                messages.forward(message[kMsgOrigin], message, kHandlerReport);
                return true;
            }
            if (moves != 0 && message[kMsgSteps] % moves == 0) {
                messages.forward(message[kMsgState] % count, message, kHandlerWalk);
                return true;
            }
            return false;
        };
        while (km::Packet packet = messages.next()) {
            for (uint32_t index = 0; index < packet.count; index++) {
                const volatile tt_l1_ptr uint32_t* incoming = packet[index];
                for (uint32_t word = 1; word <= kMsgSum; word++) {
                    message[word] = incoming[word];
                }
                switch (messages.handler()) {
                    case kHandlerWalk:
                        if (!waits) {
                            messages.fetch(wanted(), message, kHandlerRead);
                            break;
                        }
                        do {
                            const km::Body page = messages.fetch_now(wanted());
                            if (!page) {
                                return;  // the run gave up
                            }
                            take(page.words());
                        } while (!leaves());
                        break;
                    case kHandlerRead:
                        take(packet.page(index).words());
                        if (!leaves()) {
                            messages.fetch(wanted(), message, kHandlerRead);
                        }
                        break;
                    case kHandlerReport:
                        reports++;
                        wrong += message[kMsgOrigin] != rank;
                        sum += message[kMsgSum];
                        state += message[kMsgState];
                        messages.consume();
                        break;
                    default:
                        wrong++;
                        messages.consume();
                }
            }
            messages.done(packet);
        }
        UNPACK(({
            volatile tt_l1_ptr uint32_t* result_words = km::l1(results_address);
            result_words[kResReads] = reads;
            result_words[kResReports] = reports;
            result_words[kResSum] = sum;
            result_words[kResState] = state;
            result_words[kResWrong] = wrong;
            result_words[kResRejected] = rejected;
            result_words[kResRun] = command.sequence;
        }));
    });
}
