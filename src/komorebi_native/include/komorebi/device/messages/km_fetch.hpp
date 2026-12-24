// DRAM pages asked for inside the message loop (KM_MESSAGES_FETCH), the reader's side:
// requests in order, a page slot and a transaction id each.
#pragma once

#include <stdint.h>

#include "../core/km_core.hpp"
#include "../tensors/km_extent.hpp"
#include "../tensors/km_placement.hpp"
#include "km_messages.hpp"

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    // The reader's fetches of one run. Request k: record k mod kFetchRecordCount, slot
    // k mod KM_MESSAGES_FETCH. Compute counts them asked and freed, in the area.
    class FetchReads {
    public:
        // Before READY: what a load before left in the area is no run's.
        static void clear() {
            for (uint32_t word = 0; word < kFetchRecords / 4; word++) {
                l1(area())[word] = 0;
            }
            invalidate_l1_cache();
        }

        // A run's start; `wait` cycles is the limit of one read.
        void start(uint32_t message_bytes, uint32_t run, uint64_t wait) {
            area_ = area();
            message_bytes_ = message_bytes;
            pages_ = area_ + fetch_pages_at(message_bytes);
            run_ = run;
            wait_ = wait;
            moved_ = wall64();
            volatile tt_l1_ptr uint32_t* taken = l1(area_ + kFetchTaken);
            taken[1] = 0;
            invalidate_l1_cache();  // a fence: the run's word goes last
            taken[0] = run_;
            invalidate_l1_cache();
            noc_async_read_set_trid(kFetchOwnId);
        }

        // Lands and starts what it can. 0, or kWhereMessagesFetch (`position`, `seen`
        // say why): a request that cannot be read, or a read past the wait limit.
        uint32_t step() {
            invalidate_l1_cache();
            const uint32_t before = landed_ + issued_;
            while (landed_ != issued_ && landed(id_of(landed_))) {
                landed_++;
            }
            const uint32_t asked = counted(kFetchAsked), freed = counted(kFetchFreed);
            while (issued_ != asked && issued_ - freed < KM_MESSAGES_FETCH) {
                if (!read(
                    l1(record(issued_)),
                    pages_ + issued_ % KM_MESSAGES_FETCH * KM_MESSAGES_FETCH_BYTES,
                    id_of(issued_)
                )) {
                    return kWhereMessagesFetch;
                }
                issued_++;
            }
            if (landed_ + issued_ != before) {
                moved_ = wall64();
            }
            const uint32_t now_asked = counted(kFetchNow);
            if (now_reading_ && landed(kFetchNowId)) {
                now_reading_ = false;
                l1(area_ + kFetchTaken)[1] = now_;
                invalidate_l1_cache();
            } else if (!now_reading_ && now_ != now_asked) {
                if (!read(
                    l1(area_ + kFetchNowRead),
                    pages_ + KM_MESSAGES_FETCH * KM_MESSAGES_FETCH_BYTES,
                    kFetchNowId
                )) {
                    return kWhereMessagesFetch;
                }
                now_++;
                now_reading_ = true;
                now_moved_ = wall64();
            }
            if (
                (landed_ != issued_ && wall64() - moved_ > wait_) ||
                (now_reading_ && wall64() - now_moved_ > wait_)
            ) {
                position = landed_;
                seen = kFetchLate;
                return kWhereMessagesFetch;
            }
            return 0;
        }

        // Requests whose pages landed and that compute has not been given.
        uint32_t ready() const {
            return landed_ - given_;
        }

        // No request of the run is left (compute's count read anew).
        bool quiet() const {
            invalidate_l1_cache();
            return counted(kFetchAsked) == given_;
        }

        // Requests given to compute so far: the messages a fetch sent on.
        uint32_t given() const {
            return given_;
        }

        // Whether the queue may give a packet more: with it, the messages that wait for
        // pages or are compute's (`pushed` to it) are at most two packets'.
        bool room(uint32_t pushed, const volatile tt_l1_ptr uint32_t* messages) const {
            const bool started = (
                messages[(KM_MESSAGES_FLAGS + kMessagesFlagCompute) / 4] == run_
            );
            const uint32_t done = started ? messages[KM_MESSAGES_CONSUMED / 4] : 0;
            invalidate_l1_cache();  // done first: its messages' requests are counted
            const uint32_t left = counted(kFetchAsked) - given_;
            return left + (pushed - done) <= kFetchRecordCount / 2 - kMessagesPacket;
        }

        // The landed requests' messages as the packet at `page`, where they lie (for
        // handlers as parts, which find them in the page: copied). Gives their count.
        uint32_t give(uint32_t page) {
            const uint32_t at = given_ % kFetchRecordCount;
            uint32_t count = ready() < kMessagesPacket ? ready() : kMessagesPacket;
            count = count < kFetchRecordCount - at ? count : kFetchRecordCount - at;
            uint32_t messages = area_ + fetch_message_at(at, message_bytes_);
#if defined(KM_MESSAGE_HANDLERS)
            const volatile tt_l1_ptr uint32_t* from = l1(messages);
            messages = page + kMessagesHeader;
            for (uint32_t word = 0; word < count * message_bytes_ / 4; word++) {
                l1(messages)[word] = from[word];
            }
#endif
            l1(page)[0] = count;
            l1(page)[1] = messages;
            l1(page)[kMessagesPages] = pages_;
            given_ += count;
            return count;
        }

        // The run's end: every read has landed, so the slots and ids are the next
        // run's. False: not within the wait limit.
        bool end() const {
            noc_async_read_set_trid(0);
            const uint64_t end = wall64() + wait_;
            for (uint32_t id = 1; id <= kFetchOwnId; id++) {
                while (!landed(id)) {
                    if (wall64() > end) {
                        return false;
                    }
                }
            }
            return true;
        }

        uint32_t position = 0, seen = 0;  // a give-up's
        // The reader loop's own words:
        uint32_t pushed = 0;      // messages pushed to compute
        uint64_t held_from = 0;   // when compute was first seen to hold both pages
        uint64_t tail_from = 0;   // when the tail was asked for (0: it is not)
        bool gave_pages = false;  // the last packet was a fetch's

    private:
        // The area lies after the writer's bins, in their buffer.
        static uint32_t area() {
            return get_write_ptr(kCbMessagesBins) + KM_MESSAGES_FETCH_AT;
        }

        static uint32_t id_of(uint32_t request) {
            return 1 + request % kFetchIds;
        }

        static bool landed(uint32_t id) {
            return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
        }

        uint32_t record(uint32_t request) const {
            return area_ + kFetchRecords + request % kFetchRecordCount * kFetchHead;
        }

        // Compute's count in line `line` ({run, count}); 0 before it began this run.
        uint32_t counted(uint32_t line) const {
            const volatile tt_l1_ptr uint32_t* words = l1(area_ + line);
            return words[0] == run_ ? words[1] : 0;
        }

        // One request's pages into `slot` under transaction id `id`.
        bool read(
            const volatile tt_l1_ptr uint32_t* request, uint32_t slot, uint32_t id
        ) {
            const uint32_t tensor = request[0], bytes = request[1];
            const uint32_t first = request[2], count = request[3];
            position = first;
            if (
                bytes == 0 || bytes % 64 != 0 || count - 1u >= kFetchPagesMost ||
                bytes > KM_MESSAGES_FETCH_BYTES ||
                count * bytes > KM_MESSAGES_FETCH_BYTES
            ) {
                seen = kFetchSize;
                return false;
            }
#if KM_GUARD  // refused here, before the stop flag: the run's give-up names the page
            const uint32_t bound = bound_pages(tensor, bytes);
            if (count > bound || first > bound - count) {
                seen = kFetchRange;
                return false;
            }
#endif
            noc_async_read_set_trid(id);
            for (uint32_t index = 0; index < count; index++) {
                const PageAt at = page_at(tensor, first + index);
                if (at.island != island()) {
                    noc_async_read_set_trid(kFetchOwnId);
                    seen = kFetchFar;
                    return false;
                }
                const InterleavedAddrGen<true> pages = {
                    .bank_base_address = at.address, .page_size = bytes
                };
                noc_async_read(
                    pages.get_noc_addr(at.index), slot + index * bytes, bytes
                );
            }
            noc_async_read_set_trid(kFetchOwnId);
            return true;
        }

        uint32_t area_ = 0, message_bytes_ = 0, pages_ = 0, run_ = 0;
        uint64_t wait_ = 0, moved_ = 0, now_moved_ = 0;
        uint32_t issued_ = 0, landed_ = 0, given_ = 0, now_ = 0;
        bool now_reading_ = false;
    };

}  // namespace km
#endif
