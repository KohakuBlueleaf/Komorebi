// Turns: a broadcast whose line's cores cast its blocks in turn, block b by rank
// b % ranks. Each makes its next block in its own L1 while the others cast.
#pragma once

#include <tuple>

#include "km_broadcast.hpp"

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    // A core's plan, words of its L1 the host wrote
    // (komorebi.dsl.threads.regular.plan).
    constexpr uint32_t kTurnsStart = 0;    // the whole line's multicast corners, NoC
    constexpr uint32_t kTurnsEnd = 1;      // x | y << 16, in the order of its NoC
    constexpr uint32_t kTurnsPlane = 2;    // bytes of a staged half channel tile's rows
    constexpr uint32_t kTurnsCount = 3;    // the core's jobs in a command
    constexpr uint32_t kTurnsOwnRows = 4;  // of them, jobs of its own tiles a round
    constexpr uint32_t kTurnsCores = 5;    // the core index of each rank, 16 words
    constexpr uint32_t kTurnsAhead = 21;   // blocks of the line made at once, at most
    // Then its jobs in the order it does them: the blocks it casts and, between them,
    // rows of tiles for itself. Of each, in words of the plan:
    constexpr uint32_t kTurnsJobs = 22;
    constexpr uint32_t kTurnsJobWords = 6;  // first read, reads, first copy, copies,
    constexpr uint32_t kTurnsTiles = 4;     // the tiles it makes | kTurnsCleared,
    constexpr uint32_t kTurnsOwn = 5;       // 0: a block to cast; n: own buffer n - 1's

    // Its last copies are zeros over rows of tiles that are read whole.
    constexpr uint32_t kTurnsCleared = 1u << 31;

    // A read: a page, its tile of the block or its place among the staged rows (they
    // come first), then the copies possible once it and those before it have landed.
    constexpr uint32_t kTurnsReadWords = 3;
    constexpr uint32_t kTurnsStaged = 1u << 31;  // ... | half planes << 16 | row tile
    constexpr uint32_t kTurnsTensor = 28;        // ... | which of the tensors << 28
    constexpr uint32_t kTurnsPlace = (1u << kTurnsTensor) - 1;
    // A copy, of rows r.. of a tile's face pair: to in rows | rows << 16, then from in
    // rows | the step between two of them << 20. Zeros: no source.
    constexpr uint32_t kTurnsZeros = 1u << 31;

    constexpr uint32_t kTurnsFace = 16;  // rows of a face, datums of its row
    // Reads a core has under way at once, at most: 32 of a transaction id, 4 requests
    // each, where its counter holds 255 (hazards.md).
    constexpr uint32_t kTurnsOpen = 15 * 32;
    constexpr uint32_t kTurnsNoRows = ~0u;    // no buffer of staged rows: whole tiles
    constexpr uint32_t kTurnsOwnBuffers = 4;  // a line's own buffers, at most

    template <typename... Tensors>
    class Turns : public Broadcast {
    public:
        // `plan`: its L1 address; `made`, `rows`: buffers of a block and of its source
        // rows (or kTurnsNoRows); then the tensors its jobs read, as the plan counts.
        template <typename Mover>
        Turns(
            const Mover& mover,
            const km_command_t& command,
            uint32_t arg0,
            uint32_t plan,
            uint32_t made,
            uint32_t rows,
            const Tensors&... tensors
        ) :
            Broadcast(mover, command, arg0),
            plan_(l1(plan)),
            made_cb_(made),
            made_(base(made)),
            rows_(rows == kTurnsNoRows ? 0 : base(rows)),
            tensors_(tensors...) {
            begun_ = false;  // a freed block is told to its next caster, not rank 0
        }

        // The buffers of its own tiles, as the plan numbers them (kTurnsOwn).
        template <typename... Buffers>
        void owns(Buffers... buffers) {
            static_assert(sizeof...(buffers) <= kTurnsOwnBuffers);
            uint32_t n = 0;
            ((owns_[n++] = buffers), ...);
        }

        // Block `block` into its slot: cast by this core when it is its turn, else
        // arrived. The core's own next block is made meanwhile.
        template <typename Mover>
        bool take(const Mover& mover, const km_command_t& command, uint32_t block) {
            if (!in_order(block)) {
                return false;
            }
            const uint32_t ranks = args_.receivers + 1;
            // until the first block has come nothing else waits for this core's
            const auto work = [&] {
                make(mover, command, block == 0 ? kFirst : kBeside);
            };
            const auto alone = [&] {
                make(mover, command, kAlone);
            };
            if (block == 0) {
                invalidate_l1_cache();  // the plan, as the host wrote it
            }
            // the slot free; every block before this one has arrived
            if (!waited_for(kWhereBroadcastFree, block, work, [&] {
                return cb_pages_reservable_at_back(args_.cb, args_.pages);
            })) {
                return false;
            }
            if (block % ranks != args_.rank) {
                if (!free_told(block, block % ranks) ||
                    !waited_for(kWhereBroadcastValid, block, work, [&] {
                        return (
                            broadcast_reached(
                                *area_word(KM_BROADCAST_VALID), sequence_, block + 1
                            )
                        );
                    })) {
                    return false;
                }
            } else if (
                !waited_for(
                    kWhereBroadcastDone,
                    block,
                    alone,
                    [&] {
                        return made_whole_;
                    }
                ) ||
                !waited_for(
                    kWhereBroadcastDone,
                    block,
                    work,
                    [&] {
                        return all_free(block);
                    }
                ) ||
                !spread_all(block, ranks)
            ) {
                return false;
            } else {
                casts_++;
                next_job();
            }
            cb_reserve_back(args_.cb, args_.pages);
            core_.produce(args_.cb);
            cb_push_back(args_.cb, args_.pages);
            block_count_++;
            return ok_;
        }

        // A round's tiles of the core's own, read and given to compute as it takes
        // them: they are the jobs before its next block to cast.
        template <typename Mover>
        bool own(const Mover& mover, const km_command_t& command) {
            due_ += plan_[kTurnsOwnRows];
            const auto alone = [&] {
                make(mover, command, kAlone);
            };
            return waited_for(kWhereBroadcastDone, block_count_, alone, [&] {
                return owned_ >= due_;
            });
        }

        // `pages` of compute's at the front of `cb`; the next job is made meanwhile.
        template <typename Mover>
        bool front(
            const Mover& mover, const km_command_t& command, uint32_t cb, uint32_t pages
        ) {
            const auto work = [&] {
                make(mover, command, kBeside);
            };
            const auto there = [&] {
                return cb_pages_available_at_front(cb, pages);
            };
            return (
                waited_for(kWhereData, block_count_, work, there) &&
                mover.wait_front(cb, pages)
            );
        }

        // After the last block: compute popped all, the padding to whole windows.
        bool finish() {
            if (!ok_ || !included()) {
                return ok_;
            }
            *area_word(KM_BROADCAST_VALID) = 0;
            if (!drain() || !flushed(kFlushWrites, kWhereBroadcastFree, block_count_)) {
                return false;
            }
            add_sat(area_word(KM_BROADCAST_STATS), block_count_);
            return true;
        }

    private:
        // The word by which a rank says its slot is free, beside OUT's VALID and at the
        // same place of its 16 bytes at the caster, as the NoC asks.
        static constexpr uint32_t kFree = 4 * KM_BROADCAST_ARRIVED;

        uint32_t free_word(uint32_t rank) const {
            return area_ + KM_BROADCAST_DONE + 16 * rank + kFree;
        }

        static uint32_t base(uint32_t cb) {
            const LocalCBInterface& circular_buffer = get_local_cb_interface(cb);
            return circular_buffer.fifo_limit - circular_buffer.fifo_size;
        }

        // A timed wait for `ready` that makes a piece of the next block each turn.
        template <typename Work, typename Ready>
        bool waited_for(uint32_t where, uint32_t block, Work work, Ready ready) {
            const uint64_t started = wall64();
            const uint32_t code = core_.poll_at(
                where,
                [&] {
                    if (ready()) {
                        return true;
                    }
                    work();
                    return false;
                },
                core_.args().wait_limit
            );
            add_wait(wall64() - started);
            if (code != kGaveNone) {
                fail(code, where, block);
                return false;
            }
            return ok_;
        }

        // Tells the block's caster that this core's slot is free and that every block
        // before has landed here, so one multicast at a time is on the line.
        bool free_told(uint32_t block, uint32_t caster) {
            if (!flushed(kFlushSent, kWhereBroadcastFree, block)) {
                return false;
            }
            const uint32_t out = area_ + KM_BROADCAST_OUT + kFree;
            *l1(out) = broadcast_marker(sequence_, block + 1);
            noc_async_write(
                out,
                core_.core_noc(plan_[kTurnsCores + caster], free_word(args_.rank)),
                4
            );
            return true;
        }

        bool all_free(uint32_t block) const {
            for (uint32_t rank = 0; rank <= args_.receivers; rank++) {
                if (
                    rank != args_.rank &&
                    !broadcast_reached(*l1(free_word(rank)), sequence_, block + 1)
                ) {
                    return false;
                }
            }
            return true;
        }

        // The block made here into every core's slot, this one's too, acknowledged,
        // then its VALID.
        bool spread_all(uint32_t block, uint32_t ranks) {
            const uint32_t bytes = (job()[kTurnsTiles] & ~kTurnsCleared) * tile_bytes_;
            const auto line = [&](uint32_t address) {
                return (
                    get_noc_multicast_addr(
                        plan_[kTurnsStart] & 0xFFFFu,
                        plan_[kTurnsStart] >> 16,
                        plan_[kTurnsEnd] & 0xFFFFu,
                        plan_[kTurnsEnd] >> 16,
                        address
                    )
                );
            };
            for (uint32_t rank = 0; rank < ranks; rank++) {  // none comes before VALID
                *l1(free_word(rank)) = 0;
            }
            if (ranks == 1) {
                noc_async_write(made_, get_noc_addr(slot(block)), bytes);
                return flushed(kFlushWrites, kWhereBroadcastDone, block);
            }
            // its packets linked: the line is reserved once for all of them
            const uint32_t last = (bytes - 1) / NOC_MAX_BURST_SIZE;
            const uint32_t before = last * NOC_MAX_BURST_SIZE;
            if (last != 0) {
                noc_async_write_multicast_loopback_src(
                    made_, line(slot(block)), before, ranks, true
                );
            }
            noc_async_write_multicast_loopback_src(
                made_ + before, line(slot(block) + before), bytes - before, ranks
            );
            if (!flushed(kFlushWrites, kWhereBroadcastDone, block)) {
                return false;
            }
            *area_word(KM_BROADCAST_OUT) = broadcast_marker(sequence_, block + 1);
            noc_async_write_multicast(  // to the others: this core knows
                area_ + KM_BROADCAST_OUT, line(area_ + KM_BROADCAST_VALID), 4, ranks - 1
            );
            return true;
        }

        // The words of the job in work.
        const volatile tt_l1_ptr uint32_t* job() const {
            return plan_ + kTurnsJobs + kTurnsJobWords * job_;
        }

        void next_job() {
            job_++;
            to_ = 0;
            made_whole_ = false;
            asked_ = landed_ = ready_ = copied_ = 0;
        }

        // Whether this core's next cast is soon enough to make: the DRAM is for the
        // blocks before it until then, so the first of them comes sooner.
        bool near() const {
            const uint32_t next = casts_ * (args_.receivers + 1) + args_.rank;
            return next < block_count_ + plan_[kTurnsAhead];
        }

        // Where the job's tiles are made; false: its own buffer has no room yet.
        bool begun(uint32_t own, uint32_t tiles) {
            const uint32_t cb = own == 0 ? made_cb_ : owns_[own - 1];
            if (own != 0 && !cb_pages_reservable_at_back(cb, tiles)) {
                return false;
            }
            to_ = own == 0 ? made_ : get_write_ptr(cb);
            tile_bytes_ = get_local_cb_interface(cb).fifo_page_size;
            row_bytes_ = tile_bytes_ / (4 * kTurnsFace);
            return true;
        }

        // A piece of this core's next job: a few reads of DRAM, then a few copies of
        // the rows whose pages have landed into its tiles, `most` at most.
        template <typename Mover>
        void make(const Mover& mover, const km_command_t& command, uint32_t most) {
            if (made_whole_ || job_ >= plan_[kTurnsCount]) {
                return;
            }
            const volatile tt_l1_ptr uint32_t* words = job();
            const uint32_t reads = words[1], copies = words[3];
            const uint32_t tiles = words[kTurnsTiles] & ~kTurnsCleared;
            const uint32_t own = words[kTurnsOwn];
            if (to_ == 0 && ((own == 0 && !near()) || !begun(own, tiles))) {
                return;
            }
            if (asked_ < reads && asked_ - landed_ < kTurnsOpen) {
                const uint32_t last = asked_ + 4 < reads ? asked_ + 4 : reads;
                for (; asked_ < last; asked_++) {
                    const volatile tt_l1_ptr uint32_t* read = read_of(words, asked_);
                    if (!ask<0>(mover, command, read[0], read[1])) {
                        ok_ = false;
                        return;
                    }
                }
                noc_async_read_set_trid(0);
            }
            for (; landed_ < asked_; landed_++) {
                const volatile tt_l1_ptr uint32_t* read = read_of(words, landed_);
                if (read[1] & kTurnsStaged) {
                    if (!ncrisc_noc_read_with_transaction_id_flushed(
                        noc_index, tag(landed_)
                    )) {
                        break;
                    }
                    ready_ = read[2];
                }
            }
            if (
                landed_ == reads && ready_ != copies &&
                (
                    !(words[kTurnsTiles] & kTurnsCleared) ||
                    ncrisc_noc_reads_flushed(noc_index)
                )
            ) {
                ready_ = copies;
            }
            const uint32_t last = copied_ + most < ready_ ? copied_ + most : ready_;
            copy_bytes_ = 0;  // the wait between may have read something else
            const volatile tt_l1_ptr uint32_t* copy = plan_ + words[2] + 2 * copied_;
            const uint32_t to = to_, row_bytes = row_bytes_;
            for (; copied_ < last; copied_++, copy += 2) {
                copied(to, row_bytes, copy[0], copy[1]);
            }
            made_whole_ = (
                asked_ == reads && copied_ == copies &&
                ncrisc_noc_reads_flushed(noc_index)
            );
            if (made_whole_ && own != 0) {  // compute's, as soon as it is whole
                const uint32_t cb = owns_[own - 1];
                cb_reserve_back(cb, tiles);
                core_.produce(cb);
                cb_push_back(cb, tiles);
                owned_++;
                next_job();
            }
        }

        // The read of a page of the tensor that `to` names (N: the first it can be),
        // into its tile of the job or its place among the staged rows.
        template <uint32_t N, typename Mover>
        bool ask(
            const Mover& mover, const km_command_t& command, uint32_t page, uint32_t to
        ) {
            if constexpr (N + 1 < sizeof...(Tensors)) {
                if ((to & ~kTurnsStaged) >> kTurnsTensor != N) {
                    return ask<N + 1>(mover, command, page, to);
                }
            }
            const auto& tensor = std::get<N>(tensors_);
            const uint32_t place = to & kTurnsPlace;
            if (to & kTurnsStaged) {
                noc_async_read_set_trid(tag(asked_));
                staged(tensor, page, place);
                return true;
            }
            return (
                read_pages(mover, command, tensor, page, 1, to_ + place * tile_bytes_)
            );
        }

        const volatile tt_l1_ptr uint32_t* read_of(
            const volatile tt_l1_ptr uint32_t* words, uint32_t read
        ) const {
            return plan_ + words[0] + kTurnsReadWords * read;
        }

        // The transaction id of a read of staged rows: 0 is every other read's. Two
        // that share one have both landed when the first is said to have.
        static uint32_t tag(uint32_t read) {
            return 1 + read % 15;
        }

        // A tile's four faces into the planes of its two half channel tiles, whose
        // rows are then consecutive over the row tiles.
        template <typename Tensor>
        void staged(const Tensor& tensor, uint32_t page, uint32_t place) {
            const uint32_t face_bytes = kTurnsFace * row_bytes_;
            const uint32_t to = (
                rows_ + (place >> 16) * plan_[kTurnsPlane] +
                (place & 0xFFFFu) * 2 * face_bytes
            );
            for (uint32_t face = 0; face < 4; face++) {
                noc_async_read(
                    accessor_of(tensor).get_noc_addr(page, face * face_bytes),
                    to + (face & 1) * plan_[kTurnsPlane] + (face >> 1) * face_bytes,
                    face_bytes
                );
            }
        }

        // One copy, for the left and the right half of the tile's columns.
        void copied(uint32_t to, uint32_t row_bytes, uint32_t where, uint32_t from) {
            const uint32_t rows = where >> 16 & 0x1Fu;
            to += (where & 0xFFFFu) * row_bytes;
            const uint32_t right = kTurnsFace * row_bytes;
            if (where & kTurnsZeros) {
                copied_bytes(MEM_ZEROS_BASE, to, rows * row_bytes);
                copied_bytes(MEM_ZEROS_BASE, to + right, rows * row_bytes);
                return;
            }
            const uint32_t plane = plan_[kTurnsPlane];
            const int32_t step = static_cast<int32_t>(from) >> 20;
            const uint32_t run = step == 1 ? rows : 1;
            const uint32_t bytes = run * row_bytes;
            const int32_t apart = step * static_cast<int32_t>(row_bytes);
            uint32_t at = rows_ + (from & 0xFFFFFu) * row_bytes;
            for (uint32_t row = 0; row < rows; row += run) {
                const uint32_t left = to + row * row_bytes;
                copied_bytes(at, left, bytes);
                copied_bytes(at + plane, left + right, bytes);
                at += apart;
            }
        }

        // Bytes of this L1, by its NoC; the core and the length are told once for the
        // copies of one length that follow each other.
        void copied_bytes(uint32_t from, uint32_t to, uint32_t bytes) {
            if (bytes != copy_bytes_) {
                noc_async_read_one_packet_set_state(get_noc_addr(from), bytes);
                copy_bytes_ = bytes;
            }
            noc_async_read_one_packet_with_state(from, to);
        }

        // Copies in a piece of work: beside others' casts, before the first of them,
        // and when the line waits for this core's block.
        static constexpr uint32_t kBeside = 4, kFirst = 16, kAlone = 32;

        const volatile tt_l1_ptr uint32_t* plan_;
        const uint32_t made_cb_;
        const uint32_t made_;
        const uint32_t rows_;
        const std::tuple<Tensors...> tensors_;
        uint32_t owns_[kTurnsOwnBuffers] = {};
        uint32_t due_ = 0, owned_ = 0;  // its own tiles' jobs: of the rounds, done
        uint32_t job_ = 0;              // the job in work
        uint32_t casts_ = 0;            // the blocks this core has cast
        // of that job: where its tiles are made (0: not begun), a tile's bytes and a
        // face row's; reads asked for and landed, copies whose rows are here and made
        uint32_t to_ = 0, tile_bytes_ = 0, row_bytes_ = 0;
        uint32_t asked_ = 0, landed_ = 0, ready_ = 0, copied_ = 0;
        bool made_whole_ = false;
        uint32_t copy_bytes_ = 0;  // the length the read registers hold
    };

}  // namespace km
#endif
