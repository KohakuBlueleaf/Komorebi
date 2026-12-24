// Turns: a broadcast whose line's cores cast its blocks in turn, block b by rank
// b % ranks. Each makes its next block in its own L1 while the others cast.
#pragma once

#include "km_broadcast.hpp"

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    // A core's plan, words of its L1 the host wrote
    // (komorebi.dsl.threads.regular_plan).
    constexpr uint32_t kTurnsStart = 0;    // the whole line's multicast corners, NoC
    constexpr uint32_t kTurnsEnd = 1;      // x | y << 16, in the order of its NoC
    constexpr uint32_t kTurnsPlane = 2;    // bytes of a staged half channel tile's rows
    constexpr uint32_t kTurnsCount = 3;    // the blocks of a command
    constexpr uint32_t kTurnsCores = 4;    // the core index of each rank, 16 words
    constexpr uint32_t kTurnsBlocks = 20;  // each of its blocks: first read, reads,
    constexpr uint32_t kTurnsBlockWords = 4;  // first copy, copies (words of the plan)

    // A read: a page, then its tile of the block, or its place among the staged rows.
    constexpr uint32_t kTurnsStaged = 1u << 31;  // ... | half planes << 16 | row tile
    // A copy, of rows r.. of a tile's face pair: to in rows | rows << 16, then from in
    // rows | the step between two of them << 20. Zeros: no source.
    constexpr uint32_t kTurnsZeros = 1u << 31;

    constexpr uint32_t kTurnsFace = 16;     // rows of a face, datums of its row
    constexpr uint32_t kTurnsNoRows = ~0u;  // no buffer of staged rows: whole tiles

    class Turns : public Broadcast {
    public:
        // `plan`: its L1 address; `made` a buffer of one block, `rows` one of the
        // source rows a block is made of (kTurnsNoRows: whole tiles alone).
        template <typename Mover>
        Turns(
            const Mover& mover,
            const km_command_t& command,
            uint32_t arg0,
            uint32_t plan,
            uint32_t made,
            uint32_t rows
        ) :
            Broadcast(mover, command, arg0),
            plan_(l1(plan)),
            made_(base(made)),
            rows_(rows == kTurnsNoRows ? 0 : base(rows)) {
            begun_ = false;  // a freed block is told to its next caster, not rank 0
            tile_bytes_ = get_local_cb_interface(made).fifo_page_size;
            row_bytes_ = tile_bytes_ / (4 * kTurnsFace);
        }

        // Block `block` into its slot: cast by this core when it is its turn, else
        // arrived. The core's own next block is made meanwhile.
        template <typename Mover, typename Tensor>
        bool take(
            const Mover& mover,
            const km_command_t& command,
            uint32_t block,
            const Tensor& tensor
        ) {
            if (!in_order(block)) {
                return false;
            }
            const uint32_t ranks = args_.receivers + 1;
            const auto work = [&] {
                make(mover, command, tensor);
            };
            if (block == 0) {
                invalidate_l1_cache();  // the plan, as the host wrote it
                next_ = args_.rank;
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
                    work,
                    [&] {
                        return stage_ == kMade;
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
                next_ = block + ranks;
                stage_ = kReads;
                at_ = 0;
            }
            cb_reserve_back(args_.cb, args_.pages);
            core_.produce(args_.cb);
            cb_push_back(args_.cb, args_.pages);
            block_count_++;
            return ok_;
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
        enum Stage : uint32_t { kReads, kLanding, kCopies, kSettling, kMade };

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
                noc_async_write(made_, get_noc_addr(slot(block)), block_bytes_);
                return flushed(kFlushWrites, kWhereBroadcastDone, block);
            }
            // its packets linked: the line is reserved once for all of them
            const uint32_t last = (block_bytes_ - 1) / NOC_MAX_BURST_SIZE;
            const uint32_t before = last * NOC_MAX_BURST_SIZE;
            if (last != 0) {
                noc_async_write_multicast_loopback_src(
                    made_, line(slot(block)), before, ranks, true
                );
            }
            noc_async_write_multicast_loopback_src(
                made_ + before, line(slot(block) + before), block_bytes_ - before, ranks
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

        // A piece of this core's next block: a few reads of DRAM, or a few copies of
        // staged rows into its tiles.
        template <typename Mover, typename Tensor>
        void make(
            const Mover& mover, const km_command_t& command, const Tensor& tensor
        ) {
            if (stage_ == kMade || next_ >= plan_[kTurnsCount]) {
                return;
            }
            const uint32_t turn = next_ / (args_.receivers + 1);
            const volatile tt_l1_ptr uint32_t*
                words = (plan_ + kTurnsBlocks + kTurnsBlockWords * turn);
            if (stage_ == kReads) {
                const uint32_t last = at_ + 4 < words[1] ? at_ + 4 : words[1];
                for (; at_ < last; at_++) {
                    const uint32_t page = plan_[words[0] + 2 * at_];
                    const uint32_t to = plan_[words[0] + 2 * at_ + 1];
                    if (to & kTurnsStaged) {
                        staged(tensor, page, to & ~kTurnsStaged);
                    } else if (!read_pages(
                        mover,
                        command,
                        tensor,
                        page,
                        1,
                        made_ + to * tile_bytes_
                    )) {
                        ok_ = false;
                        return;
                    }
                }
                if (at_ == words[1]) {
                    stage_ = kLanding;
                }
            } else if (stage_ == kCopies) {
                const uint32_t last = at_ + 4 < words[3] ? at_ + 4 : words[3];
                for (; at_ < last; at_++) {
                    copied(plan_[words[2] + 2 * at_], plan_[words[2] + 2 * at_ + 1]);
                }
                if (at_ == words[3]) {
                    stage_ = kSettling;
                }
            } else if (ncrisc_noc_reads_flushed(noc_index)) {
                stage_ = stage_ == kLanding && words[3] != 0 ? kCopies : kMade;
                at_ = 0;
            }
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
        void copied(uint32_t where, uint32_t from) {
            const uint32_t rows = where >> 16 & 0x1Fu;
            const uint32_t to = made_ + (where & 0xFFFFu) * row_bytes_;
            const uint32_t right = kTurnsFace * row_bytes_;
            if (where & kTurnsZeros) {
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to, rows * row_bytes_);
                noc_async_read(
                    get_noc_addr(MEM_ZEROS_BASE), to + right, rows * row_bytes_
                );
                return;
            }
            const uint32_t source = rows_ + (from & 0xFFFFFu) * row_bytes_;
            const int32_t step = static_cast<int32_t>(from) >> 20;
            const uint32_t run = step == 1 ? rows : 1;
            for (uint32_t row = 0; row < rows; row += run) {
                const uint32_t at = (
                    source +
                    static_cast<int32_t>(row) * step * static_cast<int32_t>(row_bytes_)
                );
                const uint32_t bytes = run * row_bytes_;
                noc_async_read(get_noc_addr(at), to + row * row_bytes_, bytes);
                noc_async_read(
                    get_noc_addr(at + plan_[kTurnsPlane]),
                    to + right + row * row_bytes_,
                    bytes
                );
            }
        }

        const volatile tt_l1_ptr uint32_t* plan_;
        const uint32_t made_;
        const uint32_t rows_;
        uint32_t tile_bytes_ = 0;
        uint32_t row_bytes_ = 0;
        uint32_t next_ = 0;  // the block this core casts next
        uint32_t at_ = 0;    // reads or copies of it done
        Stage stage_ = kReads;
    };

}  // namespace km
#endif
