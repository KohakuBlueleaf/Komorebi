// The message service of a link between two cards: a RUN's blocks out of the ranks'
// slots here, each a packet to its rank's partner, and what the partners give back.
#pragma once

#include <stdint.h>

#include "../messages/km_blocks.hpp"
#include "km_pages.hpp"

namespace km {

    constexpr uint32_t kLinkCheckTicks = 1u << 12;  // nothing moved for so long: a scan
    constexpr uint32_t kLinkTableEvery = 4;  // passes between two tables, blocks moving

    // The first give-up of a link's service: its words in the region and the run's.
    inline void link_gave_up(
        uint32_t control, uint32_t region, uint32_t where, uint32_t run, uint32_t seen
    ) {
        volatile tt_l1_ptr uint32_t* gave = l1(region + kLinkGave);
        if (gave[0] == 0) {
            gave[1] = 0;
            gave[2] = run;
            gave[3] = seen;
            gave[0] = where;
        }
        messages_gave_up(control, where, 0, run, seen);
    }

    // A RUN's service on the CPU that holds a link (a0: the RUN's group word) until its
    // END. Link 0's also decides, with the far one's, that the run is quiet.
    template <typename Core>
    class LinkService {
    public:
        LinkService(const Core& core, const km_command_t& command) :
            core_(core),
            arguments_(core.args()),
            messages_(messages_args(core)),
            blocks_(blocks_args(core)),
            link_(pages_held.link),
            region_(blocks_.region + link_ % kLinksACore * blocks_.stride),
            run_command_(group_of(command)),
            view_(islands_at(arguments_.control)),
            ranks_(view_, run_command_, messages_.counters),
            part_(local_part(view_, run_command_)),
            count_(
                blocks_.links != 0
                    ? link_ranks(ranks_.ranks_here(), link_, blocks_.links)
                    : 0
            ),
            first_(ranks_.low() - view_.offset() + link_),
            area_(blocks_area(messages_)),
            slots_(region_ + link_blocks(count_)),
            lines_a_table_((count_ + 15) / 16),
            words_(4 * lines_a_table_),
            small_(region_ + kLinkWords, arguments_.control + KM_CONTROL_STOP) {
        }

        // The RUN found (counter tile 0 ready for a run this link has not served), its
        // counter tiles ready, the headers made, the far side told. False: given up.
        bool start() {
            const uint32_t counters = messages_.counters;
            if (
                pages_held.open == 0 || link_ >= blocks_.links || count_ == 0 ||
                count_ > kLinkRanksMost || counters == 0 ||
                counters > KM_COUNTERS_MAX || region_ % 64 != 0
            ) {
                fail(kWhereLinkArgs, count_);
                return false;
            }
            volatile tt_l1_ptr uint32_t* found = at(kLinkFound);
            const uint32_t served = at(kLinkServed)[0];
            if (!noc_timeout(
                core_,
                [&] {
                    if (core_.stop()) {
                        return true;
                    }
                    if (!looking_) {
                        look();
                        looking_ = true;
                        return false;
                    }
                    if (!ncrisc_noc_reads_flushed(noc_index)) {
                        return false;
                    }
                    invalidate_l1_cache();
                    looking_ = false;
                    return found[0] != 0 && found[0] != served && found[1] == 1;
                }
            ) ||
                core_.stop()) {
                fail(kWhereLinkRunFound, found[0]);
                return false;
            }
            run_ = found[0];
            at(kLinkServed)[0] = run_;
            // a link core's two CPUs may both serve: each its own scratch
            const uint32_t tails = (
                link_ % kLinksACore != 0 ? KM_TAILS_WRITER : KM_TAILS_READER
            );
            for (uint32_t tile = 0; tile < counters; tile++) {
                if (!messages_ready(core_, ranks_.tile_core(tile), tails, run_)) {
                    fail(kWhereMessagesCounter, tile);
                    return false;
                }
            }
            for (uint32_t rank = 0; rank < count_; rank++) {
                const uint32_t to = at(kLinkFar)[rank];
                for (uint32_t slot = 0; slot < kBlockSlots; slot++) {
                    link_counted_write(
                        header(rank * kBlockSlots + slot),
                        link_noc(
                            to & 0xFFFF,
                            to >> 16,
                            area_ + kBlocksIn + slot * kBlockBytes
                        ),
                        link_noc(
                            to & 0xFFFF, to >> 16, area_ + kBlocksArrived + 4 * slot
                        ),
                        1,
                        LinkBytes::of<kBlockBytes>()
                    );
                }
            }
            link_write(header(table_header()), far(kLinkFarTaken), table());
            link_write(
                header(table_header() + 1), far(kLinkFarReport), LinkBytes::of<16>()
            );
            run_index_ = ((at(kLinkReport)[0] & ~kLinkQuietBit) + 1) & ~kLinkQuietBit;
            reported_ = at(kLinkReport)[3];
            publish(false, 0, 0);
            const uint32_t to = blocks_.region + kLinkStarted + link_;
            small_.byte(core_.core_noc(blocks_.core, to), to, run_index_ & 0xFF);
            started_ = moved_at_ = wall64();
            link_sender().ready();
            return true;
        }

        // Whether the run is over: counter tile 0's ready line is cleared, or a later
        // run's. A look asks for the line, a later one has it (never a wait).
        bool ended() {
            if (!looking_) {
                look();
                looking_ = true;
                return false;
            }
            if (!ncrisc_noc_reads_flushed(noc_index)) {
                return false;
            }
            invalidate_l1_cache();
            looking_ = false;
            return at(kLinkFound)[0] != run_ || at(kLinkFound)[1] != 1;
        }

        uint32_t where() const {
            return where_;
        }

        // One pass over the ranks: blocks out, what the far ranks gave back to ours,
        // and what ours gave back across. Whether anything moved.
        bool pass() {
            passes_++;
            bool moved = false;
            blocked_ = false;
            if (up_) {
                moved = send_blocks();
            } else {  // the far ranks take blocks once they are in this run
                up_ = far_ahead() < kLinkQuietBit >> 1;
                if (!up_ && wall64() - started_ > wait()) {
                    fail(kWhereLinkUp, at(kLinkFarReport)[0]);
                }
            }
            moved |= give_credits();
            if (!moved || passes_ % kLinkTableEvery == 0) {
                moved |= send_table();
            }
            send_report();
            if (moved || !blocked_) {
                stalled_ = false;
            } else if (!stalled_) {
                stalled_ = true;
                stalled_at_ = wall64();
            } else if (wall64() - stalled_at_ > wait()) {
                fail(kWhereLinkRouter, next_);
            }
            if (moved) {
                moved_at_ = wall64();
            }
            return moved;
        }

        // Link 0, nothing moving: a step of the scan of this card's ranks (never a
        // wait), then with the far side's report whether the run is quiet.
        void quiet() {
            if (link_ != 0 || idle_shown_ || !up_) {
                return;
            }
            const uint32_t other = at(kLinkOther)[0] & 0xFF;
            if (other != 0) {
                fail(other, kLinkOther);
                return;
            }
            if (!all_started()) {  // a run never ends before one of its links began it
                return;
            }
            if (!scanning_) {
                if (here_quiet_ && far_quiet()) {
                    if (!status(
                        KM_MESSAGES_IDLE, at(kLinkReport)[1], at(kLinkReport)[2]
                    )) {
                        fail(kWhereMessagesLine, 0);
                    }
                    idle_shown_ = true;
                } else if (wall64() - moved_at_ > kLinkCheckTicks) {
                    scanning_ = true;
                    scan_ = {};
                }
                return;
            }
            if (scan_.asked != 0) {
                if (!ncrisc_noc_reads_flushed(noc_index)) {
                    return;
                }
                invalidate_l1_cache();
                if (!add_lines()) {
                    scanned(false);
                    return;
                }
            }
            if (scan_.core == part_.count) {
                if (scan_.pass == 1) {
                    const Totals &one = scan_.totals[0], &two = scan_.totals[1];
                    scanned(
                        one.sent == two.sent && one.consumed == two.consumed &&
                        one.in == two.in && one.out == two.out &&
                        one.sent + one.in == one.consumed + one.out
                    );
                    return;
                }
                scan_.pass = 1;
                scan_.core = 0;
            }
            ask_lines();
        }

        // The end: the last report has left (the far side may still need it), what
        // crossed is counted, a give-up's line. kGave* code.
        uint32_t finish() {
            if (where_ == 0 && !noc_timeout(core_, [this] {
                return send_report();
            })) {
                fail(kWhereLinkSent, 0);
            }
            count_crossed();
            if (where_ == 0 && !noc_timeout(core_, [] {
                return link_flushed();
            })) {
                fail(kWhereLinkSent, 1);
            }
            return where_ == 0 ? kGaveNone : kGaveStop;
        }

        void stopped() {
            fail(kWhereMessagesStopped, 0);
        }

        void count_crossed() {
            if (lines_ != 0) {
                cross_count(
                    view_.link_area(),
                    KM_CROSS_MESSAGES,
                    lines_,
                    lines_ * messages_.message_bytes
                );
                lines_ = 0;
            }
        }

    private:
        struct Totals {
            uint32_t sent = 0, consumed = 0, in = 0, out = 0;
        };

        struct Scan {
            uint32_t pass = 0, core = 0, asked = 0;
            Totals totals[2];
        };

        // Counter tile 0's ready line, asked for.
        void look() const {
            noc_async_read(
                core_.core_noc(
                    ranks_.tile_core(0), arguments_.control + KM_CONTROL_TAILS
                ),
                region_ + kLinkFound,
                16
            );
        }

        bool all_started() const {
            volatile tt_l1_ptr uint8_t*
                started = (
                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(at(kLinkStarted))
                );
            for (uint32_t link = 0; link < blocks_.links; link++) {
                if (started[link] != (run_index_ & 0xFF)) {
                    return false;
                }
            }
            return true;
        }

        static km_command_t group_of(const km_command_t& command) {
            km_command_t run = command;
            run.group = command.a0;
            return run;
        }

        volatile tt_l1_ptr uint32_t* at(uint32_t offset) const {
            return l1(region_ + offset);
        }

        uint64_t wait() const {
            return static_cast<uint64_t>(arguments_.wait_limit) << 10;
        }

        // The credits' table: a byte a rank of the link, in whole 16 bytes.
        LinkBytes table() const {
            return LinkBytes::of<16>(lines_a_table_);
        }

        uint32_t table_header() const {
            return count_ * kBlockSlots;
        }

        uint32_t header_at(uint32_t which) const {
            return region_ + kLinkHeaders + which * kLinkHeaderBytes;
        }

        LinkHeaderAt header(uint32_t which) const {
            return link_header(header_at(which), 1);
        }

        // `offset` in the far link CPU's region.
        uint64_t far(uint32_t offset) const {
            const uint32_t peer = at(kLinkPeer)[0];
            return link_noc(peer & 0xFFFF, peer >> 16, region_ + offset);
        }

        void send(uint32_t which, uint32_t from, LinkBytes size) {
            link_sender().send_across_stateful(
                reinterpret_cast<LinkHeaderAt>(header_at(which)), from, size.bytes()
            );
        }

        void fail(uint32_t where, uint32_t seen) {
            if (where_ != 0) {
                return;
            }
            where_ = where;
            link_gave_up(arguments_.control, region_, where, run_, seen);
            if (link_ == 0) {
                status(KM_MESSAGES_GAVE_UP, 0, where);
            } else {  // link 0's service gives up on it
                const uint32_t to = blocks_.region + kLinkOther;
                small_.byte(core_.core_noc(blocks_.core, to), to, where);
            }
        }

        // One 16-byte store of {run, state, sent, consumed} at the submitter.
        bool status(uint32_t state, uint32_t sent, uint32_t consumed) {
            volatile tt_l1_ptr uint32_t*
                out = (core_.control(KM_CONTROL_MESSAGES) + KM_MESSAGES_OUT / 4);
            out[0] = run_;
            out[1] = state;
            out[2] = sent;
            out[3] = consumed;
            invalidate_l1_cache();  // a fence: the NoC reads the stored line
            noc_async_write(
                arguments_.control + KM_CONTROL_MESSAGES + KM_MESSAGES_OUT,
                core_.disp_noc(messages_.lines + 16 * arguments_.me),
                16
            );
            return noc_timeout(core_, [] {
                return ncrisc_noc_nonposted_writes_flushed(noc_index);
            });
        }

        // The ready blocks, from the rank the last pass stopped at: each from where it
        // lies. Its slot is written again only after its credit, long after it left.
        bool send_blocks() {
            bool moved = false;
            for (uint32_t seen = 0; seen < count_; seen++) {
                const uint32_t ready = at(kLinkReady)[next_];
                for (uint32_t slot = 0; ready != 0 && slot < kBlockSlots; slot++) {
                    const uint32_t lines = ready >> 8 * slot & 0xFF;
                    if (lines == 0) {
                        continue;
                    }
                    if (!link_sender().space()) {
                        blocked_ = true;
                        return moved;
                    }
                    reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                        at(kLinkReady) + next_
                    )[slot] = 0;
                    const uint32_t which = next_ * kBlockSlots + slot;
                    const LinkBytes size = (
                        LinkBytes::of<64>(lines * (messages_.message_bytes / 64))
                    );
                    link_counted_again(
                        reinterpret_cast<LinkHeaderAt>(header_at(which)), lines, size
                    );
                    invalidate_l1_cache();  // a fence: the NoC reads the stored header
                    send(which, slots_ + which * kBlockBytes, size);
                    lines_ += lines;
                    moved = true;
                }
                next_ = next_ + 1 < count_ ? next_ + 1 : 0;
            }
            return moved;
        }

        // The blocks of ours the far ranks handed on, each rank's count as it changed.
        bool give_credits() {
            bool moved = false;
            volatile tt_l1_ptr uint32_t* given = at(kLinkGiven);
            for (uint32_t word = 0; word < words_; word++) {
                const uint32_t now = at(kLinkFarTaken)[word];
                const uint32_t changed = now ^ given[word];
                for (uint32_t byte = 0; changed != 0 && byte < 4; byte++) {
                    if ((changed >> 8 * byte & 0xFF) != 0) {
                        const uint32_t core = (
                            first_ + (4 * word + byte) * blocks_.links
                        );
                        const uint32_t to = area_ + kBlocksCredit;
                        small_.byte(
                            core_.core_noc(core, to), to, now >> 8 * byte & 0xFF
                        );
                    }
                }
                if (changed != 0) {
                    given[word] = now;
                    moved = true;
                }
            }
            return moved;
        }

        // The blocks of the far ranks ours handed on, every rank's count in one packet.
        bool send_table() {
            volatile tt_l1_ptr uint32_t* shown = at(kLinkShown);
            bool changed = false;
            for (uint32_t word = 0; word < words_; word++) {
                changed |= at(kLinkTaken)[word] != shown[word];
            }
            if (!changed || !link_sent()) {
                return false;
            }
            if (!link_sender().space()) {
                blocked_ = true;
                return false;
            }
            const uint32_t copy = kLinkTables + (tables_++ & 1) * kLinkRanksMost;
            for (uint32_t word = 0; word < words_; word++) {
                shown[word] = at(kLinkTaken)[word];
                at(copy)[word] = shown[word];
            }
            invalidate_l1_cache();  // a fence: the NoC reads the stored copy
            send(table_header(), region_ + copy, table());
            return true;
        }

        // This side's report for sending: words, then a new version.
        void publish(bool quiet, uint32_t in, uint32_t out) {
            volatile tt_l1_ptr uint32_t* words = at(kLinkReport);
            const uint32_t first = run_index_ | (quiet ? kLinkQuietBit : 0u);
            if (
                words[0] != first || words[1] != in || words[2] != out || words[3] == 0
            ) {
                words[0] = first;
                words[1] = in;
                words[2] = out;
                words[3] = words[3] + 1 == 0 ? 1 : words[3] + 1;
            }
        }

        // The report across, if it is new. True: the far side has it, or will.
        bool send_report() {
            volatile tt_l1_ptr uint32_t* words = at(kLinkReport);
            if (words[3] == reported_) {
                return true;
            }
            if (!link_sent() || !link_sender().space()) {
                return false;
            }
            for (uint32_t word = 0; word < 4; word++) {
                at(kLinkReportOut)[word] = words[word];
            }
            invalidate_l1_cache();  // a fence: the NoC reads the stored copy
            send(table_header() + 1, region_ + kLinkReportOut, LinkBytes::of<16>());
            reported_ = words[3];
            return true;
        }

        // The runs the far side's report is ahead of ours (mod 2^31).
        uint32_t far_ahead() const {
            const uint32_t far = at(kLinkFarReport)[0] & ~kLinkQuietBit;
            return (far - run_index_) & ~kLinkQuietBit;
        }

        // Both sides quiet: the far report (read twice alike) is, every line that left
        // one side came in at the other; or the far side has ended this run.
        bool far_quiet() const {
            volatile tt_l1_ptr uint32_t* far = at(kLinkFarReport);
            const uint32_t words[4] = {far[0], far[1], far[2], far[3]};
            invalidate_l1_cache();
            for (uint32_t word = 0; word < 4; word++) {
                if (far[word] != words[word]) {
                    return false;
                }
            }
            if (((words[0] & ~kLinkQuietBit) - run_index_) != 0) {
                return far_ahead() < kLinkQuietBit >> 1;
            }
            volatile tt_l1_ptr uint32_t* here = at(kLinkReport);
            return (
                (words[0] & kLinkQuietBit) != 0 && words[1] == here[2] &&
                words[2] == here[1]
            );
        }

        // Asks for the counts and status lines of the next cores of the RUN here.
        void ask_lines() {
            const uint32_t left = part_.count - scan_.core;
            scan_.asked = left < kLinkBatch ? left : kLinkBatch;
            for (uint32_t index = 0; index < scan_.asked; index++) {
                noc_async_read(
                    core_.core_noc(
                        part_.first + scan_.core + index,
                        arguments_.control + KM_CONTROL_MESSAGES + KM_MESSAGES_SENT
                    ),
                    region_ + kLinkLines + index * kLinkLineBytes,
                    kLinkLineBytes
                );
            }
        }

        // Adds what they answered to the pass's totals; false: a core is not idle.
        bool add_lines() {
            Totals& totals = scan_.totals[scan_.pass];
            for (uint32_t index = 0; index < scan_.asked; index++) {
                volatile tt_l1_ptr uint32_t* words = (
                    at(kLinkLines + index * kLinkLineBytes)
                );
                volatile tt_l1_ptr uint32_t*
                    line = (words + (KM_MESSAGES_OUT - KM_MESSAGES_SENT) / 4);
                if (
                    line[KM_MESSAGES_LINE_RUN] != run_ ||
                    line[KM_MESSAGES_LINE_STATE] != KM_MESSAGES_IDLE
                ) {
                    return false;
                }
                totals.sent += line[KM_MESSAGES_LINE_SENT];
                totals.consumed += line[KM_MESSAGES_LINE_CONSUMED];
                totals.out += words[1];
                totals.in += words[2];
            }
            scan_.core += scan_.asked;
            scan_.asked = 0;
            return true;
        }

        void scanned(bool quiet) {
            scanning_ = false;
            moved_at_ = wall64();  // the next scan a while from now
            here_quiet_ = quiet;
            const Totals& totals = scan_.totals[0];
            publish(quiet, quiet ? totals.in : 0, quiet ? totals.out : 0);
        }

        const Core& core_;
        const Args& arguments_;
        const MessagesArgs messages_;
        const BlocksArgs blocks_;
        const uint32_t link_, region_;
        const km_command_t run_command_;
        const Islands view_;
        const MessageRanks ranks_;
        const Part part_;
        const uint32_t count_, first_, area_, slots_, lines_a_table_, words_;
        SmallWrites small_;
        uint32_t where_ = 0, run_ = 0, run_index_ = 0, reported_ = 0;
        uint32_t next_ = 0, passes_ = 0, tables_ = 0, lines_ = 0;
        uint64_t started_ = 0, stalled_at_ = 0, moved_at_ = 0;
        bool up_ = false, blocked_ = false, stalled_ = false;
        bool scanning_ = false;
        bool here_quiet_ = false;
        bool idle_shown_ = false;
        bool looking_ = false;
        Scan scan_;
    };

    // A PAGES command of mode KM_PAGES_MESSAGES on each CPU that holds a link: the
    // link's service of the RUN (a0) until it ends.
    template <typename Core>
    __attribute__((noinline)) uint32_t
    link_messages(const Core& core, const km_command_t& command) {
        LinkService<Core> service(core, command);
        if (service.start()) {
            for (uint32_t idle = 0; service.where() == 0;) {
                invalidate_l1_cache();
                if (core.stop()) {
                    service.stopped();
                    break;
                }
                if (service.pass()) {
                    idle = 0;
                    continue;
                }
                service.quiet();
                if (++idle % 16 == 0) {  // the end comes long after the last block
                    service.count_crossed();
                    if (service.ended()) {
                        break;
                    }
                }
            }
        }
        return service.finish();
    }

}  // namespace km
