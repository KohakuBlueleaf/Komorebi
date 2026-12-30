// What every persistent kernel of a tile uses: runtime-owned buffers, the state words,
// the start-up arguments, the clock, and the wait (timeout, stop flag).
#pragma once

#include <stdint.h>

#if KM_WAIT_SHARED
#include <type_traits>
#endif

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/cb_api.h"
#include "api/compute/common.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "km_bits.hpp"
#include "km_command.hpp"
#include "km_island.hpp"

// KM_GUARD 1 (default): a command's deadline, give-up and inspect (live words, abort
// word, timed barriers). 0 (km.Program(guard=False)): none; KM_GUARDED(...) is empty.
#if !defined(KM_GUARD)
#define KM_GUARD 1
#endif
#if KM_GUARD
#define KM_GUARDED(...) __VA_ARGS__
#else
#define KM_GUARDED(...) static_cast<void>(0)
#endif

// Where a program's own arguments start among a run's (a part of program p in a run of
// several: after the earlier programs'; komorebi.program.several); 0 if not given.
#if !defined(KM_PROGRAM_ARGS_AT)
#define KM_PROGRAM_ARGS_AT 0
#endif

#if defined(KM_CHECK_NOC_SOURCES) && !defined(COMPILE_FOR_TRISC)
namespace km {

    // Debug builds (KM_CHECK_NOC_SOURCES): a write's source at or above MEM_L1_SIZE (a
    // kernel's static, local memory) never completes; the CPU stops here, before it.
    inline uint32_t noc_source(uint32_t source) {
        if (source >= MEM_L1_SIZE) {
            for (;;) {
                asm volatile("");
            }
        }
        return source;
    }

}  // namespace km

// Every NoC write and multicast write made after this line (the runtime's headers and
// the kernels that include them) checks its source.
#define noc_async_write(source, ...) \
    noc_async_write(::km::noc_source(source), __VA_ARGS__)
#define noc_async_write_multicast(source, ...) \
    noc_async_write_multicast(::km::noc_source(source), __VA_ARGS__)
#endif

namespace km {

    // The island area of this core's control block: every kernel's argument 0 is the
    // control block's address.
    template <int>
    inline const volatile uint32_t* island_area() {
        return (
            reinterpret_cast<const volatile uint32_t*>(
                get_arg_val<uint32_t>(0) + KM_CONTROL_ISLANDS
            )
        );
    }

    constexpr uint32_t kBoundLines = 4;  // a CPU's page bounds kept (KM_GUARD)

#if KM_GUARD && !defined(KM_OVERLAY_PART)
    // A CPU's last page bounds (km_extent.hpp's bound_pages): the word + 1 (0: empty),
    // the page bytes and the pages of that size it holds.
    struct BoundLine {
        uint32_t tag;
        uint32_t bytes;
        uint32_t pages;
    };

    inline BoundLine bound_lines[kBoundLines];  // each CPU its own (zero at start)
    inline uint32_t bound_next;                 // the line the next miss fills
    inline uint32_t bound_generation;  // KM_ISLAND_BOUNDS as the lines were read

    // At each command: the lines emptied when the bounds' generation (the island
    // header's KM_ISLAND_BOUNDS) moved since the last command.
    inline void bounds_command() {
        const uint32_t generation = island_area()[KM_ISLAND_BOUNDS];
        if (generation != bound_generation) {
            for (BoundLine& line : bound_lines) {
                line.tag = 0;
            }
            bound_generation = generation;
        }
    }
#endif

    // Runtime-owned circular buffers: the tokens the reader hands to compute and
    // writer, and the per-command trace (only when tracing).
    constexpr uint32_t kCbTokenCompute = 29;
    constexpr uint32_t kCbTokenWriter = 30;
    constexpr uint32_t kCbTrace = 31;
    constexpr uint32_t kTokenBytes = 64;
    // Word of each 16-byte DONE slot (word 0 counts the cores): the last sequence
    // whose compute body returned in that slot, written by unpack, read by the writer.
    constexpr uint32_t kDoneCompute = 1;
    // An ordered run, at every row's first core: the last command of the slot that
    // every core has left (km_ordered.hpp).
    constexpr uint32_t kDoneAll = 3;

    // State words (32-bit, from KM_CONTROL_STATE). A gave-up word is code | where << 8
    // | slot << 16; its sequence number is in the next word. Counters saturate.
    constexpr uint32_t kStLast = 0;  // KM_RING_SLOTS words: last sequence consumed
    constexpr uint32_t kStReported = KM_RING_SLOTS;  // last sequence reported, per slot
    constexpr uint32_t kStReader = 2 * KM_RING_SLOTS;       // reader gave-up word
    constexpr uint32_t kStReaderSequence = kStReader + 1;   // its sequence number
    constexpr uint32_t kStWriter = kStReader + 2;           // writer gave-up word
    constexpr uint32_t kStWriterSequence = kStReader + 3;   // its sequence number
    constexpr uint32_t kStCompute = kStReader + 4;          // compute gave-up word
    constexpr uint32_t kStComputeSequence = kStReader + 5;  // its sequence number
    constexpr uint32_t kStRuns = kStReader + 6;             // commands the reader took
    constexpr uint32_t kStPasses = kStReader + 7;  // ring passes in next(), all calls
    constexpr uint32_t kStNextCycles = kStReader + 8;  // cycles in next(), all, / 16
    constexpr uint32_t kStCompleted = kStReader + 9;   // commands the writer finished
    constexpr uint32_t kStSeen = kStReader + 10;       // commands compute took
    constexpr uint32_t kStWrong = kStReader + 11;      // unpack, math, pack: bad copies
    constexpr uint32_t kStEnds = kStReader + 12;       // reader, writer, compute: kEnd*
    constexpr uint32_t kStMagic = kStReader + 13;      // kStateMagic | tag << 8 | me
    constexpr uint32_t kStSlotWrong = kStReader + 14;  // not run: slot not theirs
    constexpr uint32_t kStTraceDropped = kStReader + 15;  // past the trace's capacity
    constexpr uint32_t kStateWords = kStReader + 16;
    static_assert(kStateWords == KM_STATE_WORDS, "the control block's state words");
    constexpr uint32_t kStateMagic = 0x4B000000;

    // Gave-up codes, where codes and how a kernel left.
    constexpr uint32_t kGaveNone = 0;
    constexpr uint32_t kGaveStop = 1;     // the stop flag was set
    constexpr uint32_t kGaveLimit = 2;    // the wait timed out
    constexpr uint32_t kGaveBadItem = 3;  // a multi-page item would pass the buffer end
    constexpr uint32_t kGaveBadBroadcast = 4;  // a broadcast's arguments do not fit the command
    constexpr uint32_t kGaveBadTransfer = 6;  // a transfer's bounds, or PCIe routing left
    // The dispatcher gave the command up at its deadline (its abort word): the kernels
    // leave its body, clear what it left and take the next command.
    constexpr uint32_t kGaveDeadline = 7;
    // A page line refused before it held anything (km_ask.hpp): per command as a
    // deadline's, no stop flag; the core takes its next command.
    constexpr uint32_t kGaveRefused = 8;
    static_assert(
        kGaveRefused == kGaveDeadline + 1 && kGaveBadTransfer < kGaveDeadline,
        "command_gave_up: the codes from kGaveDeadline up are a command's own"
    );
    constexpr uint32_t kWhereCheckin = 1;   // leader collecting start-up check-ins
    constexpr uint32_t kWhereToken = 2;     // reader waiting for free token pages
    constexpr uint32_t kWhereNext = 3;      // reader waiting for a command
    constexpr uint32_t kWhereStall = 4;     // a handler waiting for the stop flag
    constexpr uint32_t kWhereComplete = 5;  // leader waiting for its cores
    constexpr uint32_t kWhereWriter = 6;    // writer waiting for a token
    constexpr uint32_t kWhereData = 7;      // a handler's timed buffer wait
    constexpr uint32_t kWhereCToken = 8;    // compute (unpack) waiting for a token
    constexpr uint32_t kWhereCInput = 9;    // compute (unpack) waiting for input pages
    constexpr uint32_t kWhereCOutput = 10;  // compute (pack) waiting for output space
    constexpr uint32_t kWhereCDone = 11;    // writer: compute's and reader's bodies
    constexpr uint32_t kEndExit = 1;        // left on an EXIT command
    constexpr uint32_t kEndGaveUp = 2;      // left after its own wait gave up
    constexpr uint32_t kEndAbort = 3;       // left on the EXIT handed after a give-up
    constexpr uint32_t kEndReader = 0;      // bytes of kStEnds; kStWrong: unpack, ...
    constexpr uint32_t kEndWriter = 1;
    constexpr uint32_t kEndCompute = 2;

    // Where codes of broadcast (km_broadcast.hpp).
    constexpr uint32_t kWhereBroadcastBegin = 12;  // broadcast: arguments or buffer at a command
    constexpr uint32_t kWhereBroadcastDone = 13;  // broadcast sender: DONE markers, its NoC barriers
    constexpr uint32_t kWhereBroadcastValid = 14;  // broadcast receiver waiting for VALID
    constexpr uint32_t kWhereBroadcastFree = 15;  // broadcast: its compute's pops, its last markers

    // Where codes of a port's wait (reader) and of an emit (writer): the gave-up word's
    // top byte is the port; the port keeps the count it wanted (KM_PORT_WANT).
    constexpr uint32_t kWherePort = 17;
    constexpr uint32_t kWhereEmit = 18;

    // Where codes of a dynamic run (km_messages.hpp), KM_MESSAGES_GAVE word 0; word 1
    // position, word 2 run, word 3 the word 0 at a gap or a lost answer's destination.
    constexpr uint32_t kWhereMessagesGap = 19;  // reserved message: not landed in time
    constexpr uint32_t kWhereMessagesOverflow = 20;  // IN_TAIL - IN_HEAD passed the capacity
    constexpr uint32_t kWhereMessagesAtomic = 21;  // a reservation was not answered in time
    constexpr uint32_t kWhereMessagesFlush = 22;                // writer: message writes did not leave
    constexpr uint32_t kWhereMessagesRead = 23;  // reader: message reads did not land
    constexpr uint32_t kWhereMessagesInPage = 24;  // reader: no free packet page
    constexpr uint32_t kWhereMessagesLine = 25;  // the status line write did not leave
    constexpr uint32_t kWhereMessagesBadDest = 26;  // forward or send outside the group
    constexpr uint32_t kWhereMessagesNext = 27;     // compute's wait for a packet
    constexpr uint32_t kWhereMessagesOutPage = 28;  // compute's wait for an outgoing page
    constexpr uint32_t kWhereMessagesOutbox = 29;  // writer: wait for an outgoing message
    constexpr uint32_t kWhereMessagesStopped = 30;  // the stop flag ended the run
    constexpr uint32_t kWhereMessagesAlign = 31;  // pages or messages not 64-B aligned
    constexpr uint32_t kWhereMessagesLost = 32;   // a reservation's answer never landed
    constexpr uint32_t kWhereMessagesFill = 33;   // the start-up zero fill of the queue
    constexpr uint32_t kWhereMessagesFull = 34;  // positions reached 2^30: reload the program
    constexpr uint32_t kWhereMessagesCounter = 35;  // counter tile not ready, or no cores
    // Where codes of an overlay (km_overlay.hpp): the gave-up word's top half is the
    // overlay's number. kGaveOverlay: unknown, no part here, too large, no free slot.
    constexpr uint32_t kGaveOverlay = 5;
    constexpr uint32_t kWhereOverlayFind = 36;  // the table or the slots
    constexpr uint32_t kWhereOverlayLoad = 37;  // the read of a part from DRAM
    constexpr uint32_t kWhereOverlayMeet = 38;  // the reader and a follower meet for a load
    constexpr uint32_t kWhereProgramSwitch = 39;  // a load of a program: its buffers
    static_assert(
        kWhereOverlayFind == kWhereMessagesCounter + 1 && kWhereOverlayMeet < 40,
        "overlay where codes: 36 to 38, after the dynamic ones"
    );
    // A dynamic run whose handlers are overlay parts: a message names a handler (or a
    // program) that is not the program's; a handler's part did not load.
    constexpr uint32_t kWhereMessagesHandler = 40;
    constexpr uint32_t kWhereMessagesLoad = 41;
    constexpr uint32_t kWhereProgramStart = 42;  // compute: no start-up for the program
    // A transfer to or from the host channel (km_transfer.hpp), on the reader.
    constexpr uint32_t kWhereToHost = 43;
    constexpr uint32_t kWhereFromHost = 44;
    constexpr uint32_t kWhereCopy = 45;  // a copy between DRAM pages
    // The runtime's own NoC barriers, the compute threads' words to each other, and the
    // clear after a command was given up (a consumer waits for the buffer's producer).
    constexpr uint32_t kWhereNocFlush = 46;
    constexpr uint32_t kWhereCMailbox = 47;  // math or pack waiting for unpack's word
    constexpr uint32_t kWhereCConfirm = 48;  // unpack waiting for math's and pack's
    constexpr uint32_t kWhereClear = 49;
    // A message's body: too long, not aligned, or not written in time.
    constexpr uint32_t kWhereMessagesBody = 50;
    // Pages across a link: a bound, a read, the router's room, its teardown, a count.
    constexpr uint32_t kWherePages = 51;
    // A core's ask for pages another island holds (km_ask.hpp): its line, the answer;
    // the gave-up word's top byte is the island asked.
    constexpr uint32_t kWhereAsk = 52;
    // Where codes of the X280 port (km_x280.hpp, the gave-up word of the kernel).
    constexpr uint32_t kWhereX280Send = 53;    // a store to the X280 core did not leave
    constexpr uint32_t kWhereX280Answer = 54;  // no answer to an ask in time
    constexpr uint32_t kWhereX280Tell = 55;    // no tell from the X280 core in time
    constexpr uint32_t kWhereX280None = 56;  // the program gave this core no X280 core
    // Where codes of a link (km_link.hpp; KM_MESSAGES_GAVE and kLinkGave word 0).
    constexpr uint32_t kWhereLinkArgs = 57;      // its arguments
    constexpr uint32_t kWhereLinkCredit = 59;    // a writer: no block came back in time
    constexpr uint32_t kWhereLinkRouter = 60;    // no space at the router
    constexpr uint32_t kWhereLinkSent = 61;      // a packet's writes did not leave
    constexpr uint32_t kWhereLinkRunFound = 66;  // the RUN's counter tile not ready
    constexpr uint32_t kWhereLinkUp = 67;        // the far side is not in the run
    // 68: the relay's (an ask not served), retired: km::write_l1 crosses
    constexpr uint32_t kWhereCoreIndex = 69;  // KM_GUARD: no core at that index
    // No free slot for an overlay's part, each running one: the gave-up word's top
    // byte is the kernel's slots, the byte below it the overlay's number.
    constexpr uint32_t kWhereOverlaySlots = 70;
    // An ask's or a put line's waits (km_ask.hpp, km_pages.hpp), each by name in a
    // core's live words while it waits; the give-up word names kWhereAsk.
    constexpr uint32_t kWhereAskConfirm = 71;  // the far island's word for a line before
    constexpr uint32_t kWhereAskNumber = 72;  // the link core's answer: the line's number
    constexpr uint32_t kWhereAskPlace = 73;  // its place in the link core's queue
    constexpr uint32_t kWhereAskSlot = 74;   // room in a page CPU's ring for a piece
    constexpr uint32_t kWhereAskSent = 75;   // the line's or the pages' writes leaving
    constexpr uint32_t kWhereAskCount = 76;  // the port's count of pages asked or put
    // A direct message to a rank that is no declared receiver of this core.
    constexpr uint32_t kWhereMessagesDirect = 77;
    // A page call past its tensor's last page (KM_GUARD, km_extent.hpp): the gave-up
    // word's slot | the page's low byte << 8; live word kLvLine 1 << 31 | the page.
    constexpr uint32_t kWherePageRange = 78;
    constexpr uint32_t kWhereMove = 79;  // a mover's km::move with no block to move
    // A write into a rank's L1 or an add to its word (km_far.hpp): the gave-up word's
    // top byte is the rank's island.
    constexpr uint32_t kWhereFar = 80;
    // A page write whose L1 source or page bytes leave the low four address bits
    // (KM_GUARD, km_extent.hpp): the NoC would land it at the page's own alignment.
    constexpr uint32_t kWherePageSource = 81;
    // A put batch never sent at its command's end (KM_GUARD over islands, km_worker.hpp
    // puts_sent): the top byte the command's handler; 0: met at a later command's put.
    constexpr uint32_t kWherePutUnsent = 82;
    // A class's send (self.send in lines) with no quota left: the gave-up word's
    // position is the destination rank.
    constexpr uint32_t kWhereMessagesQuota = 83;
    // A tensor table row read into a RISC's cache (km_table_cache.hpp) did not land
    // within the wait limit: the CPU stops there (live where), its command given up.
    constexpr uint32_t kWhereTableRow = 84;
    // A put batch refused at its send (km_ask.hpp put_batch_send), by its cause; the
    // gave-up word's top byte the holder.
    constexpr uint32_t kWherePutRoute = 85;   // no route (a link apart, or KM_FAR_PUTS)
    constexpr uint32_t kWherePutCore = 86;    // a core index past KM_CORES_MAX
    constexpr uint32_t kWherePutPacket = 87;  // a batch larger than the packet
    constexpr uint32_t kWherePutRings = 88;   // no rings at its link core
    constexpr uint32_t kWherePutLanding = 89;  // no landing pages there
    // km::all_gather given a tree: each share comes from its own island (no tree).
    constexpr uint32_t kWhereGatherTree = 90;
    // A delivery line (a dynamic run's message to another island's rank) refused by a
    // link core: its island, its messages' or body's sizes (km_deliver.hpp).
    constexpr uint32_t kWhereMessagesRefused = 91;
    // A get line refused by the island holding its page (its page, range or room past
    // that island's checks): the gave-up word's top byte is that island.
    constexpr uint32_t kWhereAskRefused = 92;
    // A put line's confirmation said refused (KM_OWN_REFUSED): a put batch with a bad
    // record (the earlier records written), at km::put_wait or the next batch's send.
    constexpr uint32_t kWherePutRefused = 93;
    // A km::move stream whose half is a buffer index of 32 or above (a core has 32):
    // the gave-up word's slot is that index.
    constexpr uint32_t kWhereMoveBuffer = 94;
    // A put, or an ask answered into DRAM, toward another island on a chip whose link
    // packets may not reach the far chip's DRAM (KM_LINK_NO_FAR_DRAM; hazards.md).
    constexpr uint32_t kWhereFarDram = 95;
    // A far page, put or collective in a build without the far paths (KM_ISLAND_NEAR),
    // refused by the host at submit; the gave-up word's top byte: the island, if any.
    constexpr uint32_t kWhereNear = 96;
    constexpr uint32_t kNearNoIsland = 0xFFu;  // the island a collective names: none
    constexpr uint32_t kNearNotWhole = 0xFEu;  // a tensor not whole on this island
    // A collective's guard (km_ask.hpp coll_guard): the gave-up word's slot byte is
    // what (kColl*) << 4 | 0xF, its top byte the island.
    constexpr uint32_t kWhereColl = 97;
    constexpr uint32_t kCollStale = 1;  // a collective given up, not yet cleared
    constexpr uint32_t kCollGen = 2;    // the core's generation words read or written
    constexpr uint32_t kCollNone = 3;   // no generation page on this load
    // A collective's landing where links may not target far DRAM (km_ask.hpp land_run):
    // the slot byte is what was waited for (kLand*) << 4 | port, top byte the island.
    constexpr uint32_t kWhereLand = 98;
    constexpr uint32_t kLandSlot = 1;     // a free slot in the far leader's landing
    constexpr uint32_t kLandCredits = 2;  // the last credits of this collective
    constexpr uint32_t kLandShare = 3;    // a share's pages (port 15: by any port)
    constexpr uint32_t kLandHeader = 4;   // a slot whose header names no page here
    constexpr uint32_t kLandWrite = 5;    // a slot's pages written into DRAM
    constexpr uint32_t kLandNone = 6;     // no landing on this load
    constexpr uint32_t kLandGen = 7;      // the core's generation row written (drops)
    // A change of pages at shared indices (km_shared_indices.hpp): the reader waiting
    // for the four and the indices to empty, or a CPU waiting for the reader's go.
    constexpr uint32_t kWhereShare = 99;
    // A page asked for in a message loop (km_fetch.hpp): the word seen says why
    // (kFetch*).
    constexpr uint32_t kWhereMessagesFetch = 100;
    // A thread's line Python would raise at (km_threads.hpp): the position is the
    // line's site in the program's list, `seen` the value there.
    constexpr uint32_t kWhereMessagesFault = 101;

    // Every where code is in this one table, each once: the list rises (the host names
    // them from this header).
    static_assert(
        [] {
            const uint32_t codes[] = {
                kWhereCheckin,
                kWhereToken,
                kWhereNext,
                kWhereStall,
                kWhereComplete,
                kWhereWriter,
                kWhereData,
                kWhereCToken,
                kWhereCInput,
                kWhereCOutput,
                kWhereCDone,
                kWhereBroadcastBegin,
                kWhereBroadcastDone,
                kWhereBroadcastValid,
                kWhereBroadcastFree,
                kWherePort,
                kWhereEmit,
                kWhereMessagesGap,
                kWhereMessagesOverflow,
                kWhereMessagesAtomic,
                kWhereMessagesFlush,
                kWhereMessagesRead,
                kWhereMessagesInPage,
                kWhereMessagesLine,
                kWhereMessagesBadDest,
                kWhereMessagesNext,
                kWhereMessagesOutPage,
                kWhereMessagesOutbox,
                kWhereMessagesStopped,
                kWhereMessagesAlign,
                kWhereMessagesLost,
                kWhereMessagesFill,
                kWhereMessagesFull,
                kWhereMessagesCounter,
                kWhereOverlayFind,
                kWhereOverlayLoad,
                kWhereOverlayMeet,
                kWhereProgramSwitch,
                kWhereMessagesHandler,
                kWhereMessagesLoad,
                kWhereProgramStart,
                kWhereToHost,
                kWhereFromHost,
                kWhereCopy,
                kWhereNocFlush,
                kWhereCMailbox,
                kWhereCConfirm,
                kWhereClear,
                kWhereMessagesBody,
                kWherePages,
                kWhereAsk,
                kWhereX280Send,
                kWhereX280Answer,
                kWhereX280Tell,
                kWhereX280None,
                kWhereLinkArgs,
                kWhereLinkCredit,
                kWhereLinkRouter,
                kWhereLinkSent,
                kWhereLinkRunFound,
                kWhereLinkUp,
                kWhereCoreIndex,
                kWhereOverlaySlots,
                kWhereAskConfirm,
                kWhereAskNumber,
                kWhereAskPlace,
                kWhereAskSlot,
                kWhereAskSent,
                kWhereAskCount,
                kWhereMessagesDirect,
                kWherePageRange,
                kWhereMove,
                kWhereFar,
                kWherePageSource,
                kWherePutUnsent,
                kWhereMessagesQuota,
                kWhereTableRow,
                kWherePutRoute,
                kWherePutCore,
                kWherePutPacket,
                kWherePutRings,
                kWherePutLanding,
                kWhereGatherTree,
                kWhereMessagesRefused,
                kWhereAskRefused,
                kWherePutRefused,
                kWhereMoveBuffer,
                kWhereFarDram,
                kWhereNear,
                kWhereColl,
                kWhereLand,
                kWhereShare,
                kWhereMessagesFetch,
                kWhereMessagesFault
            };
            for (uint32_t k = 1; k < sizeof(codes) / sizeof(codes[0]); k++) {
                if (codes[k] <= codes[k - 1]) {
                    return false;
                }
            }
            return true;
        }(),
        "where codes: one table, disjoint"
    );

    // What Core::flushed waits for: reads landed, writes sent from L1, writes or
    // atomics acknowledged.
    constexpr uint32_t kFlushReads = 0;
    constexpr uint32_t kFlushSent = 1;
    constexpr uint32_t kFlushWrites = 2;
    constexpr uint32_t kFlushAtomics = 3;

    // Live words (from KM_CONTROL_LIVE), each with one writer: kernel r (a role) writes
    // word kLv* + r. The dispatcher's inspect reads words 0 to 31 during the run.
    constexpr uint32_t kRoleReader = 0;
    constexpr uint32_t kRoleWriter = 1;
    constexpr uint32_t kRoleUnpack = 2;
    constexpr uint32_t kRoleMath = 3;
    constexpr uint32_t kRolePack = 4;
    constexpr uint32_t kRoles = 5;
    constexpr uint32_t kLvWhere = 0;      // + r: the runtime wait it is in; 0: none
    constexpr uint32_t kLvSequence = 5;   // + r: the command it runs; 0: none
    constexpr uint32_t kLvSlot = 10;      // + r: that command's slot
    constexpr uint32_t kLvFinished = 15;  // + r: commands it has left, a count
    constexpr uint32_t kLvTrace = 20;     // the trace's L1 address (reader); 0: none
    constexpr uint32_t kLvTraceCap = 21;  // sequences the trace holds
    constexpr uint32_t kLvGivenUp = 22;   // commands given up, writer's count
    constexpr uint32_t kLvLine = 23;  // role << 16 | line of a core.wait or check that gave up
    constexpr uint32_t kLvProduces = 24;  // + p: buffers producer p fills, a bit each
    // A give-up's page line left unserved, or a line number never written: + c (reader,
    // writer) its command's sequence, then the line's first page or the number;
    constexpr uint32_t kLvLost = 27;
    constexpr uint32_t kLvLostAt = 29;
    // 16 bits a CPU: bit 15 a number abandoned, 7-14 the island, 0-6 pages left (127:
    // or more).
    constexpr uint32_t kLvLostPages = 31;
    constexpr uint32_t kLvEnds = 32;  // pages pushed at a command's end (ends())
    constexpr uint32_t kLvWords = 128;
    constexpr uint32_t kProducerReader = 0;  // producers p: the reader, pack, writer
    constexpr uint32_t kProducerPack = 1;
    constexpr uint32_t kProducerWriter = 2;
    constexpr uint32_t kProducers = 3;
    constexpr uint32_t kClearBuffers = 29;  // buffers 0 to 28: the runtime's are above
    static_assert(
        kLvWords * 4 == KM_LIVE_BYTES && kLvEnds * 4 == KM_LIVE_READ &&
            kLvEnds + kProducers * 2 * 16 <= kLvWords && kLvTrace == KM_LIVE_TRACE &&
            kLvProduces + kProducers <= kLvLost && kLvLostPages < kLvEnds &&
            kLvSequence == KM_LIVE_SEQUENCE && kRoles == KM_LIVE_ROLES &&
            kLvTraceCap == KM_LIVE_TRACE_CAP,
        "live words"
    );
    static_assert(
        kWhereMessagesGap == kWhereEmit + 1 &&
            kWhereMessagesCounter == kWhereMessagesGap + 16 &&
            kWhereMessagesCounter < 256,
        "dynamic where codes: 19 to 35, after the runtime's, one byte"
    );

    // Slots of KM_CONTROL_OUT (16 bytes each), the sources of small NoC writes:
    // check-in, READY, hello (reader); acknowledgement (writer).
    constexpr uint32_t kOutCheckin = 0;
    constexpr uint32_t kOutReady = 1;
    constexpr uint32_t kOutHello = 2;
    constexpr uint32_t kOutAck = 3;
    constexpr uint32_t kOutSlots = (KM_CONTROL_CORES - KM_CONTROL_OUT) / 16;
    static_assert(
        KM_CONTROL_OUT % 16 == 0 && kOutAck < kOutSlots, "KM_CONTROL_OUT slots"
    );
    static_assert(KM_ACK_STRIDE == 16, "ack words are 16-byte slots");

    // Start-up arguments of the reader and the writer: runtime args 0 to kArgs - 1. The
    // program's own arguments follow. The compute kernel gets the kCArg* words.
    struct Args {
        uint32_t control;  // control block address, the same on every core
        uint32_t me;       // this core's index in the core order
        uint32_t cores;    // DRAM address of the core table (one page)
        uint32_t
            dispatcher_coordinates;  // NoC x | y << 16 of the dispatcher's ack words
        uint32_t ack_base;    // ack word of slot j at ack_base + j * KM_ACK_STRIDE
        uint32_t mailbox;     // hello address at the dispatcher; 0: send none
        uint32_t leader;      // start-up group: the leader's core index
        uint32_t rank;        // this core's check-in slot at the leader
        uint32_t peers;       // leader: cores that check in
        uint32_t ready_slot;  // leader: its READY word, at ready_base + slot * 16
        uint32_t ready_base;  // the dispatcher's READY words (not the ack words)
        uint32_t tag;         // per-process random tag, 16 bits
        uint32_t workers;     // cores 0 to workers - 1 run commands (an EXIT's group)
        uint32_t depth;       // ring slots scanned, 1 to KM_RING_SLOTS
        uint32_t row;         // cores per grid row (completion); 0: one level always
        uint32_t wait_limit;  // timeout of a wait for another core, 1024-cycle units
        uint32_t idle_limit;  // timeout of a wait for the next command; 0: none
        uint32_t trace;       // DRAM address of the trace, a page per core; 0: none
        uint32_t trace_cap;   // sequences traced: 1 to trace_cap
    };

    constexpr uint32_t kArgs = sizeof(Args) / 4;
    constexpr uint32_t kCArgControl = 0;  // compute: control block address
    constexpr uint32_t kCArgMe = 1;       // this core's index
    constexpr uint32_t kCArgWait = 2;     // wait_limit, as for reader and writer
    constexpr uint32_t kCArgIdle = 3;     // idle_limit
    constexpr uint32_t kComputeArgs = 4;

    // Trace command per sequence number: 4 words of wall-clock cycles (low 32 bits).
    constexpr uint32_t kTraceSeen = 0;  // reader took the command
    constexpr uint32_t kTraceDone = 1;  // writer: outputs written
    constexpr uint32_t kTraceSent = 2;  // writer: completion sent (leader: pushed)
    constexpr uint32_t kTraceExtra = 3;  // reader: ring passes it took; with a timestamp
                          // in a9: cycles from the timestamp to taking it
    constexpr uint32_t kTraceWords = 4;
    static_assert(kTraceWords * 4 == KM_TRACE_ENTRY, "a trace entry");

    // A 64-bit count from a live high word read before and after the low word; a carry
    // between them retries, and a second one returns the carry's own instant.
    template <typename High, typename Low>
    inline uint64_t wall64_of(High high, Low low) {
        for (uint32_t i = 0; i < 2; i++) {
            const uint32_t high_word = high();
            const uint32_t low_word = low();
            if (high() == high_word) {
                return static_cast<uint64_t>(high_word) << 32 | low_word;
            }
        }
        return static_cast<uint64_t>(high()) << 32;
    }

    // Wall clock: the live high word (WALL_CLOCK_L + 4) around the low word, the ISA
    // document's read when several RISCs read (WormholeB0 DebugTimestamper, Blackhole).
    inline uint64_t wall64() {
        // Not the latched WALL_CLOCK_H (0x1F8): the tile's one latch, which every
        // RISC's read of the low word sets, so another RISC's read tears ours by 2^32.
        return wall64_of(
            [] {
                return (
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                        RISCV_DEBUG_REG_WALL_CLOCK_L + 4
                    )
                );
            },
            [] {
                return (
                    *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                        RISCV_DEBUG_REG_WALL_CLOCK_L
                    )
                );
            }
        );
    }

    inline uint32_t wall() {
        return (
            *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(
                RISCV_DEBUG_REG_WALL_CLOCK_L
            )
        );
    }

    inline volatile tt_l1_ptr uint32_t* l1(uint32_t address) {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address);
    }

    // Adds `amount` to a counter that stops at 0xFFFFFFFF.
    inline void add_sat(volatile tt_l1_ptr uint32_t* counter, uint32_t amount) {
        const uint32_t sum = *counter + amount;
        *counter = sum < amount ? 0xFFFFFFFFu : sum;
    }

    // Byte `b` of state word `word` (each byte has one writer).
    inline void put_byte(
        volatile tt_l1_ptr uint32_t* state, uint32_t word, uint32_t byte, uint32_t value
    ) {
        reinterpret_cast<volatile tt_l1_ptr uint8_t*>(state + word)[byte] = value;
    }

    // True if `pages` pages from `ptr` (this side's fifo_rd_ptr or fifo_wr_ptr, in its
    // units) end at or before the limit of buffer cb: an item is one contiguous region.
    inline bool item_fits(uint32_t cb, uint32_t pointer, uint32_t pages) {
        const LocalCBInterface& circular_buffer = get_local_cb_interface(cb);
        return (
            pointer + pages * circular_buffer.fifo_page_size <=
            circular_buffer.fifo_limit
        );
    }

    // A ring that handlers of other items share (KM_RING_PADDED: a bit a buffer):
    // its size need not be a multiple of each item, an item is padded to its base.
    inline bool padded_ring([[maybe_unused]] uint32_t cb) {
#if defined(KM_RING_PADDED)
        return ((static_cast<uint32_t>(KM_RING_PADDED) >> cb) & 1u) != 0;
#else
        return false;
#endif
    }

#if defined(KM_RING_PADDED)
    // A padded ring's pages from `pointer` to its limit when an item does not fit
    // before it: the producer pushes them, the consumer pops them (the same steps).
    inline uint32_t ring_pad(uint32_t cb, uint32_t pointer, uint32_t pages) {
        const LocalCBInterface& ring = get_local_cb_interface(cb);
        if (
            !padded_ring(cb) || item_fits(cb, pointer, pages) ||
            pages * ring.fifo_page_size > ring.fifo_size
        ) {
            return 0;
        }
        return (ring.fifo_limit - pointer) / ring.fifo_page_size;
    }
#endif

    // A mover's copy of `words` words inside L1, from buffer `from_cb` to `to_cb`:
    // under the guard each range is checked inside its ring (else a give-up at `line`).
    template <typename Kernel>
    inline bool copy_l1(
        const Kernel& core,
        uint32_t to,
        uint32_t to_cb,
        uint32_t from,
        uint32_t from_cb,
        uint32_t words,
        uint32_t line = __builtin_LINE()
    ) {
#if KM_GUARD
        const auto inside = [words](uint32_t cb, uint32_t at) {
            const LocalCBInterface& ring = get_local_cb_interface(cb);
            return (
                at >= ring.fifo_limit - ring.fifo_size && words * 4 <= ring.fifo_size &&
                at + words * 4 <= ring.fifo_limit
            );
        };
        if (!inside(to_cb, to) || !inside(from_cb, from)) {
            return core.gave_up_at(kGaveBadItem, kWhereData, line);
        }
#endif
        volatile tt_l1_ptr uint32_t* out = l1(to);
        const volatile tt_l1_ptr uint32_t* in = l1(from);
        for (uint32_t word = 0; word < words; word++) {
            out[word] = in[word];
        }
        static_cast<void>(core);
        static_cast<void>(line);
        return true;
    }

#if KM_WAIT_SHARED  // the waits out of line: one copy of poll_stop for every wait site
    // A wait site's ready() called through a pointer: the one poll_stop instance's.
    // Made in poll_stop / poll_live only, never stored: the stack check relies on it.
    struct SharedReady {
        bool (*test)(void*);
        void* ready;

        bool operator()() const {
            return test(ready);
        }
    };

    template <typename Ready>
    inline bool ready_called(void* ready) {
        return (*static_cast<Ready*>(ready))();
    }

    uint32_t poll_stop_shared(
        volatile tt_l1_ptr uint32_t* stop,
        SharedReady ready,
        uint32_t limit,
        uint32_t grace,
        volatile tt_l1_ptr uint32_t* abort,
        uint32_t sequence
    );
#endif

    // ready() until it holds (kGaveNone); kGaveLimit after `limit` 1024-cycle units;
    // kGaveStop `grace` units after *stop; kGaveDeadline once *abort is `sequence`.
    template <typename Ready>
    inline uint32_t poll_stop(
        volatile tt_l1_ptr uint32_t* stop,
        Ready ready,
        uint32_t limit,
        uint32_t grace,
        volatile tt_l1_ptr uint32_t* abort = nullptr,
        uint32_t sequence = 0
    ) {
#if KM_WAIT_SHARED
        if constexpr (!std::is_same_v<Ready, SharedReady>) {
            const SharedReady shared = {ready_called<Ready>, &ready};
            return poll_stop_shared(stop, shared, limit, grace, abort, sequence);
        }
#endif
        uint64_t end = (
            limit == 0 ? ~0ull : wall64() + (static_cast<uint64_t>(limit) << 10)
        );
        bool stopped = false;
        for (uint32_t polls = 0;; polls++) {
            invalidate_l1_cache();
            if (ready()) {
                return kGaveNone;
            }
            if (abort != nullptr && *abort == sequence) {
                return kGaveDeadline;
            }
            if (!stopped && *stop != 0) {
                if (grace == 0) {
                    return kGaveStop;
                }
                stopped = true;
                const uint64_t grace_end = (
                    wall64() + (static_cast<uint64_t>(grace) << 10)
                );
                end = grace_end < end ? grace_end : end;
            }
            if ((polls & 15) == 15 && wall64() > end) {
                return stopped ? kGaveStop : kGaveLimit;
            }
        }
    }

#if KM_WAIT_SHARED
    __attribute__((noinline)) inline uint32_t poll_stop_shared(
        volatile tt_l1_ptr uint32_t* stop,
        SharedReady ready,
        uint32_t limit,
        uint32_t grace,
        volatile tt_l1_ptr uint32_t* abort,
        uint32_t sequence
    ) {
        return poll_stop(stop, ready, limit, grace, abort, sequence);
    }
#endif

    // Core table entry `index`. KM_GUARD (or KM_CHECK_NOC_SOURCES): past the table or 0
    // (no core) stops the CPU before a NoC address is made; live where kWhereCoreIndex.
    inline uint32_t core_entry(
        const volatile tt_l1_ptr uint32_t* table,
        uint32_t index,
        uint32_t control,
        uint32_t role
    ) {
#if KM_GUARD || defined(KM_CHECK_NOC_SOURCES)
        if (index >= KM_CORES_MAX || table[index] == 0) {
            if (role < kRoles) {
                l1(control + KM_CONTROL_LIVE)[kLvWhere + role] = kWhereCoreIndex;
            }
            for (;;) {
                asm volatile("");
            }
        }
#endif
        return table[index];
    }

#if KM_WAIT_SHARED && KM_GUARD
    uint32_t poll_live_shared(
        uint32_t control,
        uint32_t role,
        uint32_t where,
        bool abortable,
        SharedReady ready,
        uint32_t limit,
        uint32_t grace
    );
#endif

    // poll_stop for kernel `role` in the runtime wait `where` (0: not shown live), on
    // its command's abort word when `abortable`; its live where word shows the wait.
    template <typename Ready>
    inline uint32_t poll_live(
        uint32_t control,
        uint32_t role,
        uint32_t where,
        bool abortable,
        Ready ready,
        uint32_t limit,
        uint32_t grace
    ) {
#if KM_WAIT_SHARED && KM_GUARD
        if constexpr (!std::is_same_v<Ready, SharedReady>) {
            const SharedReady shared = {ready_called<Ready>, &ready};
            return (
                poll_live_shared(control, role, where, abortable, shared, limit, grace)
            );
        }
#endif
#if KM_GUARD
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        const uint32_t sequence = live[kLvSequence + role];
        volatile tt_l1_ptr uint32_t* abort = (
            abortable && sequence != 0
                ? l1(control + KM_CONTROL_ABORT) + live[kLvSlot + role] % KM_RING_SLOTS
                : nullptr
        );
        const uint32_t before = live[kLvWhere + role];
        if (where != 0) {
            live[kLvWhere + role] = where;
        }
        const uint32_t code = (
            poll_stop(
                l1(control + KM_CONTROL_STOP), ready, limit, grace, abort, sequence
            )
        );
        if (where != 0) {
            live[kLvWhere + role] = before;
        }
        return code;
#else
        // no live words, no abort word
        static_cast<void>(control + role + where + abortable);
        return poll_stop(l1(control + KM_CONTROL_STOP), ready, limit, grace);
#endif
    }

#if KM_WAIT_SHARED && KM_GUARD
    __attribute__((noinline)) inline uint32_t poll_live_shared(
        uint32_t control,
        uint32_t role,
        uint32_t where,
        bool abortable,
        SharedReady ready,
        uint32_t limit,
        uint32_t grace
    ) {
        return poll_live(control, role, where, abortable, ready, limit, grace);
    }
#endif

    // A give-up into state word pair `word`: a deadline's per command, the run goes on;
    // any other unless one came first, setting the tile's stop flag (all kernels end).
#if !defined(COMPILE_FOR_TRISC)  // a mover's give-ups: one copy (cold; large inlined)
    __attribute__((noinline))
#endif
    inline void command_gave_up(
        uint32_t control,
        uint32_t word,
        uint32_t code,
        uint32_t where,
        uint32_t slot,
        uint32_t sequence
    ) {
        volatile tt_l1_ptr uint32_t* state = l1(control + KM_CONTROL_STATE);
        const uint32_t held = state[word] & 0xFF;
#if KM_GUARD && defined(KM_PAGE_LINKS)
        // kGaveRefused, the one code above kGaveDeadline, a command's own as it is
        const bool after_deadline = held >= kGaveDeadline;
        if (code >= kGaveDeadline) {
#else
        const bool after_deadline = held == kGaveDeadline;
        if (code == kGaveDeadline) {
#endif
            if (state[word] == 0 || (after_deadline && state[word + 1] != sequence)) {
                state[word] = code | where << 8 | slot << 16;
                state[word + 1] = sequence;
            }
            return;  // the run goes on: no stop flag
        }
        // Over a deadline's only: a refused record (the cause the host names) is kept
        if (state[word] == 0 || held == kGaveDeadline) {
            state[word] = code | where << 8 | slot << 16;
            state[word + 1] = sequence;
        }
        *l1(control + KM_CONTROL_STOP) = 1;
    }

    // Kernel `role`'s own live words, at its start: no wait, no command, none left.
    inline void clear_live(uint32_t control, uint32_t role) {
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        live[kLvWhere + role] = 0;
        live[kLvSequence + role] = 0;
        live[kLvSlot + role] = 0;
        live[kLvFinished + role] = 0;
    }

    // Whether the dispatcher gave up `sequence` in `slot` (its abort word holds it).
    inline bool given_up(uint32_t control, uint32_t slot, uint32_t sequence) {
        return (
            sequence != 0 &&
            l1(control + KM_CONTROL_ABORT)[slot % KM_RING_SLOTS] == sequence
        );
    }

    // A consumer's wait ended in `code`: with its command given up, the pages found may
    // be the next one's (its producer left first) and are not taken.
    inline uint32_t own_pages(
        uint32_t code, uint32_t control, uint32_t slot, uint32_t sequence
    ) {
#if KM_GUARD
        if (code == kGaveNone && given_up(control, slot, sequence)) {
            return kGaveDeadline;
        }
#endif
        static_cast<void>(control + slot + sequence);
        return code;
    }

    // Producer p's page counts (16 bits a buffer) at the end of its command number
    // `index`: two tables, by the count's parity (a producer runs one command ahead).
    inline volatile tt_l1_ptr uint16_t* ends(
        uint32_t control, uint32_t producer, uint32_t index
    ) {
        return (
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(
                l1(control + KM_CONTROL_LIVE) + kLvEnds +
                (producer * 2 + (index & 1)) * 16
            )
        );
    }

    // The role that fills buffer cb (published by the producers' timed waits), or
    // kRoles if none of them does.
    inline uint32_t producer_of(uint32_t control, uint32_t cb, uint32_t& producer) {
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        for (producer = 0; producer < kProducers; producer++) {
            if ((live[kLvProduces + producer] >> cb) & 1) {
                return (
                    producer == kProducerReader
                        ? kRoleReader
                        : producer == kProducerPack
                            ? kRolePack
                            : kRoleWriter
                );
            }
        }
        return kRoles;
    }

    // A command's end on kernel `role`, command number `index`: a producer's counts,
    // then the number of commands it has left; the command is no longer its own.
    template <typename Count>
    inline void end_command(
        uint32_t control,
        uint32_t role,
        uint32_t index,
        uint32_t produces,
        uint32_t producer,
        Count count
    ) {
        if (produces != 0) {
            volatile tt_l1_ptr uint16_t* table = ends(control, producer, index);
            for (uint32_t rest = produces; rest != 0; rest &= rest - 1) {
                const uint32_t cb = lowest_bit(rest);
                table[cb] = static_cast<uint16_t>(count(cb));
            }
        }
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        live[kLvFinished + role] = index;
        live[kLvSequence + role] = 0;
    }

#if KM_GUARD && defined(KM_PAGE_LINKS)
    // After a given-up command: `role`'s page lines in flight waited for (pages kept),
    // its port and put parities reset; else named lost and the tile stops.
    inline uint32_t settle_pages(
        uint32_t control, uint32_t role, uint32_t sequence, uint32_t limit
    ) {
        if (role != kRoleReader && role != kRoleWriter) {
            return kGaveNone;
        }
        const uint32_t cpu = role == kRoleWriter ? 1u : 0u;
        volatile tt_l1_ptr uint32_t* port = (
            l1(control + KM_CONTROL_PORT + (KM_PORT_PAGES + cpu) * KM_PORT_STRIDE)
        );
        const uint32_t mine = islands_at(control).own_words();
        const uint32_t block = mine + cpu * KM_OWN_CPU_BYTES;
        volatile tt_l1_ptr uint32_t* own = l1(block);
        volatile tt_l1_ptr uint32_t* puts = own + KM_OWN_PUTS / 4;  // km::put_pages'
        const uint32_t sent = KM_OWN_PUT_NUMBER / 4;
        const uint32_t confirmed = KM_OWN_PUT_CONFIRMED / 4;
        const uint32_t code = poll_live(
            control,
            role,
            kWhereClear,
            false,
            [&] {
                invalidate_l1_cache();
                return (
                    static_cast<int32_t>(port[KM_PORT_COUNT] - port[KM_PORT_FLIGHT]) >=
                        0 &&
                    (
                        mine == 0 ||
                        (static_cast<int32_t>(
                            puts[KM_PORT_COUNT] - puts[KM_PORT_FLIGHT]
                        ) >= 0 &&
                         own[sent] == KM_OWN_CONFIRMED(own[confirmed]) &&
                         own[sent + 1] == KM_OWN_CONFIRMED(own[confirmed + 1]))
                    )
                );
            },
            limit,
            0
        );
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        if (code != kGaveNone && live[kLvLost + cpu] != sequence && mine != 0) {
            const volatile tt_l1_ptr uint32_t* line = l1(block + KM_OWN_LINE);
            const uint32_t left = (
                port[KM_PORT_FLIGHT] - port[KM_PORT_COUNT] + puts[KM_PORT_FLIGHT] -
                puts[KM_PORT_COUNT]
            );
            live[kLvLost + cpu] = sequence;
            live[kLvLostAt + cpu] = line[KM_ASK_FIRST];
            const uint32_t bits = (
                (line[KM_ASK_HOLDER] & 0xFFu) << 7 | (left > 0x7Fu ? 0x7Fu : left)
            );
            live[kLvLostPages] = (
                (live[kLvLostPages] & ~(0xFFFFu << 16 * cpu)) | bits << 16 * cpu
            );
            port[KM_PORT_LOST_TENSOR] = line[KM_ASK_TENSOR];
        }
        port[KM_PORT_COUNT] = 0;
        port[KM_PORT_WANT] = 0;
        port[KM_PORT_FLIGHT] = 0;
        if (mine != 0) {  // a line never served is not waited for again
            puts[KM_PORT_COUNT] = 0;
            puts[KM_PORT_WANT] = 0;
            puts[KM_PORT_FLIGHT] = 0;
            own[confirmed] = own[sent];
            own[confirmed + 1] = own[sent + 1];
        }
        return code;
    }
#endif

    // After command `index` was given up, per buffer this consumer drains: the producer
    // ends it, then its pages are popped. kGaveNone, or why it gave up.
    template <typename Acked, typename Pop>
    inline uint32_t clear_buffers(
        uint32_t control,
        uint32_t role,
        uint32_t index,
        uint32_t consumes,
        uint32_t limit,
        Acked acked,
        Pop pop
    ) {
        volatile tt_l1_ptr uint32_t* live = l1(control + KM_CONTROL_LIVE);
        for (uint32_t cb = 0; cb < kClearBuffers; cb++) {
            uint32_t producer = 0;
            const uint32_t from = (
                (consumes >> cb) & 1 ? producer_of(control, cb, producer) : kRoles
            );
            if (from == kRoles) {
                continue;
            }
            const uint32_t code = poll_live(
                control,
                role,
                kWhereClear,
                false,
                [&] {
                    return static_cast<int32_t>(live[kLvFinished + from] - index) >= 0;
                },
                limit,
                0
            );
            if (code != kGaveNone) {
                return code;
            }
            const uint16_t left = (
                static_cast<uint16_t>(ends(control, producer, index)[cb] - acked(cb))
            );
            const LocalCBInterface& buffer = get_local_cb_interface(cb);
            if (left > buffer.fifo_size / buffer.fifo_page_size) {
                return kGaveBadItem;
            }
            for (uint32_t page = 0; page < left; page++) {
                pop(cb);
            }
        }
        return kGaveNone;
    }

    // The writer part's paths (service_writer.cpp) from writer level KM_WRITER_COLD up:
    // 1 the bound, 2 finish, 3 complete, 4 a chain record's marks.
    constexpr uint32_t kColdComplete = 1;
    constexpr uint32_t kColdFinish = 2;
    constexpr uint32_t kColdBound = 3;
    constexpr uint32_t kColdChainMark = 4;

}  // namespace km

#if !defined(COMPILE_FOR_TRISC)
namespace km {

    // Word 0 of slot `slot` of KM_CONTROL_OUT in the control block at `control`.
    inline volatile tt_l1_ptr uint32_t* out_slot(uint32_t control, uint32_t slot) {
        return l1(control + KM_CONTROL_OUT + 16 * slot);
    }

    // A small NoC write: Bytes from slot From of KM_CONTROL_OUT to slot `target_slot`
    // above the 16-byte aligned `base`, so both ends share their low four address bits.
    template <uint32_t From, uint32_t Bytes>
    inline void small_write(uint32_t control, uint64_t base, uint32_t target_slot) {
        static_assert(From < kOutSlots && Bytes > 0 && Bytes <= 16, "one slot");
        noc_async_write(
            control + KM_CONTROL_OUT + 16 * From, base + 16 * target_slot, Bytes
        );
    }

    // After an atomic that returns its old value into L1: the return address back at
    // the firmware's word, or a later semaphore inc's old value lands in that L1 too.
    inline void atomic_return_reset(uint32_t noc, uint32_t cmd_buf) {
        while (!noc_cmd_buf_ready(noc, cmd_buf)) {
            ;
        }
        const uint32_t id = NOC_CMD_BUF_READ_REG(noc, 0, NOC_NODE_ID);
        const uint64_t at = (
            NOC_XY_ADDR(
                id & NOC_NODE_ID_MASK,
                (id >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK,
                MEM_NOC_ATOMIC_RET_VAL_ADDR
            )
        );
        NOC_CMD_BUF_WRITE_REG(
            noc, cmd_buf, NOC_RET_ADDR_LO, static_cast<uint32_t>(at & 0xFFFFFFFFu)
        );
    }

#if KM_WRITER_COLD
    // A call of the part: the path, the kernel object, the command and two values.
    struct ColdCall {
        uint32_t path;
        void* object;
        const km_command_t* command;
        uint32_t a;
        uint32_t b;
    };

#if defined(COMPILE_FOR_NCRISC) && !defined(KM_OVERLAY_PART)
    // The part's entry in its writer slot, kept from the writer's start (cold_hold).
    inline uint32_t cold_entry = 0;

    // A path of the part, run from L1 (the reader loaded it and invalidated the cache).
    __attribute__((noinline)) inline uint32_t cold_call(
        uint32_t path, void* object, const km_command_t* command, uint32_t a, uint32_t b
    ) {
        const ColdCall call = {path, object, command, a, b};
        return (
            reinterpret_cast<uint32_t (*)(void*, const void*)>(cold_entry)(
                object, &call
            )
        );
    }
#endif
#endif

    // A command's block as read into L1: its words and its bytes (0: none).
    struct Block {
        const volatile tt_l1_ptr uint32_t* words;
        uint32_t bytes;
    };

    // A data-movement kernel's view of the control block and of its start-up arguments,
    // and of the command it runs (its role's live words, its buffers for a clear).
    class Core {
    public:
        explicit Core(uint32_t role) : role_(role) {
            uint32_t* words = &args_.control;
            for (uint32_t index = 0; index < kArgs; index++) {
                words[index] = get_arg_val<uint32_t>(index);
            }
            args_.tag &= 0xFFFFu;
            if (args_.depth == 0 || args_.depth > KM_RING_DEPTH_MAX) {
                args_.depth = KM_RING_DEPTH_MAX;  // past it: the reader refuses (start)
            }
            invalidate_l1_cache();
            rank_offset_ = islands_at(args_.control).offset();
        }

        const Args& args() const {
            return args_;
        }

        // This core's flat rank: its island's first rank plus its index (args().me)
        // less the island's base.
        uint32_t me() const {
            return rank_offset_ + args_.me;
        }

        // This core's name in `command`'s group (km::name_in): its rank in the group
        // is this less the group's first, in a group of link cores too.
        uint32_t name(const km_command_t& command) const {
            return name_in(islands_at(args_.control), args_.me, command);
        }

        // The core index of flat rank `rank` on this island (for the core table).
        uint32_t core_of(uint32_t rank) const {
            return rank - rank_offset_;
        }

        // The program's argument `index` (after the start-up arguments; a program's
        // part in a run of several: after the earlier programs', KM_PROGRAM_ARGS_AT).
        uint32_t arg(uint32_t index) const {
#if defined(KM_ARGS_L1)  // an added class's: its row in L1, where its load put it
            const uint32_t row = *l1(args_.control + KM_ARGS_L1);
#if defined(COMPILE_FOR_NCRISC)
            return l1(row)[KM_ARGS_WRITER + index];
#else
            return l1(row)[index];
#endif
#else
            return get_arg_val<uint32_t>(kArgs + KM_PROGRAM_ARGS_AT + index);
#endif
        }

        volatile tt_l1_ptr uint32_t* control(uint32_t offset) const {
            return l1(args_.control + offset);
        }

        volatile tt_l1_ptr uint32_t* state() const {
            return control(KM_CONTROL_STATE);
        }

        // Nonzero stop flag; the caller has invalidated the L1 cache.
        bool stop() const {
            return *control(KM_CONTROL_STOP) != 0;
        }

        // NoC address of `address` on core `index` of the core table.
        uint64_t core_noc(uint32_t index, uint32_t address) const {
            const uint32_t coordinates = (
                core_entry(control(KM_CONTROL_CORES), index, args_.control, role_)
            );
            return get_noc_addr(coordinates & 0xFFFFu, coordinates >> 16, address);
        }

        uint64_t disp_noc(uint32_t address) const {
            return (
                get_noc_addr(
                    args_.dispatcher_coordinates & 0xFFFFu,
                    args_.dispatcher_coordinates >> 16,
                    address
                )
            );
        }

        uint32_t role() const {
            return role_;
        }

        // poll_stop on this tile's stop flag and on the abort word of the command this
        // kernel runs; poll_at also shows the runtime wait `where` in the live words.
        template <typename Ready>
        uint32_t poll(Ready ready, uint32_t limit, uint32_t grace = 0) const {
            return poll_live(args_.control, role_, 0, true, ready, limit, grace);
        }

        template <typename Ready>
        uint32_t poll_at(
            uint32_t where, Ready ready, uint32_t limit, uint32_t grace = 0
        ) const {
            return poll_live(args_.control, role_, where, true, ready, limit, grace);
        }

        // poll_at that records: on any code but none, the give-up (this kernel's word,
        // `where`, the command's slot), the caller's line in kLvLine, the stop. False.
        template <typename Ready>
        bool wait(
            Ready ready, uint32_t where = kWhereData, uint32_t line = __builtin_LINE()
        ) const {
            const uint32_t code = poll_at(where, ready, args_.wait_limit);
            return code == kGaveNone || gave_up_at(code, where, line);
        }

        // A give-up of this kernel at the caller's `line` (kLvLine; a stop keeps the
        // line of compute's give-up, the stop's cause): false.
        bool gave_up_at(uint32_t code, uint32_t where, uint32_t line) const {
            volatile tt_l1_ptr uint32_t* live = control(KM_CONTROL_LIVE);
            const uint32_t kept = live[kLvLine];
            if (code != kGaveStop || kept >> 31 || (kept >> 16) < kRoleUnpack) {
                live[kLvLine] = role_ << 16 | (line & 0xFFFFu);
            }
            gave_up(
                role_ == kRoleWriter ? kStWriter : kStReader,
                code,
                where,
                running_slot(),
                running_sequence()
            );
            return false;
        }

        // poll_at on the stop flag alone: a wait the dispatcher's abort does not end.
        template <typename Ready>
        uint32_t poll_stop_at(uint32_t where, Ready ready, uint32_t limit) const {
            return poll_live(args_.control, role_, where, false, ready, limit, 0);
        }

        // The command this kernel runs (its slot and sequence in the live words).
        void begin(const km_command_t& command) const {
            KM_GUARDED(({
                control(KM_CONTROL_LIVE)[kLvSlot + role_] = slot(command);
                control(KM_CONTROL_LIVE)[kLvSequence + role_] = command.sequence;
            }));
#if KM_GUARD && !defined(KM_OVERLAY_PART)
            bounds_command();
#endif
            static_cast<void>(command);
        }

        uint32_t running_slot() const {
            return control(KM_CONTROL_LIVE)[kLvSlot + role_];
        }

        uint32_t running_sequence() const {
            return control(KM_CONTROL_LIVE)[kLvSequence + role_];
        }

        // Whether the dispatcher gave the command up (its deadline passed).
        bool given_up(const km_command_t& command) const {
#if KM_GUARD
            invalidate_l1_cache();
            return km::given_up(args_.control, slot(command), command.sequence);
#else
            static_cast<void>(command);  // never: nothing reads the abort word
            return false;
#endif
        }

#if !KM_GUARD
        bool noc_flushed(uint32_t what) const {
            if constexpr (noc_mode == DM_DYNAMIC_NOC) {
                return (
                    what == kFlushReads
                        ? ncrisc_dynamic_noc_reads_flushed(noc_index)
                        : what == kFlushSent
                            ? ncrisc_dynamic_noc_nonposted_writes_sent(noc_index)
                            : what == kFlushAtomics
                                ? ncrisc_dynamic_noc_nonposted_atomics_flushed(
                                    noc_index
                                )
                                : ncrisc_dynamic_noc_nonposted_writes_flushed(noc_index)
                );
            } else {
                return (
                    what == kFlushReads
                        ? ncrisc_noc_reads_flushed(noc_index)
                        : what == kFlushSent
                            ? ncrisc_noc_nonposted_writes_sent(noc_index)
                            : what == kFlushAtomics
                                ? ncrisc_noc_nonposted_atomics_flushed(noc_index)
                                : ncrisc_noc_nonposted_writes_flushed(noc_index)
                );
            }
        }
#endif

        // Timed NoC barrier of this kernel (kFlush*), polled with the stop flag; a stop
        // gives it one more wait limit. False: gave up in kWhereNocFlush (recorded).
        bool flushed(uint32_t what, uint32_t word) const {
#if !KM_GUARD
            // a plain barrier: no limit, no clock, no live words
            static_cast<void>(word);
            while (!noc_flushed(what)) {
                ;
            }
            invalidate_l1_cache();
            return true;
#else
            const uint32_t code = poll_live(
                args_.control,
                role_,
                kWhereNocFlush,
                false,
                [&] {
                    if constexpr (noc_mode == DM_DYNAMIC_NOC) {
                        return (
                            what == kFlushReads
                                ? ncrisc_dynamic_noc_reads_flushed(noc_index)
                                : what == kFlushSent
                                    ? ncrisc_dynamic_noc_nonposted_writes_sent(
                                        noc_index
                                    )
                                    : what == kFlushAtomics
                                        ? ncrisc_dynamic_noc_nonposted_atomics_flushed(
                                            noc_index
                                        )
                                        : ncrisc_dynamic_noc_nonposted_writes_flushed(
                                            noc_index
                                        )
                        );
                    } else {
                        return (
                            what == kFlushReads
                                ? ncrisc_noc_reads_flushed(noc_index)
                                : what == kFlushSent
                                    ? ncrisc_noc_nonposted_writes_sent(noc_index)
                                    : what == kFlushAtomics
                                        ? ncrisc_noc_nonposted_atomics_flushed(
                                            noc_index
                                        )
                                        : ncrisc_noc_nonposted_writes_flushed(noc_index)
                        );
                    }
                },
                args_.wait_limit,
                args_.wait_limit
            );
            if (code != kGaveNone) {
                gave_up(word, code, kWhereNocFlush, running_slot(), running_sequence());
                return false;
            }
            invalidate_l1_cache();
            return true;
#endif
        }

        // A buffer this kernel fills (a producer: the reader) or drains (a consumer)
        // through the timed waits: what a clear after a give-up looks at.
        void produce(uint32_t cb) const {
            KM_GUARDED(({
                if (cb < kClearBuffers && !((produces_ >> cb) & 1)) {
                    produces_ |= 1u << cb;
                    control(KM_CONTROL_LIVE)[kLvProduces + producer()] = produces_;
                }
            }));
            static_cast<void>(cb);
        }

        // This kernel's producer number: the reader's, or the writer's (a broadcast).
        uint32_t producer() const {
            return role_ == kRoleWriter ? kProducerWriter : kProducerReader;
        }

        void consume(uint32_t cb) const {
            consumes_ |= cb < kClearBuffers ? 1u << cb : 0;
        }

        // A change of pages at shared indices (km_shared_indices.hpp) or of program:
        // the buffers of `mask` set up anew, filled and drained by no one yet.
        void forget(uint32_t mask) const {
            consumes_ &= ~mask;
            if ((produces_ & mask) != 0) {
                produces_ &= ~mask;
                KM_GUARDED(
                    (control(KM_CONTROL_LIVE)[kLvProduces + producer()] = produces_)
                );
            }
        }

        // The command's end: the producer's counts, the commands left; after a give-up,
        // the buffers cleared and rewound. False: the clear gave up (the tile stops).
        bool finish(const km_command_t& command, uint32_t word) {
#if KM_WRITER_COLD >= 2 && defined(COMPILE_FOR_NCRISC) && !defined(KM_OVERLAY_PART)
            return cold_call(kColdFinish, this, &command, word, 0) != 0;
#endif
            index_++;
#if !KM_GUARD
            static_cast<void>(command);  // no end bookkeeping, no give-up check
            static_cast<void>(word);
            return true;
#else
            end_command(
                args_.control, role_, index_, produces_, producer(), [](uint32_t cb) {
                    return *get_cb_tiles_received_ptr(cb);
                }
            );
            if (!given_up(command)) {
                return true;
            }
#if defined(KM_PAGE_LINKS)  // a build that can ask or put across
            const uint32_t settled = (
                settle_pages(args_.control, role_, command.sequence, args_.wait_limit)
            );
            if (settled != kGaveNone) {  // its buffer is not reused under a late read
                gave_up(
                    word,
                    settled == kGaveStop ? kGaveStop : kGaveLimit,
                    kWhereClear,
                    slot(command),
                    command.sequence
                );
                return false;
            }
#endif
            if (consumes_ == 0) {
                return true;
            }
            const uint32_t code = clear_buffers(
                args_.control,
                role_,
                index_,
                consumes_,
                args_.wait_limit,
                [](uint32_t cb) {
                    return static_cast<uint16_t>(*get_cb_tiles_acked_ptr(cb));
                },
                [](uint32_t cb) {
                    cb_pop_front(cb, 1);
                }
            );
            if (code != kGaveNone) {
                gave_up(word, code, kWhereClear, slot(command), command.sequence);
                return false;
            }
            return true;
#endif
        }

        // The command's block in copy area `area` (0 reader, 1 writer), read once per
        // command; 0 bytes for none, one over KM_BLOCK_BYTES, a bad address or bank.
        Block block_in(const km_command_t& command, uint32_t area) const {
            if (!names_block(command)) {
                return {nullptr, 0};
            }
            volatile tt_l1_ptr uint32_t* line = block_area(area);
            if (line[0] != command.sequence) {
                if (asked_ != command.sequence) {
                    ask_block(command, area);
                }
                if (!block_landed(area)) {
                    return {nullptr, 0};
                }
            }
            return {line + 16, command.a8 & KM_BLOCK_BYTES_MASK};
        }

        // The block asked for and not waited for: block_in or block_landed does.
        void ask_block(const km_command_t& command, uint32_t area) const {
            const uint32_t field = command.a8 >> KM_BLOCK_BANK_SHIFT;
            const uint32_t bank = field != 0 ? field - 1 : args_.me % KM_BLOCK_BANKS;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, command.a7),
                reinterpret_cast<uint32_t>(block_area(area) + 16),
                ((command.a8 & KM_BLOCK_BYTES_MASK) + 63) / 64 * 64
            );
            asked_ = command.sequence;
        }

        // The block asked for last is in its area: before that, another read into it
        // could land first and be overwritten. False: gave up (recorded).
        bool block_landed(uint32_t area) const {
            if (asked_ == 0) {
                return true;
            }
            if (!flushed(kFlushReads, area == 0 ? kStReader : kStWriter)) {
                return false;
            }
            block_area(area)[0] = asked_;
            asked_ = 0;
            return true;
        }

        // Whether a7 and a8 can be read as a block's: its size, address and bank.
        static bool names_block(const km_command_t& command) {
            const uint32_t bytes = command.a8 & KM_BLOCK_BYTES_MASK;
            return (
                bytes != 0 && bytes <= KM_BLOCK_BYTES && command.a7 % 64 == 0 &&
                command.a8 >> KM_BLOCK_BANK_SHIFT <= KM_BLOCK_BANKS
            );
        }

        // command_gave_up for this tile (kStReader or kStWriter).
        void gave_up(
            uint32_t word,
            uint32_t code,
            uint32_t where,
            uint32_t slot,
            uint32_t sequence
        ) const {
            command_gave_up(args_.control, word, code, where, slot, sequence);
        }

    private:
        // Copy area `area`: a line, word 0 the sequence read in, then the block.
        volatile tt_l1_ptr uint32_t* block_area(uint32_t area) const {
            return control(KM_CONTROL_BLOCK + area * KM_BLOCK_AREA_BYTES);
        }

        Args args_;
        uint32_t rank_offset_;  // rank of core 0: the island's first rank less its base
        uint32_t role_;
        uint32_t index_ = 0;             // commands this kernel took (EXIT aside)
        mutable uint32_t produces_ = 0;  // bit cb: filled through a timed wait
        mutable uint32_t consumes_ = 0;  // bit cb: drained through a timed wait
        mutable uint32_t asked_ = 0;     // the command whose block is under way, or 0
    };

}  // namespace km
#endif
