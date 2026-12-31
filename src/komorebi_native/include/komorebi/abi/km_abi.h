/* Komorebi ABI: the definitions shared by the Tensix kernels, the X280 dispatcher
   and the host. Plain C, usable from C and C++. */
#ifndef KOMOREBI_ABI_KM_ABI_H
#define KOMOREBI_ABI_KM_ABI_H

#include <stdint.h>

#if defined(__cplusplus)
#define KM_STATIC_ASSERT(c, msg) static_assert(c, msg)
#else
#define KM_STATIC_ASSERT(c, msg) _Static_assert(c, msg)
#endif

/* Command slots of every core's ring, 64 bytes each: the most commands in flight. The
   ring is the last part of the control block. */
#define KM_RING_SLOTS 64u
#define KM_CORES_MAX 128u
#define KM_HANDLER_NOP 0u
#define KM_HANDLER_EXIT 255u /* every core leaves its kernels */
#define KM_HANDLER_PING 254u /* host -> dispatcher only: answer with an event */
#define KM_HANDLER_STOP 253u /* host -> dispatcher only: stop the grid and finish */
/* host -> dispatcher only: a0 = microseconds for later commands */
#define KM_HANDLER_DEADLINE 252u
#define KM_HANDLER_USER_MAX 239u /* handlers 1..239 belong to the program */
/* host -> dispatcher only: a0 = offset of a stream upload, a1 = its bytes */
#define KM_HANDLER_RUN 251u
/* host -> dispatcher only: a0 = request id of the stream to cancel */
#define KM_HANDLER_CANCEL 250u
/* host only: the group's cores hold the program in header bits 24 to 31 from now on;
 * a0 = the DRAM address of its record (its table entries and buffers) */
#define KM_HANDLER_LOAD 240u
/* its a1 in an ordered run: every core has left what is before the load's own core's
 * last command, so neither the dispatcher nor the cores wait for others */
#define KM_LOAD_AT_ONCE 1u
/* host only, served by the runtime's service overlay: the group's cores push slices of
 * DRAM pages into the session's region of the host channel, or pull them into DRAM */
#define KM_HANDLER_PUSH 241u
#define KM_HANDLER_PULL 242u
/* Handlers 241 to 248 are the runtime's: the reader's service overlay serves them, and
 * no writer or compute kernel runs a body for one (one range check in each loop). */
#define KM_HANDLER_SERVED_FIRST 241u
#define KM_HANDLER_SERVED_LAST 248u
/* A transfer's words a0 to a9: the tensor (bank address, aligned page bytes, first
 * page, pages), the channel (offsets of the data and of the word slots, the region): */
#define KM_TRANSFER_ADDRESS 0u
#define KM_TRANSFER_PAGE 1u
#define KM_TRANSFER_FIRST 2u
#define KM_TRANSFER_PAGES 3u
#define KM_TRANSFER_OFFSET 4u
#define KM_TRANSFER_WORDS 5u
#define KM_TRANSFER_REGION 6u
#define KM_TRANSFER_NONCE 7u
#define KM_TRANSFER_BUFFER 8u /* L1: two chunks, then the word slot */
#define KM_TRANSFER_CHUNK 9u  /* bytes, whole pages */
/* A chunk of KM_TRANSFER_L1: a tensor in L1, one page a rank at `address` in that
 * rank's own L1, moved as one write or read; the word slot at `buffer` */
#define KM_TRANSFER_L1 0u
/* a rank's slot: its sequence word (nonce, bytes, rank, the mark ^ nonce), then the
 * wall clock at its start and after its data, written once its data is done */
#define KM_TRANSFER_WORD_BYTES 64u
#define KM_TRANSFER_MARK 0x50555348u
#define KM_CHANNEL_BYTES 0x40000000u /* the host channel: no offset reaches past it */
/* each of a run's two L1 chunks on every core */
#define KM_TRANSFER_CHUNK_BYTES 16384u
/* host or a work cluster's thread, served by the service overlay: the group's cores
 * copy their slices of DRAM pages through L1 into other DRAM pages (km_copy.h) */
#define KM_HANDLER_COPY 245u
/* host, served by the service overlay: each core of the group writes the table entry
 * of an overlay added to the live run (run.add) in its own overlay area */
#define KM_HANDLER_ENTRY 246u
#define KM_ENTRY_NUMBER 0u /* the overlay's number | KM_ENTRY_HANDLER */
/* the handler of that number is the overlay's parts */
#define KM_ENTRY_HANDLER 0x100u
#define KM_ENTRY_MESSAGE 0x200u /* the dynamic handler of that number is its part */
#define KM_ENTRY_TABLE 0x400u   /* a tensor's table row: a1 its word, a2 the row */
/* clear_collectives on each rank (km::quiet_rank): a1 the form; READ: a2's page r takes
   both CPUs' put words (64 B each, KM_OWN_PUT_SENT); SETTLE: ports reset */
#define KM_ENTRY_QUIET 0x800u
#define KM_QUIET_FORM 1u
#define KM_QUIET_TO 2u
#define KM_QUIET_READ 0u
#define KM_QUIET_SETTLE 1u
#define KM_QUIET_RANK_PAGE 128u
#define KM_ENTRY_ADDRESS 1u /* a1 to a5: each part's DRAM address in every bank */
#define KM_ENTRY_BYTES 6u   /* a6 to a8: each part's bytes / 64, two parts a word */
/* host, served by the service overlay: every rank calls km::all_gather, all_reduce,
 * broadcast_from or reduce_to (km_ask.hpp) on pages of a copy tensor, these words */
#define KM_HANDLER_GATHER 243u
#define KM_HANDLER_REDUCE 244u
#define KM_COLL_TENSOR 0u  /* its reference word */
#define KM_COLL_FIRST 1u   /* first page */
#define KM_COLL_PAGES 2u   /* pages */
#define KM_COLL_SCRATCH 3u /* reduce: a copy of 2 x pages pages, the same page size */
#define KM_COLL_SUM 4u     /* reduce: km::Sum, 0 int32, 1 float32, 2 bfloat16 */
#define KM_COLL_BUFFER 5u  /* reduce: L1 of every rank for the folds */
#define KM_COLL_ROOM 6u    /* reduce: its bytes, two pages or more */
/* the root island + 1: GATHER a broadcast from it (km::broadcast_from), REDUCE a reduce
   into it (km::reduce_to); 0: every island's share (km::all_gather, km::all_reduce) */
#define KM_COLL_ROOT 7u
#define KM_COLL_GIVEN 0x80000000u /* in the root word: a user's tree, words 8 and 9 */
#define KM_COLL_TREE 8u           /* km::tree(low, high): its two words */
/* served on link cores (km_pages.hpp): host: each CPU sends its pages share over its
 * link, or the reader waits a count; dispatcher: link 0 sends a staged packet */
#define KM_HANDLER_PAGES 248u
#define KM_PAGES_FROM 0u  /* send: the source's bank address (interleaved DRAM) */
#define KM_PAGES_PAGE 1u  /* send: aligned page bytes, at most the island's packet */
#define KM_PAGES_FIRST 2u /* send: first page */
/* send: pages of all CPUs; range: pages a rank; wait: the count waited for */
#define KM_PAGES_PAGES 3u
#define KM_PAGES_TO 4u /* send: the target's bank address, or L1 of its first page */
/* open: byte k the side link's channel of link core k (KM_PAGES_NO_LINK: none): a
 * second link toward the neighbour that the core's writer sends bulk pages on */
#define KM_PAGES_SIDES 4u
/* send: x | y << 8 of the target core (KM_PAGES_DRAM: DRAM), range: the first rank's
   far core, chunk / 64 << 16: the L1 bytes of a CPU */
#define KM_PAGES_TO_CORE 5u
/* L1 address of the count (wait: here; open: far hello; range: on each rank) */
#define KM_PAGES_COUNT 6u
/* x | y << 8 of the counted core (open: the far link core; range: the ranks), hops
   << 16, mode << 24 */
#define KM_PAGES_COUNTER 7u
/* byte k: Ethernet channel of link k; CPU c of link core r sends on link 2r + c.
   Link 0 carries the lines (LINE); pages go on links 1 on, on link 0 when alone. */
#define KM_PAGES_LINKS 8u
/* send: L1 of CPU c at buffer + c * chunk (bits 0..23), the push's shape << 24 */
#define KM_PAGES_BUFFER 9u
/* a send's push shape (0: the loop's; others measure): pages a read 4 ** bits 0..1,
 * slots 15 << bits 2..3 - 1, bit 4 no read, 5 no L1 wait, 6 link 0's CPU shares */
#define KM_PAGES_SHAPE_SHIFT 24u
#define KM_PAGES_SHAPE_NO_READ 0x10u
#define KM_PAGES_SHAPE_NO_WAIT 0x20u
#define KM_PAGES_SHAPE_LINK0 0x40u
#define KM_PAGES_SHAPE_MEASURE 0x3Fu /* the bits that measure the loop */
#define KM_PAGES_DRAM 0xFFFFu /* page p into page p of the tensor at KM_PAGES_TO */
/* a page CPU's DRAM side in bank b's range (page i at address + i * page): b | this */
#define KM_PAGES_BANK 0xFF00u
#define KM_PAGES_NO_LINK 0xFFu
#define KM_PAGES_SEND 0u
#define KM_PAGES_WAIT 1u
/* each CPU opens its connection, held until its kernel ends, and says hello to the far
 * link core's same CPU: port KM_PAGES_HELLO_PORT + c of both, 1 up, 2 both up */
#define KM_PAGES_OPEN 2u
#define KM_PAGES_HELLO_PORT 5u
/* dispatcher -> link core 0 of its island: CPU 0 (link 0) sends the packet staged in
 * the link area, then its count line, into the other island's dispatcher */
#define KM_PAGES_LINE 3u
/* pages a rank for each of ranks r (far cores from KM_PAGES_TO_CORE): pages first + r *
 * pages on into L1 KM_PAGES_TO of core r, counted at KM_PAGES_COUNT */
#define KM_PAGES_RANGE 4u
/* link 0's CPU of link core 0 serves the messages of the RUN whose group word is a0
 * across its link until that RUN ends (km_link.hpp) */
#define KM_PAGES_MESSAGES 5u
/* each CPU of the link cores named: its row of what crossed (KM_LINK_CROSS) into page
 * 2 k + c of the DRAM tensor at KM_PAGES_TO (k its link core, c the CPU) */
#define KM_PAGES_COUNTS 6u
/* as COUNTS, each CPU's row of the words that count lines (run.clear_collectives,
 * KM_QUIET_*): page 2 k + c of KM_QUIET_ROW_BYTES or more */
#define KM_PAGES_QUIET 7u
/* the largest packet payload the routers take (Blackhole): the bound of an island's
 * packet word (KM_ISLAND_PACKET) */
#define KM_PACKET_LARGEST 15232u
/* LINE's words: a0 stage, a1 packet number, a2 far tile x | y << 16, a3 far packet
 * address, a4 count line's, a5 link area, a6 its island; a7 as above */
#define KM_LINE_STAGE 0u
#define KM_LINE_NUMBER 1u
#define KM_LINE_TILE 2u
#define KM_LINE_PACKET 3u
#define KM_LINE_COUNT 4u
#define KM_LINE_AREA 5u
#define KM_LINE_ISLAND 6u
/* The link area, in link core 0's L1 (a run over islands; offsets): two packet headers,
 * the stages (a command line and a crossing line each), then the count line */
#define KM_LINK_HEADERS 0x40u /* 64 bytes each: the packet's, the count line's */
#define KM_LINK_STAGE 0x100u
#define KM_LINK_STAGES 4u
#define KM_LINK_PACKET_BYTES 128u
#define KM_LINK_STAGE_BYTES 192u
/* Then asks for pages another island holds (km_ask.hpp): counts and answers on link
 * core 0, a page CPU's answers, the lines, the far asks */
#define KM_PAGE_CPUS 4u
/* a link core's own L1 (KM_LINK_QUEUE): the put queue, then with KM_LINK_CHUNK two
 * chunks; Blackhole's index (of 64), another chip's KM_LINK_QUEUE_CB (chips link_cb) */
#define KM_LINK_CB 33u
/* The put queue, on link core 0 (KM_LINK_CB, at KM_PUT_QUEUE): up to KM_QUEUE_LINES
 * unconfirmed put lines, the far lines as they arrive, pages landed per owner */
#define KM_QUEUE_LINES (4u * KM_CORES_MAX) /* a core's two CPUs, two lines each */
#define KM_QUEUE_WORDS 0u
#define KM_QUEUE_PENDING_COUNT 0u /* a word of KM_QUEUE_WORDS */
#define KM_QUEUE_LAST 1u          /* a word: the number of the last arrival taken */
#define KM_QUEUE_PUTS 0x40u
#define KM_QUEUE_ARRIVALS (KM_QUEUE_PUTS + KM_QUEUE_LINES * 64u)
#define KM_QUEUE_ARRIVED (KM_QUEUE_ARRIVALS + KM_QUEUE_LINES * 64u)
#define KM_QUEUE_PENDING (KM_QUEUE_ARRIVED + KM_QUEUE_LINES * 4u)
#define KM_QUEUE_ENTRY 32u
#define KM_QUEUE_E_OWNER 0u
#define KM_QUEUE_E_PAGES 1u
#define KM_QUEUE_E_CORE 2u   /* the asker, x | y << 16 */
#define KM_QUEUE_E_COUNT 3u  /* its port count's L1 address */
#define KM_QUEUE_E_NUMBER 4u /* the line's number word */
#define KM_QUEUE_E_KEEPER 5u /* a gather's keeper (KM_ASK_KEEPER), 0: none */
/* An L1 write's or an add's (km_far_serve.hpp): op | form << 4 | port + 1 << 8 | the
 * rank's core << 16, 0: none; its value (an add's, an inline write's word) */
#define KM_QUEUE_E_FAR 6u
#define KM_QUEUE_E_VALUE 7u
#define KM_QUEUE_BYTES (KM_QUEUE_PENDING + KM_QUEUE_LINES * KM_QUEUE_ENTRY)
/* Then puts to islands past the next (KM_FAR_PUTS), n islands: sent to d, d's taken
 * (its credit), taken from s, pages landed of s's line i, s's lines */
#define KM_FAR_LINES 8u
#define KM_FAR_SENT(n) 0u
#define KM_FAR_CREDIT(n) (4u * (n))
#define KM_FAR_TAKEN(n) (8u * (n))
#define KM_FAR_COUNT(n) (12u * (n))
#define KM_FAR_LINE(n) (((12u + 4u * KM_FAR_LINES) * (n) + 63u) / 64u * 64u)
#define KM_FAR_BYTES(n) (KM_FAR_LINE(n) + 64u * KM_FAR_LINES * (n))
/* Then deliveries (KM_DELIVER, km_deliver.hpp), n islands, s slots of b bytes each:
 * sent to d, d's taken, taken from s, slot i's pieces, a scratch, lines, the slots */
#define KM_DELIVER_SENT(n) 0u
#define KM_DELIVER_CREDIT(n) (4u * (n))
#define KM_DELIVER_TAKEN(n) (8u * (n))
#define KM_DELIVER_COUNT(n) (12u * (n))
#define KM_DELIVER_SCRATCH(n, s) (((12u + 4u * (s)) * (n) + 63u) / 64u * 64u)
#define KM_DELIVER_LINE(n, s) (KM_DELIVER_SCRATCH(n, s) + 64u)
#define KM_DELIVER_DATA(n, s) (KM_DELIVER_LINE(n, s) + 64u * (s) * (n))
#define KM_DELIVER_BYTES(n, s, b) (KM_DELIVER_DATA(n, s) + (b) * (s) * (n))
/* Then island 0's X280 ranks' rings (KM_X280_FAR, KM_X280_RINGS_BYTES below) */
#define KM_ASK_TAIL (KM_LINK_STAGE + KM_LINK_STAGES * KM_LINK_STAGE_BYTES)
#define KM_ASK_TAKEN (KM_ASK_TAIL + 0x10u)
#define KM_ASK_SERVED (KM_ASK_TAIL + 0x20u)   /* + 4 j: page CPU j's */
#define KM_ASK_ANSWERED (KM_ASK_TAIL + 0x30u) /* + 4 cpu: the core's CPU's */
#define KM_ASK_BAD (KM_ASK_TAIL + 0x38u)
#define KM_ASK_OWN (KM_ASK_TAIL + 0x40u)
#define KM_ASK_RETURNED (KM_ASK_OWN + 0x40u)
#define KM_ASK_READ (KM_ASK_OWN + 0x50u)
#define KM_ASK_HEADERS (KM_ASK_OWN + 0x80u)
#define KM_ASK_LINES (KM_ASK_HEADERS + 0x80u)
#define KM_ASK_SLOTS 32u
#define KM_ASK_INBOX (KM_ASK_LINES + KM_ASK_SLOTS * 64u)
/* A line of the link service's one queue (64 bytes; words 0 and 15 its number): bank
 * address, page bytes, first page, pages, asker's tile, L1 and port, islands, kind */
#define KM_ASK_NUMBER 0u
#define KM_ASK_TENSOR 1u
#define KM_ASK_PAGE 2u
#define KM_ASK_FIRST 3u
#define KM_ASK_PAGES 4u
#define KM_ASK_CORE 5u
#define KM_ASK_TO 6u
#define KM_ASK_COUNT 7u
#define KM_ASK_HOLDER 8u /* the destination island */
#define KM_ASK_FROM 9u
#define KM_ASK_DRAM 10u
#define KM_ASK_DRAM_FIRST 11u
#define KM_ASK_RING 12u /* the kind: op << KM_ASK_OP_SHIFT | form (KM_ASK_FORM) */
#define KM_ASK_OP_SHIFT 8u
/* plain 0, into the rings 1, bytes of a page 2, a batch 3 */
#define KM_ASK_FORM 0xFFu
#define KM_ASK_OP_WRITE 3u /* op 3: pages or bytes into the holder's DRAM */
#define KM_ASK_OP_READ 4u  /* op 4: pages or bytes of the holder's into the asker */
/* op 1: an L1 write (km::write_l1); word 1 the target rank, 2 and 4 as a put's, 6 its
 * L1 address, 7 the asker's count (KM_OWN_FAR), 8 the rank's island */
#define KM_ASK_OP_L1 1u
/* op 2: an add to a word (km::add_word); word 1 the target rank, 2 the value, 4 0 (no
 * piece), 6 the word's L1 address, 8 the rank's island */
#define KM_ASK_OP_ADD 2u
/* op 5: a delivery of a dynamic run's bin (km_deliver.hpp: its words); 1 the rank, 2
 * message bytes, 4 messages | body bytes << 8, 6 body, 8 island, 11 bin, 14 run id */
#define KM_ASK_OP_DELIVER 5u
/* An L1 write's words (km_far.hpp): word 2 the piece bytes, 4 the pieces, 11 the
 * asker's L1, 14 the port + 1 (0: none); form KM_ASK_INLINE: word 2 the word itself */
#define KM_ASK_SOURCE 11u
#define KM_ASK_PORT 14u
#define KM_ASK_INLINE 4u
#define KM_ASK_OWNER 13u /* a put: (core * 2 + its CPU) * 2 + parity, the asker's */
#define KM_ASK_END 15u
/* A batch line (km::put_bytes): its batch, page KM_ASK_FIRST of the landing, follows
 * in the rings; the far lead page CPU writes its records, then confirms (no page) */
#define KM_ASK_RING_BATCH 3u
/* Then what crossed, a row a CPU of the core, counted only on a link core by that CPU:
 * messages, command lines, asks, pages, a reserved word, bytes (low, high) it sent */
#define KM_LINK_CROSS (KM_ASK_INBOX + KM_ASK_SLOTS * 64u)
#define KM_CROSS_ROW 32u
#define KM_CROSS_MESSAGES 0u
#define KM_CROSS_LINES 1u
#define KM_CROSS_ASKS 2u
#define KM_CROSS_PAGES 3u
#define KM_CROSS_PARTS 4u /* reserved: nothing counts it */
#define KM_CROSS_BYTES 5u /* the low word; the high word after it */
#define KM_CROSS_PUTS 7u  /* put lines and their confirmations */
/* A get line of part of a page (km::read_bytes): KM_ASK_RING KM_ASK_GET_BYTES, 1 page
 * (it counts 1), KM_ASK_GET_SPAN offset | bytes << 16, the bytes into KM_ASK_TO. */
#define KM_ASK_GET_BYTES 2u
#define KM_ASK_GET_SPAN 14u
/* A put line from DRAM may name keepers (word 14, km::keeper): once its pages are all
 * written, keeper k counts share k at its port (16 bits; from KM_PORT_SLOTS: counts) */
#define KM_ASK_KEEPER 14u
/* word 14 of a far line spoiled before it left (an empty write): confirmed refused */
#define KM_ASK_REFUSED 0xFFFFFFFFu
/* added to a get line's port count when its holder refuses it (no page counts this) */
#define KM_PORT_REFUSED (1u << 28)
#define KM_KEEPER_RANKS_SHIFT 8u
#define KM_KEEPER_PORT_SHIFT 16u
/* Then a core's puts into another island's DRAM (km::write_pages), as the asks: link
 * core 0's counts and each ring's address, each CPU's ring words, the put lines */
#define KM_PUT_TAIL (KM_LINK_CROSS + 2u * KM_CROSS_ROW)
#define KM_PUT_TAKEN (KM_PUT_TAIL + 0x10u) /* + 4 j: page CPU j's */
#define KM_PUT_DONE (KM_PUT_TAIL + 0x20u)  /* the lead's put lines sent across */
#define KM_PUT_CONFIRMED (KM_PUT_TAIL + 0x24u)
#define KM_PUT_BAD (KM_PUT_TAIL + 0x28u)
#define KM_PUT_CPUS (KM_PUT_TAIL + 0x2Cu) /* read with the counts taken: 32 bytes */
#define KM_PUT_RING (KM_PUT_TAIL + 0x30u) /* + 4 j: page CPU j's ring */
#define KM_PUT_RING_CORE (KM_PUT_TAIL + 0x40u)  /* + 4 j */
#define KM_PUT_RING_SLOTS (KM_PUT_TAIL + 0x50u) /* | 1 << 31 once published */
#define KM_PUT_RING_FAR (KM_PUT_TAIL + 0x54u)   /* the far link core 0, x | y << 16 */
/* the put queue's L1 address, 0: none yet */
#define KM_PUT_QUEUE (KM_PUT_TAIL + 0x58u)
#define KM_PUT_LANDING (KM_PUT_TAIL + 0x5Cu) /* the host's: the far landing */
#define KM_PUT_LANDED (KM_PUT_TAIL + 0x60u)  /* the host's: this island's */
/* A CPU's batch: used, records, island, sequence; records of address, page, page
 * bytes, offset | bytes << 20, the bytes at offset % 16. Landing: island*lines+owner */
#define KM_PUT_BATCH_BYTES 0x800u
#define KM_BATCH_USED 0u
#define KM_BATCH_RECORDS 1u
#define KM_BATCH_HOLDER 2u
#define KM_BATCH_SEQUENCE 3u
#define KM_BATCH_HEAD 16u /* the batch's header and a record's */
#define KM_BATCH_SPAN_SHIFT 20u
#define KM_PUT_RING_READ 0x50u /* what a putting core reads, from KM_PUT_TAKEN */
#define KM_PUT_OWN (KM_PUT_TAIL + 0x80u) /* + 0x80 the second CPU's */
#define KM_PUT_OWN_BYTES 0x80u           /* unused (a core's own words, KM_OWN_*) */
/* The lead page CPU's wall clock at a put line's steps (in link core 0's unused
 * KM_PUT_OWN), then its loop's passes */
#define KM_PUT_STAMPS KM_PUT_OWN
#define KM_STAMP_TAKEN 0u
#define KM_STAMP_ACROSS 1u
#define KM_STAMP_PUSHED 2u
#define KM_STAMP_ARRIVED 3u
#define KM_STAMP_CONFIRMED 4u
#define KM_STAMP_PASSES 5u
#define KM_STAMP_WORDS 8u
#define KM_PUT_RING_WORDS (KM_PUT_OWN + 2u * KM_PUT_OWN_BYTES) /* + 16 a CPU */
#define KM_PUT_RING_TAIL 0u
#define KM_PUT_RING_SENT 4u
#define KM_PUT_RING_SENDING 8u /* cycles its turns sent (COUNTS reads them) */
#define KM_PUT_RING_ROUTER 12u /* of them, cycles waiting for the router's slots */
/* + 16 a CPU: the cycles between its turns, by its ring's first slot at the next: */
#define KM_PUT_RING_IDLE (KM_PUT_RING_WORDS + 32u)
/* A counts page of KM_COUNTS_PUT_PAGE bytes (crossings(puts=True)) also holds the
 * put block's first 48 bytes (KM_PUT_TAIL on) and the put queue's first 16 */
#define KM_COUNTS_PUT_PAGE 128u
#define KM_COUNTS_PUT 64u
#define KM_COUNTS_QUEUE 112u
/* A QUIET row (clear_collectives): put block 48 B, queue 16, ask 64, rings 32; at
   KM_QUIET_FAR far places' 4 words x n islands; at the next 64 B forward rooms' */
#define KM_QUIET_PUT 0u
#define KM_QUIET_QUEUE 48u
#define KM_QUIET_ASK 64u
#define KM_QUIET_RING 128u
#define KM_QUIET_FAR 192u
#define KM_QUIET_ROW_BYTES KM_QUIET_FAR
#define KM_PUT_RING_LATE 0u    /* ready (the CPU served something else) */
#define KM_PUT_RING_FILLING 4u /* reserved, its room shown, not yet written */
#define KM_PUT_RING_TURNS 8u   /* (not cycles) the turns that sent */
#define KM_PUT_RING_EMPTY 12u  /* not reserved */
#define KM_PUT_HEADERS (KM_PUT_OWN + 2u * KM_PUT_OWN_BYTES + 0x40u)
#define KM_PUT_LINES (KM_PUT_HEADERS + 0xC0u)
#define KM_PUT_INBOX (KM_PUT_LINES + KM_ASK_SLOTS * 64u)
/* the headers a CPU builds for a put into the rings (KM_OWN_BUILD) */
#define KM_PUT_BUILD_BYTES 0x800u
/* Then a page CPU's own (0x100 a CPU): its ask line and put line copies, its answer
 * header; on link core 0 the pages landed of far put line i (KM_PUT_ARRIVED) */
#define KM_PAGE_CPU (KM_PUT_INBOX + KM_ASK_SLOTS * 64u)
#define KM_PAGE_CPU_BYTES 0x100u
#define KM_PAGE_CPU_ASK 0u
#define KM_PAGE_CPU_PUT 0x40u
#define KM_PAGE_CPU_HEADER 0x80u
#define KM_PUT_ARRIVED(i) \
    (KM_PAGE_CPU + ((i) >> 4) * KM_PAGE_CPU_BYTES + 0xC0u + ((i) & 15u) * 4u)
/* Then the island's run across islands, its dispatcher's (km_deliver.hpp): id (0: none
 * open), the local run's sequence, its group, ~id; word 4: the X280 rings' address */
#define KM_DELIVER_RUN (KM_PAGE_CPU + 2u * KM_PAGE_CPU_BYTES)
#define KM_LINK_AREA_BYTES (KM_DELIVER_RUN + 64u)
/* Flags: bit 0 is reserved and zero. Every command reports completion. */
/* dispatcher: submitted only when no in-flight group overlaps the command's group */
#define KM_FLAG_EXCLUSIVE 2u
/* group leader: acks with {ack, result} as one 8-byte write; the kernel keeps it */
#define KM_FLAG_RESULT 4u
/* dispatcher: a queued job; `first` is ignored, the group allocator chooses it */
#define KM_FLAG_QUEUE 8u
/* dispatcher: one island's part of a group split over islands (the host sends the flat
 * line to each island): run here, never crossed. A spanning line crosses. */
#define KM_FLAG_PART 16u
/* a hint: a7 and a8 name a block (below), which an ordered program's reader then reads
 * before the handler asks; without it, as it asks (32 is KMD_FLAG_DISPATCHER) */
#define KM_FLAG_BLOCK 64u
/* an ordered run's cores begin it once every core has left the command before it, one
 * number back; a load with it is not held by the dispatcher */
#define KM_FLAG_AFTER 128u
#define KM_GROUP_ALL(n) ((uint32_t)(n) << 16) /* first 0, count n */
/* A command to the X280 thread of work cluster c (1 to 3): first is
   KM_GROUP_CLUSTER_BASE + c, count 1. No core has such a first. */
#define KM_GROUP_CLUSTER_BASE 0xFF00u
#define KM_GROUP_CLUSTER(c) ((KM_GROUP_CLUSTER_BASE + (uint32_t)(c)) | 1u << 16)
/* A command to link cores k .. k + n - 1 of the island that takes it: first
 * KM_GROUP_LINK_BASE + k, count n; never cut or crossed. Ranks are below the base. */
#define KM_GROUP_LINK_BASE 0xFE00u
#define KM_GROUP_IS_LINK(first)               \
    ((uint32_t)(first) - KM_GROUP_LINK_BASE < \
     KM_GROUP_CLUSTER_BASE - KM_GROUP_LINK_BASE)
/* Whether a group (first, count) names a work cluster's thread, cluster 1 to 3. */
#define KM_GROUP_IS_CLUSTER(first, count) \
    ((count) == 1u && (uint32_t)(first) - (KM_GROUP_CLUSTER_BASE + 1u) < 3u)

/* One command: four 16-byte chunks. Word 0 of each chunk carries the sequence number;
   a command has landed when all four agree (KM_LANDED). */
#define KM_LANDED(r)                                               \
    ((r)->land1 == (r)->sequence && (r)->land2 == (r)->sequence && \
     (r)->land3 == (r)->sequence)

typedef struct {
    uint32_t sequence; /* chunk 0: sequence number, starts at 1, increases */
    uint32_t hdr;      /* handler | flags << 8 | slot << 16 | program << 24 */
    uint32_t
        group; /* first | count << 16: cores [first, first + count) in core order */
    uint32_t a0;
    uint32_t land1, a1, a2, a3; /* chunk 1 */
    uint32_t land2, a4, a5, a6; /* chunk 2 */
    uint32_t land3, a7, a8, a9; /* chunk 3 */
} km_command_t;                 /* sizeof == 64; ten argument words */

KM_STATIC_ASSERT(sizeof(km_command_t) == 64, "a command is one 64-byte line");
KM_STATIC_ASSERT(
    KM_GROUP_CLUSTER_BASE >= KM_CORES_MAX && KM_GROUP_CLUSTER_BASE % 256u == 0,
    "a cluster's group is no core's, and its low 8 bits are the cluster"
);

/* Control block in L1: the same address on every core. Offsets in bytes. The command
   ring is last, so the words the kernels use most sit at small offsets. */
#define KM_CONTROL_RESERVED 0x000u /* 16 bytes */
/* nonzero: every wait gives up */
#define KM_CONTROL_STOP (KM_CONTROL_RESERVED + 0x10u)
/* ring slots a pass scans (the reader sets the depth at start; the X280 dispatcher may
   lower it over free slots and raises it before it takes a slot at or above it) */
#define KM_CONTROL_BOUND (KM_CONTROL_STOP + 0x10u)
/* KM_RING_SLOTS counters, 16 bytes apart: cores done */
#define KM_CONTROL_DONE (KM_CONTROL_STOP + 0x30u)
/* start-up check-in area (column groups, as today) */
#define KM_CONTROL_BOOT (KM_CONTROL_DONE + KM_RING_SLOTS * 16u)
/* per core: last sequence consumed and reported per slot, gave-up codes, counters */
#define KM_CONTROL_STATE (KM_CONTROL_BOOT + 0x100u)
#define KM_STATE_WORDS (2u * KM_RING_SLOTS + 16u) /* km::kStateWords */
/* the command being run, for the compute and writer kernels */
#define KM_CONTROL_JOB (KM_CONTROL_STATE + 4u * KM_STATE_WORDS)
/* scratch for outgoing 4-byte NoC writes */
#define KM_CONTROL_OUT (KM_CONTROL_JOB + 0x40u)
/* core index -> NoC x | y << 16, KM_CORES_MAX words */
#define KM_CONTROL_CORES (KM_CONTROL_OUT + 0x40u)
/* KM_PORT_SLOTS port slots of 16 bytes: count (bumped by senders), then the count a
   wait wants (nonzero only while waiting, or after the wait gave up) */
#define KM_CONTROL_PORT (KM_CONTROL_CORES + 4u * KM_CORES_MAX)

KM_STATIC_ASSERT(
    KM_RING_SLOTS >= 1u && KM_RING_SLOTS <= 64u,
    "a slot is one bit of the dispatcher's 64-bit masks and fits the header's byte"
);
KM_STATIC_ASSERT(
    KM_CONTROL_BOOT == KM_CONTROL_DONE + 16u * KM_RING_SLOTS &&
        KM_CONTROL_JOB == KM_CONTROL_STATE + 4u * KM_STATE_WORDS,
    "the DONE counters and the state words follow the slot count"
);
KM_STATIC_ASSERT(
    KM_CONTROL_DONE % 16u == 0 && KM_CONTROL_BOOT % 16u == 0 &&
        KM_CONTROL_STATE % 16u == 0 && KM_CONTROL_JOB % 64u == 0 &&
        KM_CONTROL_OUT % 16u == 0 && KM_CONTROL_CORES % 16u == 0,
    "16-byte slots, the job copy on a line"
);

/* Ports: what one core receives; a kernel names 0 to KM_PORTS - 1, the page calls
   alone count at the reader's KM_PORT_PAGES and at the writer's, the one after. */
#define KM_PORTS 8u
#define KM_PORT_PAGES KM_PORTS
/* word KM_PORT_MET of KM_PORT_LEFT's slot counts an island's ranks' meetings; word
   KM_PORT_COUNT of KM_PORT_RIGHT's: an all-reduce's 1, cast from it (km_tree.hpp) */
#define KM_PORT_LEFT (KM_PORTS + 2u)
#define KM_PORT_RIGHT (KM_PORTS + 3u)
#define KM_PORT_SLOTS (KM_PORTS + 4u)
/* the port an all-reduce of the ports' reduce counts the sum cast back at, in slot 0
   of the arrival (km_tree.hpp) */
#define KM_PORT_ALL_REDUCE 0u
#define KM_PORT_STRIDE 16u
#define KM_PORT_COUNT 0u /* word offsets inside a port slot */
#define KM_PORT_WANT 1u
#define KM_PORT_MET 2u
/* word KM_PORT_GO of KM_PORT_LEFT's slot: the leader's release of a whole island, a
   marker it multicasts (km_ask.hpp); every core of the island's rectangles takes it */
#define KM_PORT_GO 3u
/* page port words (guard): pages asked or put not yet waited for; the bank address of
   a line a give-up left unserved */
#define KM_PORT_FLIGHT 2u
#define KM_PORT_LOST_TENSOR 3u
/* word 3 of ports 0 to KM_PORTS - 1 (a sender's): the credits a reduce repeated in one
   command gives its senders, one a turn after the first (km_port.hpp) */
#define KM_PORT_CREDIT 3u
/* a port or emit give-up: the gave-up word's top byte names the port */
#define KM_GAVE_PORT_SHIFT 24u
/* KM_BROADCASTS areas, KM_BROADCAST_BYTES each; on a 64-byte line after the ports */
#define KM_CONTROL_BROADCAST \
    (KM_CONTROL_PORT + (KM_PORT_SLOTS * KM_PORT_STRIDE + 63u) / 64u * 64u)

KM_STATIC_ASSERT(
    KM_CONTROL_PORT == KM_CONTROL_CORES + 4u * KM_CORES_MAX, "ports after cores"
);
KM_STATIC_ASSERT(
    KM_CONTROL_PORT + KM_PORT_SLOTS * KM_PORT_STRIDE <= KM_CONTROL_BROADCAST,
    "ports end"
);
KM_STATIC_ASSERT(KM_CONTROL_PORT % 16u == 0 && KM_PORT_STRIDE == 16u, "16-byte slots");

/* Broadcast: one area per broadcast, offsets inside it (16-byte slots). */
#define KM_BROADCASTS 2u
#define KM_BROADCAST_RANKS 16u   /* DONE-BY words of ranks 1 to 15; rank 0 sends */
#define KM_BROADCAST_VALID 0x00u /* sequence << 16 | blocks valid, from the sender */
#define KM_BROADCAST_OUT 0x10u   /* source slot of this core's VALID or DONE write */
/* first give-up: where | area << 8, block, sequence */
#define KM_BROADCAST_GAVE 0x20u
#define KM_BROADCAST_STATS 0x30u /* blocks, wait cycles low and high words */
#define KM_BROADCAST_DONE 0x40u  /* rank r's DONE-BY word: KM_BROADCAST_DONE + 16 r */
#define KM_BROADCAST_BYTES 0x140u
#define KM_BROADCAST_GAVE_WORDS 3u   /* words of the KM_BROADCAST_GAVE slot in use */
#define KM_BROADCAST_STATS_WORDS 3u  /* words of the KM_BROADCAST_STATS slot in use */
#define KM_BROADCAST_DONE_STRIDE 16u /* bytes between two ranks' DONE-BY words */
/* word offsets: in VALID (one 16-byte write) the cast's word and 1 if it carries one */
#define KM_BROADCAST_WORD 1u
#define KM_BROADCAST_CARRIES 2u
/* in rank r's DONE-BY slot: the marker of the blocks whose word it took */
#define KM_BROADCAST_ARRIVED 1u

KM_STATIC_ASSERT(
    KM_CONTROL_BROADCAST == KM_CONTROL_CORES + 4u * KM_CORES_MAX + 0xC0u, "ports room"
);
KM_STATIC_ASSERT(
    KM_BROADCAST_DONE + KM_BROADCAST_DONE_STRIDE * KM_BROADCAST_RANKS ==
        KM_BROADCAST_BYTES,
    "broadcast area"
);
KM_STATIC_ASSERT(
    KM_BROADCAST_GAVE_WORDS * 4u <= KM_BROADCAST_STATS - KM_BROADCAST_GAVE, "gave slot"
);
KM_STATIC_ASSERT(
    KM_BROADCAST_STATS_WORDS * 4u <= KM_BROADCAST_DONE - KM_BROADCAST_STATS,
    "stats slot"
);
KM_STATIC_ASSERT(
    KM_CONTROL_BROADCAST % 16u == 0 && KM_BROADCAST_BYTES % 16u == 0, "16-byte slots"
);
KM_STATIC_ASSERT(
    KM_BROADCAST_CARRIES * 4u < KM_BROADCAST_OUT - KM_BROADCAST_VALID &&
        KM_BROADCAST_ARRIVED * 4u < KM_BROADCAST_DONE_STRIDE,
    "word slots"
);

/* routed messages: queue counters, idle words, status */
#define KM_CONTROL_MESSAGES (KM_CONTROL_BROADCAST + KM_BROADCASTS * KM_BROADCAST_BYTES)

/* Routed messages: offsets in KM_CONTROL_MESSAGES, one 16-byte slot per word. */
/* lines that went to this core's queue in DRAM: 1 added by each one's sender */
#define KM_MESSAGES_QUEUED 0x00u
#define KM_MESSAGES_IN_HEAD 0x10u /* reader: of them, taken */
/* writer: messages sent to any queue, new ones included */
#define KM_MESSAGES_SENT 0x20u
#define KM_MESSAGES_CONSUMED 0x30u /* compute: messages of the packets it finished */
#define KM_MESSAGES_QUOTA 0x40u    /* compute: sends left */
/* idle words of reader, compute, writer, 16 bytes apart */
#define KM_MESSAGES_FLAGS 0x50u
#define KM_MESSAGES_OUT 0x80u      /* source slot of the status line */
#define KM_MESSAGES_GAVE 0x90u     /* first give-up: where, position, run, word seen */
#define KM_MESSAGES_RETURNED 0xA0u /* writer: the reservation's returned position */
/* reader: its inbox's head (the X280 ranks' messages to it), kept over a load's runs */
#define KM_MESSAGES_INBOX_HEAD 0xB0u
#define KM_MESSAGES_BYTES 0xC0u
/* Counter tiles: the last K cores of a dynamic run's group hold the cores' tails and
 * never submit an atomic; offsets inside KM_CONTROL_TAILS. */
#define KM_TAILS_READY 0x00u  /* counter tile: {run, 1, cores it serves, 0} */
#define KM_TAILS_READER 0x10u /* reader: a counter's READY line read here */
#define KM_TAILS_WRITER 0x20u /* writer: the same */
#define KM_TAILS_LINE 0x30u   /* + 16 c: group core c's tail, the atomic adds' target */
#define KM_TAILS_BYTES (KM_TAILS_LINE + 16u * KM_CORES_MAX)
/* routed messages: a counter tile's tail lines */
#define KM_CONTROL_TAILS (KM_CONTROL_MESSAGES + KM_MESSAGES_BYTES)
#define KM_COUNTERS_MAX 4u
/* the submitter ends a dynamic run with this command to its group; a0 = run's sequence
 */
#define KM_HANDLER_MESSAGES_END 249u
/* A program's dynamic handlers, one per byte of a word (0: none); whether `handler` is
   one of them. A program with one dynamic handler has its number as the word. */
#define KM_DYNAMIC_MAX 4u
#define KM_IS_DYNAMIC(handlers, handler)                                             \
    ((handler) != 0u &&                                                              \
     (((handlers) & 0xFFu) == (handler) || ((handlers) >> 8 & 0xFFu) == (handler) || \
      ((handlers) >> 16 & 0xFFu) == (handler) || ((handlers) >> 24) == (handler)))

/* Status line of a core in a dynamic run, 16 bytes at the submitter, one store. */
#define KM_MESSAGES_LINE_RUN 0u /* word offsets: the run's sequence */
#define KM_MESSAGES_LINE_STATE 1u
#define KM_MESSAGES_LINE_SENT 2u
#define KM_MESSAGES_LINE_CONSUMED 3u
#define KM_MESSAGES_BUSY 1u /* line states */
#define KM_MESSAGES_IDLE 2u
#define KM_MESSAGES_GAVE_UP 3u

/* X280 ranks: X280 cores 0 to n - 1 of one work cluster, ranks after the group's cores.
 * Rank r has the tail line, status line and destination byte of core index: */
#define KM_X280_RANKS_MAX 4u
/* KM_X280_RANK_CORE(r), the last indices: no core of a grid of at most 124 cores */
#define KM_X280_RANK_CORE(r) (KM_CORES_MAX - KM_X280_RANKS_MAX + (uint32_t)(r))
/* Over islands (deliveries), X280 rank r's flat rank: above every core's flat rank
 * (16 bits, a session of fewer than this many ranks); island 0 holds the X280 ranks */
#define KM_X280_FLAT(r) (0xFFF0u + (uint32_t)(r))
/* The run line: one 16-byte store of the dispatcher into the X280 ranks' thread at a
 * dynamic run's RUN and end command, {run, KM_X280_RUN_*, group, its handler}. */
#define KM_X280_RUN_SEQUENCE 0u /* word offsets */
#define KM_X280_RUN_STATE 1u
#define KM_X280_RUN_GROUP 2u
#define KM_X280_RUN_HANDLER 3u
#define KM_X280_RUN_START 1u /* states */
#define KM_X280_RUN_END 2u
/* A core's credit line in the X280 ranks' cluster (16 bytes, the core's reader writes
 * it): word 0 its inbox's head, the positions it has taken. */
#define KM_X280_CREDIT_BYTES 16u
/* KM_X280_FAR: after the deliveries' places, X280 rank r's ring at + 64 r lines, its
 * line n (from 1 a load) at place (n - 1) % lines; the rank its one writer */
#define KM_X280_RING_LINES 8u
#define KM_X280_RINGS_BYTES (64u * KM_X280_RING_LINES * KM_X280_RANKS_MAX)
/* A ring line's KM_ASK_OWNER: this bit, rank << 8 and the line's place; its confirm
 * the line's number written at KM_ASK_COUNT of KM_ASK_CORE (the rank's LIM) */
#define KM_ASK_OWNER_X280 0x8000u

KM_STATIC_ASSERT(
    KM_X280_RANK_CORE(KM_X280_RANKS_MAX - 1u) == KM_CORES_MAX - 1u &&
        KM_X280_RANK_CORE(KM_X280_RANKS_MAX - 1u) <= 0xFFu &&
        KM_X280_FLAT(KM_X280_RANKS_MAX - 1u) <= 0xFFFFu,
    "an X280 rank's index is a core index and fits a destination byte; its flat rank "
    "over islands fits the 16 bits of a destination"
);
KM_STATIC_ASSERT(
    KM_ASK_OWNER_X280 > KM_QUEUE_LINES &&
        (KM_X280_RANKS_MAX << 8) <= KM_ASK_OWNER_X280 && KM_X280_RING_LINES <= 0x100u,
    "a ring line's owner is no core's put owner and holds its rank and place"
);
KM_STATIC_ASSERT(
    KM_MESSAGES_INBOX_HEAD + 16u <= KM_MESSAGES_BYTES &&
        KM_MESSAGES_INBOX_HEAD >= KM_MESSAGES_RETURNED + 16u,
    "the inbox head's slot"
);

KM_STATIC_ASSERT(
    KM_CONTROL_MESSAGES == KM_CONTROL_CORES + 4u * KM_CORES_MAX + 0x340u,
    "after broadcasts"
);
KM_STATIC_ASSERT(
    KM_CONTROL_BROADCAST + KM_BROADCASTS * KM_BROADCAST_BYTES == KM_CONTROL_MESSAGES,
    "broadcast end"
);
KM_STATIC_ASSERT(
    KM_CONTROL_MESSAGES + KM_MESSAGES_BYTES == KM_CONTROL_TAILS, "dynamic area ends"
);
KM_STATIC_ASSERT(KM_CONTROL_TAILS % 16u == 0, "tails");
KM_STATIC_ASSERT(
    KM_CONTROL_MESSAGES % 16u == 0 && KM_MESSAGES_RETURNED + 16u <= KM_MESSAGES_BYTES,
    "slots"
);
KM_STATIC_ASSERT(
    KM_MESSAGES_QUEUED % 16u == 0 && KM_MESSAGES_OUT % 16u == 0, "16-byte slots"
);
KM_STATIC_ASSERT(
    KM_HANDLER_MESSAGES_END > KM_HANDLER_USER_MAX, "not a program handler"
);

/* A command's block: a7 its DRAM bank address (64-byte aligned), a8 bytes | field << 16
   (field 0: a copy in every bank, a core reads bank core % 8; b + 1: bank b only). */
#define KM_BLOCK_ADDRESS_WORD 7u /* a7 */
#define KM_BLOCK_SIZE_WORD 8u    /* a8 */
#define KM_BLOCK_BYTES 1024u     /* the largest block */
#define KM_BLOCK_BYTES_MASK 0xFFFFu
#define KM_BLOCK_BANK_SHIFT 16u
#define KM_BLOCK_BANKS 8u
/* an area: a line (word 0: the sequence read in), then the block */
#define KM_BLOCK_AREA_BYTES (64u + KM_BLOCK_BYTES)

/* X280 port: 16-byte lines {sequence, w0, w1, w2}, each with one writer, offsets inside
   KM_CONTROL_X280. A line lands whole; sequence names it (a tell's latest wins). */
#define KM_X280_TELL 0x00u   /* the X280 core's tell: sequence counts its tells here */
#define KM_X280_ANSWER 0x10u /* the X280 core's answer: sequence repeats the ask's */
#define KM_X280_OUT 0x20u    /* source of this core's stores to its X280 core */
/* the host's, at load: X280 core tile x | y << 16, mailbox */
#define KM_X280_TO 0x30u
#define KM_X280_BYTES 0x40u
/* X280 port: the lines shared with the serving X280 core, on a 64-byte line */
#define KM_CONTROL_X280 ((KM_CONTROL_TAILS + KM_TAILS_BYTES + 63u) / 64u * 64u)
/* a command's block: the reader's copy, then the writer's (KM_BLOCK_AREA_BYTES each) */
#define KM_CONTROL_BLOCK (KM_CONTROL_X280 + KM_X280_BYTES)
/* abort word of slot j at + 4 j: the sequence of the slot's command its cores give up
   (the dispatcher writes it at the deadline; a command's waits poll it) */
#define KM_CONTROL_ABORT (KM_CONTROL_BLOCK + 2u * KM_BLOCK_AREA_BYTES)
/* the kernels' live words (where each waits, on which command) and what a give-up
   clears (km::kLv*); the dispatcher's inspect reads its first KM_LIVE_READ bytes */
#define KM_CONTROL_LIVE (KM_CONTROL_ABORT + 4u * KM_RING_SLOTS)
#define KM_LIVE_BYTES 0x200u
#define KM_LIVE_READ 0x80u
#define KM_LIVE_SEQUENCE 5u   /* live words 5 to 9: the command each kernel runs */
#define KM_LIVE_ROLES 5u      /* kernels with live words: reader, writer, compute's 3 */
#define KM_LIVE_TRACE 20u     /* live word: the trace's L1 address (0: none) */
#define KM_LIVE_TRACE_CAP 21u /* live word: the sequences it holds */
#define KM_TRACE_ENTRY 16u /* bytes of one sequence's trace entry (km::kTraceWords) */
/* Islands: sets of cores that reach each other only through links, ranks flat and
   contiguous by island. A header {island, islands, first rank, ranks, first core} */
#define KM_CONTROL_ISLANDS (KM_CONTROL_LIVE + KM_LIVE_BYTES)
/* the island table (KM_ISLAND_TABLE): an entry an island {first u16, count u16, next
   link u8, hops u8, ports u8, base u8}; then n words each: far tiles 2, counts, kids */
#define KM_ISLAND_ENTRY_BYTES 8u
/* after them the meeting words (their number m, then m words), the generation pages'
   address, page bytes, the landing's slots and bytes; the row (KM_COLL_GEN_ALIGN) */
#ifndef KM_ISLANDS_MAX /* per-island arrays; a load of more islands defines it */
#define KM_ISLANDS_MAX 16u
#endif
#define KM_ISLAND_HEADER_BYTES 32u
#define KM_ISLAND_NO_LINK 0xFFu /* next link of the holder's own entry */
#define KM_ISLAND_HERE 0u       /* header words: this island (0: island 0 of one) */
#define KM_ISLAND_COUNT 1u      /* islands in the table (0 read as 1) */
#define KM_ISLAND_FIRST 2u      /* this island's first rank */
#define KM_ISLAND_RANKS 3u      /* this island's ranks */
#define KM_ISLAND_BASE 4u       /* its first core of the card: core = base + local */
/* the payload bytes of a packet on this island's links, as the routers were told (the
 * session's; 0: no links) */
#define KM_ISLAND_PACKET 5u
/* header word 6: the page bounds' generation (km_extent.hpp's lines): 0 at a load, one
 * more each time a tensor table row is written while the run lives */
#define KM_ISLAND_BOUNDS 6u
/* header word: the island table's L1 address on this island's cores (0: one island,
 * its one entry in the area at KM_ISLAND_PORTS) */
#define KM_ISLAND_TABLE 7u
/* the port table in the area: port p's link l at (p * KM_ISLAND_PORT_LINKS + l) * 8:
 * {core u8 (0xFF: none), CPU u8, far island u8, links u8, far tile, back port u8} */
#define KM_ISLAND_PORTS KM_ISLAND_HEADER_BYTES
#define KM_ISLAND_PORTS_MAX 4u
#define KM_ISLAND_PORT_LINKS 4u
#define KM_ISLAND_PORT_BYTES 8u
#define KM_ISLAND_NO_CORE 0xFFu
/* a collective's generation row (km_ask.hpp coll_guard): the first 32 B of a core's
   64 B DRAM page, read and written by the host; words by number */
#define KM_COLL_GEN_NOW 0u      /* the generation; the host raises it after a give-up */
#define KM_COLL_GEN_MARK 1u     /* the core's give-up mark */
#define KM_COLL_GEN_LAST 2u     /* the generation it last led under (0: none) */
#define KM_COLL_GEN_DROPS 3u    /* slots of another generation the landing dropped */
#define KM_COLL_GEN_GAVE 4u     /* its give-up word: code | where << 8 | slot << 16 */
#define KM_COLL_GEN_SEQUENCE 5u /* the given-up command's sequence */
#define KM_COLL_GEN_STAGE 6u    /* the stage it had reached (kCs*) */
#define KM_COLL_GEN_BYTES 32u
/* the row's L1 alignment: a DRAM read lands at an L1 address equal to its DRAM address
   modulo the chip's DRAM read alignment (Blackhole 64 B, Wormhole 32 B) */
#define KM_COLL_GEN_ALIGN 64u
/* after the ports: a word, the link area's L1 address on this island's cores (0: no
   link area) */
#define KM_ISLAND_LINK_AREA \
    (KM_ISLAND_PORTS +      \
     KM_ISLAND_PORTS_MAX * KM_ISLAND_PORT_LINKS * KM_ISLAND_PORT_BYTES)
#define KM_ISLANDS_BYTES ((KM_ISLAND_LINK_AREA + 32u + 63u) / 64u * 64u)
/* words after it: two unused (0; the relay's areas, retired), then the far link core
 * 0's NoC tile x | y << 16 */
#define KM_ISLAND_RELAY (KM_ISLAND_LINK_AREA / 4u + 1u)
#define KM_ISLAND_RELAY_FAR (KM_ISLAND_RELAY + 1u)
#define KM_ISLAND_RELAY_TILE (KM_ISLAND_RELAY + 2u)
/* then a word (byte offset): the tensor table's L1 address on this island (0: none);
 * a build without one (KM_TENSOR_TABLE): the session's extent list (km_extent.hpp) */
#define KM_ISLAND_TENSORS ((KM_ISLAND_RELAY_TILE + 1u) * 4u)
/* then a word (byte offset): the forward area's L1 address on this island (0: none) */
#define KM_ISLAND_FORWARD (KM_ISLAND_TENSORS + 4u)
/* then a word (byte offset): the own words' L1 address on this island (0: none) */
#define KM_ISLAND_OWN (KM_ISLAND_FORWARD + 4u)
/* then a word (byte offset): a whole card's cores for a multicast release, columns
 * | rows << 8 | panel 1's first column << 16 (0: one panel) | 1 << 24; else 0 */
#define KM_ISLAND_GO (KM_ISLAND_OWN + 4u)
#define KM_ISLAND_GO_ROWS 8u
#define KM_ISLAND_GO_SPLIT 16u
#define KM_ISLAND_GO_ON (1u << 24)
/* A core's own words (every core of a run with page links): per data-movement CPU its
 * asks' scratch, put lines and put headers */
#define KM_OWN_LINE 0x00u
#define KM_OWN_RETURNED 0x40u
#define KM_OWN_READ 0x50u
#define KM_OWN_DONE 0x70u
#define KM_OWN_PUT_SENT 0x80u
#define KM_OWN_PUT_NUMBER 0x84u
#define KM_OWN_PUT_CONFIRMED 0x8Cu
/* a put line's confirmation, set by the holder island: its number + 1 and the holder,
 * so no other link core's queue (its own numbering) can give an equal one */
#define KM_OWN_CONFIRM(number, holder) ((((number) + 1u) & 0xFFFFFFu) | (holder) << 24)
/* or'd into a confirmation: the holder refused the line, nothing done (holder < 128) */
#define KM_OWN_REFUSED (1u << 31)
#define KM_OWN_CONFIRMED(word) ((word) & ~KM_OWN_REFUSED) /* its number and holder */
#define KM_OWN_FAR 0x94u /* the pieces of the CPU's L1 writes, counted there */
/* km::put_pages' port: count, want, in flight (guard), as a port slot's words */
#define KM_OWN_PUTS 0xA0u
#define KM_OWN_BUILD 0xC0u
#define KM_OWN_CPU_BYTES (KM_OWN_BUILD + KM_PUT_BUILD_BYTES)
#define KM_OWN_BYTES (2u * KM_OWN_CPU_BYTES)
/* then the reader's batch of byte records and the writer's (KM_BATCH_*), from the
 * next 64-byte boundary on: what the session's own words hold in all */
#define KM_OWN_BATCH KM_OWN_BYTES
#define KM_OWN_ALL_BYTES (KM_OWN_BATCH + 2u * KM_PUT_BATCH_BYTES + 64u)
/* Forward rooms (km_transport.hpp) after a link core's far places: a room a writer core
 * (0 the far one, 1 + i link core i), CPU and hop level; the load sizes them */
#ifndef KM_FORWARD_CORES
#define KM_FORWARD_CORES 3u /* an island's link cores, at most */
#endif
#ifndef KM_FORWARD_CPUS
#define KM_FORWARD_CPUS 1u /* a link core's CPUs that send on: 2, two links */
#endif
#ifndef KM_FORWARD_LEVELS
#define KM_FORWARD_LEVELS 1u /* the diameter less one: hop h waits on level h + 1 */
#endif
#define KM_FORWARD_PARTS (KM_FORWARD_CORES * KM_FORWARD_CPUS)
#define KM_FORWARD_ROOMS (KM_FORWARD_PARTS * KM_FORWARD_LEVELS)
#define KM_FORWARD_SLOTS 2u
#define KM_FORWARD_LANDED 0x00u                    /* 16 bytes a room: landed */
#define KM_FORWARD_CREDIT (16u * KM_FORWARD_ROOMS) /* 16 bytes a room there: taken */
#define KM_FORWARD_STATE (32u * KM_FORWARD_ROOMS)  /* taken a room, sent one, failed */
#define KM_FORWARD_FAILED (2u * KM_FORWARD_ROOMS)  /* state word */
#define KM_FORWARD_HEADERS \
    ((KM_FORWARD_STATE + 4u * KM_FORWARD_FAILED + 4u + 63u) / 64u * 64u)
/* two headers a CPU, then the head of a packet each CPU starts */
#define KM_FORWARD_STAGE (KM_FORWARD_HEADERS + 0x80u * KM_FORWARD_CPUS)
/* {island, bytes, field, links} */
#define KM_FORWARD_SLOT (KM_FORWARD_STAGE + 0x80u * KM_FORWARD_CPUS)
/* a forwarded packet's largest payload: its slot's (the session's packets over more
 * than two islands are no larger) */
#define KM_FORWARD_PAYLOAD 4352u
/* a slot: a 128-byte head, then up to KM_FORWARD_PAYLOAD bytes of payload */
#define KM_FORWARD_SLOT_BYTES (128u + KM_FORWARD_PAYLOAD)
#define KM_FORWARD_BYTES \
    (KM_FORWARD_SLOT + KM_FORWARD_ROOMS * KM_FORWARD_SLOTS * KM_FORWARD_SLOT_BYTES)
#define KM_FORWARD_NO_FIELD 0xFFu
/* a reference word below KM_TENSORS_MAX names an entry, any other a bank address; a
 * load of more entries (km.Session(tensors=n)) defines it as n */
#ifndef KM_TENSORS_MAX
#define KM_TENSORS_MAX 32u
#endif
/* an entry: {aligned page bytes, steps of the split dimension, pages a step, copy |
 * its pages << 2 (km_extent.hpp's bound)} */
#define KM_TENSOR_HEADER_BYTES 16u
/* then each island's part: {its bank address, first step, steps, 0} */
#define KM_TENSOR_PART_BYTES 16u
/* a part's word 3 (the 0 above): its bytes in each bank, km::SizedTensor's bound */
#define KM_TENSOR_PART_BANK_BYTES 3u
/* header word 3 of a range of one bank (km::BankRange): {holder, bank, bytes, 2}, the
 * holder's part {its bank address, 0, 0, 0}, the other parts 0 */
#define KM_TENSOR_BANK 2u
/* a table of more entries lives in each island's DRAM, a row a page of 64 B lines;
 * its L1 place holds a head (word 0: that table's address) */
#define KM_TABLE_CACHE_ENTRIES 32u
#define KM_TABLE_HEAD_BYTES 64u
/* KM_RING_SLOTS commands, the last part of the block */
#define KM_CONTROL_RING (KM_CONTROL_ISLANDS + KM_ISLANDS_BYTES)
#define KM_CONTROL_BYTES (KM_CONTROL_RING + KM_RING_SLOTS * 64u)
#define KM_X280_TO_TILE 0u /* word offsets of the KM_X280_TO line */
#define KM_X280_TO_BOX 1u  /* LIM address of this core's mailbox line; 0: not served */
/* A core's mailbox line in its X280 core's LIM (64 bytes, the core writes it). */
#define KM_BOX_ASK 0x00u  /* the core's ask: sequence counts its asks */
#define KM_BOX_TELL 0x10u /* the core's tell: sequence counts its tells */
#define KM_BOX_BYTES 0x40u
/* The pull: an ask {KM_PULL_ASK} answered {first unit, count (0: none left), pulls}. */
#define KM_PULL_ASK 0x50554C4Cu /* "PULL" */

KM_STATIC_ASSERT(KM_CONTROL_TAILS + KM_TAILS_BYTES <= KM_CONTROL_X280, "tails end");
KM_STATIC_ASSERT(
    KM_CONTROL_X280 % 64u == 0 && KM_CONTROL_X280 + KM_X280_BYTES == KM_CONTROL_BLOCK,
    "X280 core lines"
);
KM_STATIC_ASSERT(
    KM_CONTROL_BLOCK % 64u == 0 && KM_BLOCK_BYTES % 64u == 0 &&
        KM_BLOCK_BYTES <= KM_BLOCK_BYTES_MASK &&
        KM_CONTROL_BLOCK + 2u * KM_BLOCK_AREA_BYTES == KM_CONTROL_ABORT,
    "block areas: whole lines, after the X280 lines"
);
KM_STATIC_ASSERT(
    KM_CONTROL_ABORT % 64u == 0 && KM_CONTROL_LIVE % 64u == 0 &&
        KM_LIVE_READ <= KM_LIVE_BYTES,
    "abort words and live words: whole lines"
);
KM_STATIC_ASSERT(
    KM_CONTROL_ISLANDS == KM_CONTROL_LIVE + KM_LIVE_BYTES &&
        KM_CONTROL_ISLANDS % 64u == 0 && KM_ISLANDS_MAX >= 1u &&
        KM_ISLANDS_MAX <= 256u &&
        KM_CONTROL_ISLANDS + KM_ISLANDS_BYTES == KM_CONTROL_RING,
    "the island area: whole lines after the live words; an island is a byte"
);
KM_STATIC_ASSERT(
    KM_ISLANDS_MAX <= 128u, "a confirmation's holder below KM_OWN_REFUSED's bit"
);
KM_STATIC_ASSERT(
    KM_ISLAND_LINK_AREA + 4u <= KM_ISLANDS_BYTES && KM_ASK_LINES % 64u == 0 &&
        KM_ISLAND_HEADER_BYTES + KM_ISLAND_ENTRY_BYTES <= KM_ISLAND_LINK_AREA &&
        KM_ASK_READ + 16u <= KM_ASK_HEADERS && KM_PUT_HEADERS % 64u == 0 &&
        KM_PUT_LINES % 64u == 0 && KM_ASK_SLOTS == 32u &&
        KM_PUT_QUEUE + 4u <= KM_PUT_TAKEN + KM_PUT_RING_READ &&
        KM_PUT_TAKEN + KM_PUT_RING_READ <= KM_PUT_OWN && KM_PUT_TAKEN % 16u == 0 &&
        KM_ASK_OWNER < KM_ASK_END && KM_PUT_RING_READ <= KM_PUT_BUILD_BYTES &&
        KM_QUEUE_PUTS % 64u == 0 && KM_QUEUE_BYTES % 64u == 0 &&
        KM_PUT_RING_IDLE + 32u <= KM_PUT_HEADERS &&
        KM_COUNTS_PUT >= KM_CROSS_ROW + 32u && KM_COUNTS_QUEUE >= KM_COUNTS_PUT + 48u &&
        KM_COUNTS_QUEUE + 16u <= KM_COUNTS_PUT_PAGE && KM_COUNTS_PUT_PAGE % 64u == 0 &&
        KM_QUIET_ASK >= KM_QUIET_QUEUE + 16u && KM_QUIET_RING >= KM_QUIET_ASK + 64u &&
        KM_QUIET_FAR >= KM_QUIET_RING + 32u && KM_QUIET_FAR % 64u == 0 &&
        KM_ASK_TAIL % 64u == 0 && KM_PUT_RING_WORDS % 32u == 0 &&
        2u * KM_PUT_BUILD_BYTES <= 2u * KM_ASK_SLOTS * 64u && KM_ASK_RING < KM_ASK_END,
    "the link area word after the island table; the ask lines whole lines; the rings"
);
KM_STATIC_ASSERT(
    KM_PUT_LANDING > KM_PUT_QUEUE &&
        KM_PUT_LANDING + 4u <= KM_PUT_TAKEN + KM_PUT_RING_READ &&
        KM_PUT_LANDED >= KM_PUT_TAKEN + KM_PUT_RING_READ &&
        KM_PUT_LANDED + 4u <= KM_PUT_OWN && KM_PUT_BATCH_BYTES % 64u == 0 &&
        KM_PUT_BATCH_BYTES - 3u * KM_BATCH_HEAD < (1u << (32u - KM_BATCH_SPAN_SHIFT)),
    "the batches' landing in the block a putting core reads; a record's bytes fit"
);
KM_STATIC_ASSERT(
    KM_ISLAND_RELAY * 4u >= KM_ISLAND_LINK_AREA + 4u &&
        KM_ISLAND_TENSORS == (KM_ISLAND_RELAY_TILE + 1u) * 4u &&
        KM_ISLAND_GO == KM_ISLAND_OWN + 4u && KM_ISLAND_GO + 4u <= KM_ISLANDS_BYTES &&
        KM_OWN_RETURNED >= KM_OWN_LINE + 64u && KM_OWN_READ >= KM_OWN_RETURNED + 16u &&
        KM_OWN_DONE >= KM_OWN_READ + 32u && KM_OWN_PUT_SENT >= KM_OWN_DONE + 16u &&
        KM_OWN_PUT_NUMBER >= KM_OWN_PUT_SENT + 4u &&
        KM_OWN_PUT_CONFIRMED >= KM_OWN_PUT_NUMBER + 8u &&
        KM_OWN_FAR >= KM_OWN_PUT_CONFIRMED + 8u && KM_OWN_PUTS >= KM_OWN_FAR + 4u &&
        KM_OWN_PUTS % 16u == 0 && KM_OWN_BUILD >= KM_OWN_PUTS + KM_PORT_STRIDE &&
        KM_OWN_BUILD % 64u == 0 && KM_QUEUE_E_VALUE * 4u < KM_QUEUE_ENTRY &&
        KM_OWN_CPU_BYTES % 64u == 0 &&
        KM_FORWARD_STATE >= KM_FORWARD_CREDIT + 16u * KM_FORWARD_ROOMS &&
        KM_FORWARD_HEADERS >= KM_FORWARD_STATE + 4u * (KM_FORWARD_FAILED + 1u) &&
        KM_FORWARD_SLOT % 64u == 0 && KM_FORWARD_SLOT_BYTES % 64u == 0,
    "the far tile and tensor table words after the island table; own words"
);
KM_STATIC_ASSERT(
    KM_CONTROL_RING % 64u == 0 &&
        KM_CONTROL_RING + 64u * KM_RING_SLOTS == KM_CONTROL_BYTES,
    "the ring: whole lines, the last part of the block"
);

/* Words the Tensix grid pushes into the X280's local memory. */
#define KM_ACK_STRIDE 16u /* ack word of slot j at ack_base + j * KM_ACK_STRIDE */
#define KM_ACK(sequence) ((uint32_t)(sequence)) /* the whole sequence number */
/* The number of a run's first command, the host's, the dispatcher's and the cores': a
   test of the wrap sets one shortly before it. */
#ifndef KM_SEQUENCE_FIRST
#define KM_SEQUENCE_FIRST 1u
#endif
#define KM_READY 0xFFFFFFFFu /* READY words are not in the ack area */

/* Host -> dispatcher: one command is one command, its number in `sequence` and the
   landing words. Handlers 252..254 are commands to the kernel and are not forwarded. */

/* Dispatcher -> host: one 16-byte event per finished command, in a host-memory ring.
   DONE: auxiliary = first core (of its island's part, local) | sequence low 16 << 8 */
#define KM_EVENT_DONE 0u
/* auxiliary = slot | sequence low 16 << 8; cores: their state words */
#define KM_EVENT_TIMEOUT 1u
#define KM_EVENT_PONG 2u
/* consumed, not run; auxiliary = reason (KMD_REJECT_*) */
#define KM_EVENT_REJECTED 3u

typedef struct {
    uint32_t index;  /* event number, starts at 1: the ring slot is index % depth */
    uint32_t req;    /* the host's command number */
    uint32_t status; /* KM_EVENT_* | auxiliary << 8 */
    uint32_t ticks;  /* submit to completion, in the X280's timer ticks */
} km_event_t;        /* sizeof == 16: one chunk, lands whole */

KM_STATIC_ASSERT(sizeof(km_event_t) == 16, "an event is one 16-byte chunk");

/* A DONE or TIMEOUT event's auxiliary: the first core (its island's local core) or the
   slot in its low 8 bits, the low 16 bits of the command's sequence number above. */
#define KM_EVENT_AUXILIARY_LOW 0xFFu
#define KM_EVENT_SEQUENCE_SHIFT 8u
#define KM_EVENT_SEQUENCE_MASK 0xFFFFu
KM_STATIC_ASSERT(
    KM_CORES_MAX <= KM_EVENT_AUXILIARY_LOW + 1u, "a first core fits in 8 bits"
);
/* A TIMEOUT of a command whose part on another island did not come back by its
   deadline: its low 8 bits are KM_EVENT_ISLAND + that island (no slot reaches it) */
#define KM_EVENT_ISLAND 0x80u
KM_STATIC_ASSERT(
    KM_RING_SLOTS <= KM_EVENT_ISLAND && KM_EVENT_ISLAND + KM_ISLANDS_MAX <= 0x100u,
    "an island's timeout is no slot's"
);

/* (a + b) / d (d >= 1, `rest` the remainder) in 32-bit divisions: a 64-bit one calls
   libgcc, not position-independent, which an overlay part cannot link. */
static inline uint64_t km_sum_divided(
    uint32_t a, uint32_t b, uint32_t d, uint32_t* rest
) {
    const uint32_t ra = a % d, rb = b % d;
    const uint32_t carry = ra >= d - rb; /* ra + rb >= d, without overflow */
    *rest = carry ? ra - (d - rb) : ra + rb;
    return (uint64_t)(a / d) + b / d + carry;
}

#endif /* KOMOREBI_ABI_KM_ABI_H */
