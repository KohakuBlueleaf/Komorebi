// The dispatcher's side of a dynamic run: the two-pass check of the status lines and
// the end command it submits to the run's group once every line is idle and balanced.
#include <stdint.h>

#include "sim_impl.hpp"

namespace kmsim {

    void Sim::Impl::messages_submitted(const Job& job, size_t k, uint32_t sequence) {
        if (cfg.messages_handler != 0 && job.handler == cfg.messages_handler) {
            mine().messages_k = static_cast<int32_t>(k);
            mine().messages_sequence = sequence;
            mine().messages_ended = false;
        }
    }

    void Sim::Impl::messages_watch(std::vector<Job>& jobs, size_t next) {
        Island& island = mine();
        if (island.messages_k < 0 || island.messages_ended) {
            return;
        }
        const Job& run = jobs[island.messages_k];
        MessagesResult& seen = *island.messages;
        // the lines it looks at: the run's cores, over two islands (every rank) this
        // one's and link core 0's
        const uint32_t from = cfg.islands > 1 ? island.first : run.first;
        const uint32_t count = (
            cfg.islands > 1 ? island.count - cfg.links + 1 : run.count
        );
        seen.checks++;
        std::vector<uint32_t> first(4 * count);
        bool idle = true;
        for (uint32_t k = 0; k < count; k++) {
            for (uint32_t w = 0; w < 4; w++) {
                first[4 * k + w] = disp_word(kDispLines + 16 * (from + k) + 4 * w);
            }
            const uint32_t state = first[4 * k + KM_MESSAGES_LINE_STATE];
            if (first[4 * k + KM_MESSAGES_LINE_RUN] != island.messages_sequence) {
                idle = false;
            } else if (state == KM_MESSAGES_GAVE_UP) {
                seen.gave = from + k + 1;
                sim.timed_out = true;
                stop_all();
                return;
            } else if (state != KM_MESSAGES_IDLE) {
                idle = false;
            }
        }
        if (!idle) {
            return;
        }
        yield();  // the second pass starts after the first has finished
        uint64_t sent = 0, consumed = 0;
        for (uint32_t k = 0; k < count; k++) {
            for (uint32_t w = 0; w < 4; w++) {
                if (
                    disp_word(kDispLines + 16 * (from + k) + 4 * w) != first[4 * k + w]
                ) {
                    return;
                }
            }
            sent += first[4 * k + KM_MESSAGES_LINE_SENT];
            consumed += first[4 * k + KM_MESSAGES_LINE_CONSUMED];
        }
        if (sent != consumed) {
            return;
        }
        seen.quiet_at = clock;
        seen.sent = sent;
        Job end;
        end.handler = KM_HANDLER_MESSAGES_END;
        end.first = run.first;
        end.count = run.count;
        end.a[0] = island.messages_sequence;
        jobs.insert(jobs.begin() + next, end);  // before what waits for the run
        if (&island == &islands[0]) {
            sim.cfg.jobs.insert(
                sim.cfg.jobs.begin() + next, end
            );  // the checks read the groups from here
        }
        island.jobs->insert(island.jobs->begin() + next, JobResult{});
        island.messages_ended = true;
    }

}  // namespace kmsim
