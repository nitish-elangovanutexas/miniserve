// Random arrivals, cancellations, pauses and memory pressure against the fake
// backend, with and without speculative decoding: every accepted request ends
// exactly once with the tokens it would have produced alone, no block leaks,
// and every step stays within budget.

#include <gtest/gtest.h>
#include <rapidcheck.h>
#include <rapidcheck/gtest.h>

#include <algorithm>
#include <map>
#include <vector>

#include "fake_backend.hpp"
#include "miniserve/sched/scheduler.hpp"

namespace miniserve {
namespace {

using testing::Expected;
using testing::FakeBackend;
using testing::greedy_continuation;

struct Live {
    Expected want;
    std::vector<TokenId> got;
    bool paused = false;
};

RC_GTEST_PROP(SchedulerProperty, EveryRequestEndsOnceWithItsOwnTokens, ()) {
    const std::size_t block_tokens = *rc::gen::inRange<std::size_t>(1, 6);
    const std::size_t num_blocks = *rc::gen::inRange<std::size_t>(8, 40);
    // 0: no draft. Otherwise the draft disagrees on about one history in
    // `wrong_one_in`, or never.
    const std::size_t draft_tokens = *rc::gen::inRange<std::size_t>(0, 5);
    const auto wrong_one_in = *rc::gen::inRange<std::uint64_t>(0, 5);
    SchedulerOptions options{.num_blocks = num_blocks,
                             .block_tokens = block_tokens,
                             .max_running = *rc::gen::inRange<std::size_t>(1, 6),
                             .step_tokens = *rc::gen::inRange<std::size_t>(1, 24),
                             .prefill_chunk = *rc::gen::inRange<std::size_t>(1, 12),
                             .max_waiting = *rc::gen::inRange<std::size_t>(1, 6),
                             .reserve_blocks = *rc::gen::inRange<std::size_t>(0, num_blocks / 2),
                             .quantum_tokens = *rc::gen::inRange<std::size_t>(1, 16),
                             .aging_seconds = static_cast<double>(*rc::gen::inRange(1, 50)),
                             .prefix_caching = *rc::gen::arbitrary<bool>()};
    FakeBackend backend;
    FakeBackend draft;
    draft.set_wrong_one_in(wrong_one_in);
    if (draft_tokens != 0) {
        options.draft_tokens = draft_tokens;
        options.step_tokens = std::max(options.step_tokens, draft_tokens + 1);
    }
    Scheduler scheduler(backend, options, draft_tokens != 0 ? &draft : nullptr);
    std::map<RequestId, Live> live;
    double now = 0;

    const auto step = [&] {
        for (const Event& event : scheduler.step(now)) {
            const auto found = live.find(event.id);
            RC_ASSERT(found != live.end());  // nothing after the end
            Live& request = found->second;
            RC_ASSERT(!request.paused);
            if (event.token) {
                request.got.push_back(*event.token);
            }
            RC_ASSERT(request.got.size() <= request.want.tokens.size());
            RC_ASSERT(
                std::equal(request.got.begin(), request.got.end(), request.want.tokens.begin()));
            if (event.finish != Finish::kNone) {
                RC_ASSERT(request.got == request.want.tokens);
                RC_ASSERT((event.finish == Finish::kEndOfSequence) == request.want.ends_with_eos);
                live.erase(found);
            }
        }
        RC_ASSERT(scheduler.stats().running <= options.max_running);
        now += 1;
    };
    const auto pick = [&] {
        auto it = live.begin();
        std::advance(
            it, *rc::gen::inRange<std::ptrdiff_t>(0, static_cast<std::ptrdiff_t>(live.size())));
        return it;
    };

    const std::size_t operations = *rc::gen::inRange<std::size_t>(1, 120);
    for (std::size_t i = 0; i < operations; ++i) {
        const int operation = *rc::gen::weightedElement<int>({{4, 0}, {8, 1}, {1, 2}, {1, 3}});
        if (operation == 0) {
            // A few shared openings, so that prefixes repeat.
            const TokenId opening = *rc::gen::inRange<TokenId>(1, 4);
            const std::size_t shared = *rc::gen::inRange<std::size_t>(0, 20);
            std::vector<TokenId> prompt;
            for (std::size_t k = 0; k < shared; ++k) {
                prompt.push_back(
                    static_cast<TokenId>(1 + (static_cast<std::size_t>(opening) * 11 + k) % 63));
            }
            const auto tail = *rc::gen::container<std::vector<TokenId>>(
                *rc::gen::inRange<std::size_t>(1, 10), rc::gen::inRange<TokenId>(1, 64));
            prompt.insert(prompt.end(), tail.begin(), tail.end());
            const std::size_t max_new = *rc::gen::inRange<std::size_t>(1, 30);
            const bool ignore_eos = *rc::gen::arbitrary<bool>();
            RequestId id = 0;
            const Admission admission =
                scheduler.submit({.client = *rc::gen::inRange<std::uint64_t>(0, 3),
                                  .prompt = prompt,
                                  .max_new_tokens = max_new,
                                  .sampling = {.temperature = 0.0F},
                                  .ignore_eos = ignore_eos},
                                 now, id);
            if (admission == Admission::kAccepted) {
                live[id] = {greedy_continuation(prompt, max_new, ignore_eos), {}, false};
            } else if (admission == Admission::kTooLarge) {
                RC_ASSERT((prompt.size() + max_new - 1 + block_tokens - 1) / block_tokens >
                          num_blocks);
            } else {
                RC_ASSERT(admission == Admission::kQueueFull);
            }
        } else if (operation == 1) {
            step();
        } else if (operation == 2 && !live.empty()) {
            const auto it = pick();
            RC_ASSERT(scheduler.cancel(it->first));
            live.erase(it);
        } else if (operation == 3 && !live.empty()) {
            const auto it = pick();
            it->second.paused = !it->second.paused;
            scheduler.set_paused(it->first, it->second.paused);
        }
    }

    // Everything left must finish once nobody is paused.
    for (auto& [id, request] : live) {
        request.paused = false;
        scheduler.set_paused(id, false);
    }
    for (int i = 0; i < 20000 && !live.empty(); ++i) {
        RC_ASSERT(scheduler.has_work());
        step();
    }
    RC_ASSERT(live.empty());
    RC_ASSERT(!scheduler.has_work());
    RC_ASSERT(scheduler.cache().available_blocks() == scheduler.cache().capacity());
    RC_ASSERT(scheduler.stats().waiting == 0U);
    RC_ASSERT(scheduler.stats().running == 0U);
    for (const std::size_t tokens : backend.step_tokens()) {
        RC_ASSERT(tokens <= options.step_tokens);
    }
    RC_CLASSIFY(scheduler.stats().preemptions > 0, "preempted");
    RC_CLASSIFY(scheduler.stats().accepted_tokens > 0, "kept a draft token");
    RC_CLASSIFY(scheduler.stats().accepted_tokens < scheduler.stats().drafted_tokens,
                "rejected a draft token");
    RC_CLASSIFY(scheduler.stats().prefix_reused_tokens > 0, "reused a prefix");
}

}  // namespace
}  // namespace miniserve
