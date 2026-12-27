#include "miniserve/sched/scheduler.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <vector>

#include "fake_backend.hpp"
#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

using testing::FakeBackend;
using testing::greedy_continuation;

SchedulerOptions small_options() {
    return {.num_blocks = 32,
            .block_tokens = 4,
            .max_running = 4,
            .step_tokens = 16,
            .prefill_chunk = 8,
            .max_waiting = 8,
            .reserve_blocks = 2,
            .quantum_tokens = 8,
            .aging_seconds = 1000.0};
}

std::vector<TokenId> prompt_of(std::size_t length, TokenId first) {
    std::vector<TokenId> out(length);
    for (std::size_t i = 0; i < length; ++i) {
        out[i] = static_cast<TokenId>(1 + (static_cast<std::size_t>(first) + 7 * i) % 63);
    }
    return out;
}

Request request_of(std::vector<TokenId> prompt, std::size_t max_new, std::uint64_t client = 0) {
    return {.client = client,
            .prompt = std::move(prompt),
            .max_new_tokens = max_new,
            .sampling = {.temperature = 0.0F},
            .ignore_eos = true};
}

RequestId submit(Scheduler& scheduler, Request request, double now = 0) {
    RequestId id = 0;
    EXPECT_EQ(scheduler.submit(std::move(request), now, id), Admission::kAccepted);
    return id;
}

struct Outcome {
    std::vector<TokenId> tokens;
    Finish finish = Finish::kNone;
    std::size_t first_step = 0;  // the step that produced the first token
    std::size_t last_step = 0;   // and the last
};

// Steps until idle, collecting each request's output.
std::map<RequestId, Outcome> drain(Scheduler& scheduler, std::size_t limit = 10000) {
    std::map<RequestId, Outcome> out;
    for (std::size_t step = 1; scheduler.has_work() && step <= limit; ++step) {
        for (const Event& event : scheduler.step(0)) {
            Outcome& outcome = out[event.id];
            EXPECT_EQ(outcome.finish, Finish::kNone) << "output after the end";
            if (event.token) {
                if (outcome.tokens.empty()) {
                    outcome.first_step = step;
                }
                outcome.tokens.push_back(*event.token);
                outcome.last_step = step;
            }
            outcome.finish = event.finish;
        }
    }
    EXPECT_FALSE(scheduler.has_work()) << "did not drain";
    return out;
}

void expect_no_blocks_in_use(const Scheduler& scheduler) {
    EXPECT_EQ(scheduler.cache().available_blocks(), scheduler.cache().capacity());
    EXPECT_EQ(scheduler.stats().running, 0U);
    EXPECT_EQ(scheduler.stats().waiting, 0U);
}

TEST(Scheduler, GeneratesTheSameTokensForOneOrManyRequests) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());
    std::map<RequestId, std::vector<TokenId>> want;
    for (TokenId i = 0; i < 6; ++i) {
        const auto prompt = prompt_of(5 + 3 * static_cast<std::size_t>(i), i);
        const RequestId id = submit(scheduler, request_of(prompt, 9));
        want[id] = greedy_continuation(prompt, 9, true).tokens;
    }
    const auto got = drain(scheduler);
    for (const auto& [id, tokens] : want) {
        EXPECT_EQ(got.at(id).tokens, tokens) << id;
        EXPECT_EQ(got.at(id).finish, Finish::kLength) << id;
    }
    expect_no_blocks_in_use(scheduler);
}

TEST(Scheduler, KeepsEveryStepWithinTheTokenBudget) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());
    for (TokenId i = 0; i < 4; ++i) {
        submit(scheduler, request_of(prompt_of(20, i), 4));
    }
    drain(scheduler);
    EXPECT_LE(*std::max_element(backend.step_tokens().begin(), backend.step_tokens().end()), 16U);
    EXPECT_EQ(*std::max_element(backend.step_tokens().begin(), backend.step_tokens().end()), 16U);
}

// A long prompt arriving while another request generates does not stop it: the
// decode goes first and the prompt takes the rest of each step.
TEST(Scheduler, LongPromptsDoNotStallDecodes) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 128;
    options.prefill_chunk = options.step_tokens;  // a prompt could take a whole step
    Scheduler scheduler(backend, options);
    const RequestId decoding = submit(scheduler, request_of(prompt_of(4, 1), 40));
    scheduler.step(0);
    submit(scheduler, request_of(prompt_of(200, 2), 1));
    for (int step = 0; step < 20; ++step) {
        const auto events = scheduler.step(0);
        EXPECT_TRUE(
            std::any_of(events.begin(), events.end(),
                        [&](const Event& e) { return e.id == decoding && e.token.has_value(); }))
            << "step " << step;
    }
    drain(scheduler);
}

TEST(Scheduler, PreemptsTheYoungestAndStillGetsItRight) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 10;  // 40 tokens for requests that want 30 each
    options.reserve_blocks = 0;
    Scheduler scheduler(backend, options);
    const auto first = prompt_of(6, 1);
    const auto second = prompt_of(6, 2);
    const auto third = prompt_of(6, 3);
    const RequestId a = submit(scheduler, request_of(first, 24));
    const RequestId b = submit(scheduler, request_of(second, 24));
    const RequestId c = submit(scheduler, request_of(third, 24));
    const auto got = drain(scheduler);
    EXPECT_GT(scheduler.stats().preemptions, 0U);
    // Three prompts of 6 tokens, however often they came back.
    EXPECT_EQ(scheduler.stats().prefix_lookup_tokens, 18U);
    // The oldest is never the one to give way: a token every step, start to end.
    EXPECT_EQ(got.at(a).last_step - got.at(a).first_step, 23U);
    EXPECT_EQ(got.at(a).tokens, greedy_continuation(first, 24, true).tokens);
    EXPECT_EQ(got.at(b).tokens, greedy_continuation(second, 24, true).tokens);
    EXPECT_EQ(got.at(c).tokens, greedy_continuation(third, 24, true).tokens);
    expect_no_blocks_in_use(scheduler);
}

TEST(Scheduler, ReportsEndOfSequenceWithoutAToken) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());
    // Find a prompt whose continuation reaches token 0, the fake's end token.
    std::vector<TokenId> prompt;
    testing::Expected want;
    for (TokenId i = 0; !want.ends_with_eos; ++i) {
        prompt = {static_cast<TokenId>(1 + i % 63), static_cast<TokenId>(1 + i / 63)};
        want = greedy_continuation(prompt, 30, false);
    }
    Request request = request_of(prompt, 30);
    request.ignore_eos = false;
    const RequestId id = submit(scheduler, std::move(request));
    const auto got = drain(scheduler);
    EXPECT_EQ(got.at(id).tokens, want.tokens);
    EXPECT_EQ(got.at(id).finish, Finish::kEndOfSequence);
    expect_no_blocks_in_use(scheduler);
}

TEST(Scheduler, RejectsWhatCanNeverRunAndBoundsTheQueue) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());  // 128 tokens of KV
    EXPECT_EQ(scheduler.max_request_tokens(), 129U);
    RequestId id = 0;
    EXPECT_EQ(scheduler.submit(request_of({}, 4), 0, id), Admission::kInvalid);
    EXPECT_EQ(scheduler.submit(request_of({64}, 4), 0, id), Admission::kInvalid);
    EXPECT_EQ(scheduler.submit(request_of({-1}, 4), 0, id), Admission::kInvalid);
    EXPECT_EQ(scheduler.submit(request_of({1}, 0), 0, id), Admission::kInvalid);
    Request bad = request_of({1}, 1);
    bad.sampling.top_p = 0.0F;
    EXPECT_EQ(scheduler.submit(bad, 0, id), Admission::kInvalid);
    EXPECT_EQ(scheduler.submit(request_of(prompt_of(100, 1), 30), 0, id), Admission::kTooLarge);
    EXPECT_EQ(scheduler.submit(request_of(prompt_of(4, 1), 600), 0, id), Admission::kTooLarge);
    // Exactly the pool: the last token generated is never written.
    EXPECT_EQ(scheduler.submit(request_of(prompt_of(100, 1), 29), 0, id), Admission::kAccepted);
    for (int i = 1; i < 8; ++i) {
        submit(scheduler, request_of(prompt_of(4, 1), 2));
    }
    EXPECT_EQ(scheduler.submit(request_of(prompt_of(4, 1), 2), 0, id), Admission::kQueueFull);
    EXPECT_EQ(scheduler.stats().rejected, 8U);
    drain(scheduler);
    expect_no_blocks_in_use(scheduler);
}

TEST(Scheduler, CancellingFreesBlocksAtOnce) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());
    const RequestId running = submit(scheduler, request_of(prompt_of(12, 1), 20));
    scheduler.step(0);
    scheduler.step(0);
    const RequestId waiting = submit(scheduler, request_of(prompt_of(12, 2), 20));
    EXPECT_TRUE(scheduler.cancel(waiting));
    EXPECT_TRUE(scheduler.cancel(running));
    EXPECT_FALSE(scheduler.cancel(running));
    EXPECT_FALSE(scheduler.cancel(9999));
    EXPECT_FALSE(scheduler.has_work());
    expect_no_blocks_in_use(scheduler);
}

TEST(Scheduler, PausedRequestsComputeNothingAndGiveUpBlocksWhenNeeded) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 10;
    options.reserve_blocks = 0;
    Scheduler scheduler(backend, options);
    const auto first = prompt_of(16, 1);
    const RequestId paused = submit(scheduler, request_of(first, 8));
    scheduler.step(0);
    scheduler.step(0);
    scheduler.set_paused(paused, true);
    EXPECT_FALSE(scheduler.has_work());
    EXPECT_TRUE(scheduler.step(0).empty());
    // Needs 9 of the 10 blocks, so the paused request has to give its own back.
    const auto second = prompt_of(30, 2);
    const RequestId other = submit(scheduler, request_of(second, 4));
    auto got = drain(scheduler);
    EXPECT_EQ(got.at(other).tokens, greedy_continuation(second, 4, true).tokens);
    EXPECT_GT(scheduler.stats().preemptions, 0U);
    scheduler.set_paused(paused, false);
    const auto rest = drain(scheduler);
    auto tokens = got[paused].tokens;
    tokens.insert(tokens.end(), rest.at(paused).tokens.begin(), rest.at(paused).tokens.end());
    // The tokens from the two steps before pausing were not collected.
    const auto want = greedy_continuation(first, 8, true).tokens;
    ASSERT_LE(tokens.size(), want.size());
    EXPECT_TRUE(std::equal(tokens.rbegin(), tokens.rend(), want.rbegin()));
    expect_no_blocks_in_use(scheduler);
}

// One client queues many requests, then another sends one. Turns alternate, so
// the newcomer does not wait behind the whole queue.
TEST(Scheduler, SharesAdmissionBetweenClients) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.max_running = 1;
    options.max_waiting = 32;
    Scheduler scheduler(backend, options);
    std::vector<RequestId> flood;
    flood.reserve(10);
    for (TokenId i = 0; i < 10; ++i) {
        flood.push_back(submit(scheduler, request_of(prompt_of(8, i), 4, /*client=*/1)));
    }
    const RequestId single = submit(scheduler, request_of(prompt_of(8, 40), 4, /*client=*/2));
    const auto got = drain(scheduler);
    const auto earlier = std::count_if(flood.begin(), flood.end(), [&](RequestId id) {
        return got.at(id).first_step < got.at(single).first_step;
    });
    EXPECT_LE(earlier, 1);
}

// A client with long prompts gets fewer turns than one with short prompts, in
// proportion, and still gets them.
TEST(Scheduler, ChargesClientsByPromptLength) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 128;
    options.max_running = 1;
    options.max_waiting = 64;
    Scheduler scheduler(backend, options);
    std::vector<RequestId> long_ones;
    std::vector<RequestId> short_ones;
    long_ones.reserve(4);
    short_ones.reserve(16);
    for (TokenId i = 0; i < 4; ++i) {
        long_ones.push_back(submit(scheduler, request_of(prompt_of(64, i), 1, 1)));
    }
    for (TokenId i = 0; i < 16; ++i) {
        short_ones.push_back(submit(scheduler, request_of(prompt_of(8, i), 1, 2)));
    }
    const auto got = drain(scheduler);
    const std::size_t first_long = got.at(long_ones.front()).first_step;
    const auto before = std::count_if(short_ones.begin(), short_ones.end(), [&](RequestId id) {
        return got.at(id).first_step < first_long;
    });
    // 64 tokens at a quantum of 8 is eight rounds, one short request each.
    EXPECT_GE(before, 6);
    EXPECT_LE(before, 9);
}

TEST(Scheduler, AgingOverridesFairness) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 128;
    options.max_running = 1;
    options.max_waiting = 64;
    options.aging_seconds = 5.0;
    Scheduler scheduler(backend, options);
    const RequestId old = submit(scheduler, request_of(prompt_of(64, 1), 1, 1), 0.0);
    const RequestId young = submit(scheduler, request_of(prompt_of(8, 2), 1, 2), 9.0);
    std::vector<RequestId> order;
    while (scheduler.has_work()) {
        for (const Event& event : scheduler.step(10.0)) {
            order.push_back(event.id);
        }
    }
    EXPECT_EQ(order, (std::vector<RequestId>{old, young}));
}

// Under load every request that is waiting is soon old. Turns must go on being
// taken, or fairness stops exactly when it is needed.
TEST(Scheduler, KeepsTakingTurnsWhenEveryRequestHasAged) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.num_blocks = 128;
    options.max_running = 1;
    options.max_waiting = 64;
    options.aging_seconds = 5.0;
    Scheduler scheduler(backend, options);
    std::vector<RequestId> flood;
    flood.reserve(8);
    for (TokenId i = 0; i < 8; ++i) {
        flood.push_back(submit(scheduler, request_of(prompt_of(8, i), 1, /*client=*/1)));
    }
    const RequestId single = submit(scheduler, request_of(prompt_of(8, 40), 1, /*client=*/2));
    std::vector<RequestId> order;
    while (scheduler.has_work()) {
        for (const Event& event : scheduler.step(100.0)) {
            order.push_back(event.id);
        }
    }
    ASSERT_EQ(order.size(), 9U);
    EXPECT_EQ(order.front(), flood.front());  // the oldest still goes first
    EXPECT_LE(std::find(order.begin(), order.end(), single) - order.begin(), 3);
}

TEST(Scheduler, ReusesTheSharedStartOfPrompts) {
    FakeBackend backend;
    Scheduler scheduler(backend, small_options());
    auto first = prompt_of(16, 1);
    auto second = first;
    first.push_back(5);
    second.push_back(6);
    submit(scheduler, request_of(first, 2));
    drain(scheduler);
    const RequestId id = submit(scheduler, request_of(second, 2));
    const auto got = drain(scheduler);
    EXPECT_EQ(got.at(id).tokens, greedy_continuation(second, 2, true).tokens);
    EXPECT_EQ(scheduler.stats().prefix_reused_tokens, 16U);
}

TEST(Scheduler, RejectsImpossibleOptions) {
    FakeBackend backend;
    SchedulerOptions options = small_options();
    options.reserve_blocks = options.num_blocks;
    EXPECT_THROW(Scheduler(backend, options), Error);
    options = small_options();
    options.step_tokens = 0;
    EXPECT_THROW(Scheduler(backend, options), Error);
}

}  // namespace
}  // namespace miniserve
