// Speculative decoding. The statistical tests use fixed seeds, so they are
// deterministic; their thresholds are far out in the tail of the chi-squared
// distribution, so a correct rule passes for almost any choice of seeds.

#include "miniserve/spec/speculative.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "fake_backend.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/kvcache/kv_cache.hpp"
#include "miniserve/sched/scheduler.hpp"

namespace miniserve {
namespace {

using testing::FakeBackend;

// The value chi-squared exceeds about once in a million tries (Wilson-Hilferty).
double chi_squared_limit(std::size_t degrees) {
    const auto k = static_cast<double>(degrees);
    const double z = 4.753;
    const double term = 1 - (2 / (9 * k)) + (z * std::sqrt(2 / (9 * k)));
    return k * term * term * term;
}

double chi_squared(const std::vector<std::size_t>& seen, const std::vector<double>& expected) {
    double samples = 0;
    for (const std::size_t n : seen) {
        samples += static_cast<double>(n);
    }
    double statistic = 0;
    for (std::size_t i = 0; i < seen.size(); ++i) {
        const double mean = expected[i] * samples;
        const double off = static_cast<double>(seen[i]) - mean;
        statistic += off * off / mean;
    }
    return statistic;
}

TEST(Speculative, TheTokenThatComesOutFollowsTheTarget) {
    // Token 3 is one the draft never proposes, token 4 one the target dislikes.
    const std::vector<TokenProbability> target = {
        {0, 0.40F}, {1, 0.25F}, {3, 0.20F}, {2, 0.10F}, {4, 0.05F}};
    const std::vector<TokenProbability> draft = {{4, 0.45F}, {1, 0.30F}, {2, 0.20F}, {0, 0.05F}};
    std::vector<std::size_t> seen(5, 0);
    std::size_t kept = 0;
    Rng rng(11);
    constexpr std::size_t kSamples = 200'000;
    for (std::size_t i = 0; i < kSamples; ++i) {
        const TokenId proposed = draw(draft, rng.uniform());
        const auto other = spec::verify(target, draft, proposed, rng);
        kept += other ? 0U : 1U;
        ++seen[static_cast<std::size_t>(other.value_or(proposed))];
    }
    EXPECT_LT(chi_squared(seen, {0.40, 0.25, 0.10, 0.20, 0.05}), chi_squared_limit(4));
    // As often as the two distributions overlap: 0.05 + 0.25 + 0.10 + 0.05.
    EXPECT_NEAR(static_cast<double>(kept) / kSamples, 0.45, 0.01);
}

TEST(Speculative, GreedyKeepsOnlyTheSameToken) {
    const std::vector<TokenProbability> target = {{7, 1.0F}};
    const std::vector<TokenProbability> wrong = {{8, 1.0F}};
    Rng rng(1);
    for (int i = 0; i < 1000; ++i) {
        EXPECT_FALSE(spec::verify(target, target, 7, rng));
        EXPECT_EQ(spec::verify(target, wrong, 8, rng), 7);
    }
}

struct Outcome {
    std::vector<std::vector<TokenId>> tokens;
    SchedulerStats stats;
};

Outcome schedule(Backend& target, Backend* draft, const std::vector<Request>& requests,
                 SchedulerOptions options) {
    options.max_waiting = requests.size();
    Scheduler scheduler(target, options, draft);
    std::map<RequestId, std::size_t> index;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        RequestId id = 0;
        EXPECT_EQ(scheduler.submit(requests[i], 0, id), Admission::kAccepted);
        index.emplace(id, i);
    }
    Outcome run;
    run.tokens.resize(requests.size());
    for (int step = 0; step < 1'000'000 && scheduler.has_work(); ++step) {
        for (const Event& event : scheduler.step(0)) {
            if (event.token) {
                run.tokens[index.at(event.id)].push_back(*event.token);
            }
        }
    }
    EXPECT_FALSE(scheduler.has_work());
    EXPECT_EQ(scheduler.cache().available_blocks(), scheduler.cache().capacity());
    run.stats = scheduler.stats();
    return run;
}

std::vector<Request> greedy_requests(std::size_t count, std::size_t max_new) {
    std::vector<Request> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i].client = i % 2;
        for (std::size_t n = 0; n < 3 + (i * 5); ++n) {
            out[i].prompt.push_back(static_cast<TokenId>(1 + ((n + (i % 3)) % 60)));
        }
        out[i].max_new_tokens = max_new;
        out[i].sampling.temperature = 0;
        out[i].ignore_eos = true;
    }
    return out;
}

TEST(SpeculativeScheduler, GreedyOutputDoesNotDependOnTheDraft) {
    const std::vector<Request> requests = greedy_requests(8, 30);
    for (const std::uint64_t wrong_one_in : {0U, 1U, 2U, 5U}) {
        for (const std::size_t k : {1U, 3U, 7U}) {
            for (const std::size_t blocks : {512U, 40U}) {
                FakeBackend target;
                FakeBackend draft;
                draft.set_wrong_one_in(wrong_one_in);
                SchedulerOptions options;
                options.block_tokens = 4;
                options.num_blocks = blocks;
                options.reserve_blocks = 0;
                options.step_tokens = 24;
                options.prefill_chunk = 6;
                options.draft_tokens = k;
                const Outcome run = schedule(target, &draft, requests, options);
                for (std::size_t i = 0; i < requests.size(); ++i) {
                    const auto expected =
                        testing::greedy_continuation(requests[i].prompt, 30, true);
                    ASSERT_EQ(run.tokens[i], expected.tokens)
                        << "wrong 1 in " << wrong_one_in << ", k " << k << ", blocks " << blocks
                        << ", request " << i;
                }
                if (wrong_one_in == 0 && blocks == 512) {
                    EXPECT_EQ(run.stats.accepted_tokens, run.stats.drafted_tokens);
                    EXPECT_GT(run.stats.drafted_tokens, 0U);
                }
                if (wrong_one_in == 1) {
                    EXPECT_EQ(run.stats.accepted_tokens, 0U);
                }
                if (blocks == 40) {
                    EXPECT_GT(run.stats.preemptions, 0U);
                }
            }
        }
    }
}

TEST(SpeculativeScheduler, ADraftThatIsRightSavesTargetPasses) {
    const std::vector<Request> requests = greedy_requests(1, 41);
    FakeBackend plain;
    schedule(plain, nullptr, requests, {});
    FakeBackend target;
    FakeBackend draft;
    SchedulerOptions options;
    options.draft_tokens = 4;
    schedule(target, &draft, requests, options);
    EXPECT_EQ(plain.step_tokens().size(), 41U);
    // The prompt, then five tokens a pass: four drafted and the target's own.
    EXPECT_EQ(target.step_tokens().size(), 9U);
}

// Four decodes that draft three tokens each would fill a step of 16 by
// themselves, and a new prompt would wait for one of them to finish.
TEST(SpeculativeScheduler, DecodesLeaveWaitingPromptsAShareOfTheStep) {
    FakeBackend target;
    FakeBackend draft;
    SchedulerOptions options;
    options.num_blocks = 128;
    options.block_tokens = 4;
    options.step_tokens = 16;
    options.draft_tokens = 3;
    Scheduler scheduler(target, options, &draft);
    const auto submit = [&](std::vector<TokenId> prompt, std::size_t max_new) {
        RequestId id = 0;
        EXPECT_EQ(scheduler.submit({.prompt = std::move(prompt),
                                    .max_new_tokens = max_new,
                                    .sampling = {.temperature = 0},
                                    .ignore_eos = true},
                                   0, id),
                  Admission::kAccepted);
        return id;
    };
    for (TokenId i = 1; i <= 4; ++i) {
        submit({i, 2, 3}, 200);
    }
    for (int step = 0; step < 4; ++step) {
        scheduler.step(0);
    }
    const RequestId late = submit(std::vector<TokenId>(40, 7), 1);
    int steps = 0;
    for (bool answered = false; !answered && steps < 100; ++steps) {
        for (const Event& event : scheduler.step(0)) {
            answered = answered || event.id == late;
        }
    }
    // A quarter of 16 is 4 tokens a step: 10 steps for the prompt's 40.
    EXPECT_LE(steps, 11);
}

// Blocks filled by drafted tokens must be listed under the tokens they hold.
TEST(SpeculativeScheduler, LaterRequestsReuseWhatWasGeneratedSpeculatively) {
    FakeBackend target;
    FakeBackend draft;
    draft.set_wrong_one_in(4);
    SchedulerOptions options;
    options.block_tokens = 4;
    Scheduler scheduler(target, options, &draft);
    const auto run = [&](const std::vector<TokenId>& prompt) {
        RequestId id = 0;
        EXPECT_EQ(scheduler.submit({.prompt = prompt,
                                    .max_new_tokens = 40,
                                    .sampling = {.temperature = 0},
                                    .ignore_eos = true},
                                   0, id),
                  Admission::kAccepted);
        std::vector<TokenId> out;
        while (scheduler.has_work()) {
            for (const Event& event : scheduler.step(0)) {
                if (event.token) {
                    out.push_back(*event.token);
                }
            }
        }
        return out;
    };
    std::vector<TokenId> history = {5, 6, 7, 8, 9};
    const std::vector<TokenId> first = run(history);
    history.insert(history.end(), first.begin(), first.end());
    EXPECT_EQ(run(history), testing::greedy_continuation(history, 40, true).tokens);
    // Everything of the first request but its last, partly filled, blocks.
    EXPECT_GE(scheduler.stats().prefix_reused_tokens, history.size() - 8);
}

TEST(SpeculativeScheduler, SampledOutputDoesNotDependOnWhatElseRuns) {
    std::vector<Request> requests = greedy_requests(8, 40);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        requests[i].sampling.temperature = 1;
        requests[i].sampling.repetition_penalty = 1.3F;
        requests[i].sampling.seed = 100 + i;
    }
    const auto run = [&](const std::vector<Request>& some, SchedulerOptions options) {
        FakeBackend target;
        FakeBackend draft;
        target.set_soft();
        draft.set_soft(5);
        options.block_tokens = 4;
        options.draft_tokens = 3;
        options.reserve_blocks = 0;
        return schedule(target, &draft, some, options);
    };
    const Outcome together = run(requests, {});
    SchedulerOptions tight;
    tight.num_blocks = 24;  // barely more than the longest request needs
    tight.step_tokens = 9;
    tight.prefill_chunk = 5;
    const Outcome squeezed = run(requests, tight);
    EXPECT_GT(squeezed.stats.preemptions, 0U);
    EXPECT_EQ(squeezed.tokens, together.tokens);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        EXPECT_EQ(run({requests[i]}, {}).tokens[0], together.tokens[i]) << i;
    }
    EXPECT_GT(together.stats.accepted_tokens, 0U);
    EXPECT_LT(together.stats.accepted_tokens, together.stats.drafted_tokens);
}

// The joint distribution of the first three decoded tokens, speculatively
// sampled, against its exact value from the target model alone.
TEST(SpeculativeScheduler, SampledOutputFollowsTheTargetsDistribution) {
    constexpr std::size_t kVocab = 5;
    const std::vector<TokenId> prompt = {1, 2, 3};
    SamplingParams sampling;
    sampling.temperature = 0.8F;

    // Token 0 comes from the prompt's own logits; 1 to 3 are decoded.
    std::vector<double> expected(kVocab * kVocab * kVocab * kVocab, 0);
    FakeBackend exact(kVocab);
    exact.set_soft();
    const auto probabilities = [&](const std::vector<TokenId>& history) {
        exact.reset_kv(1, 16);
        const std::vector<BlockId> blocks = {0};
        std::vector<float> logits(kVocab);
        const SequenceBatch batch{blocks, 0, history, 1};
        exact.forward({&batch, 1}, logits);
        std::vector<double> out(kVocab, 0);
        for (const TokenProbability& p : Sampler(sampling).distribution(logits)) {
            out[static_cast<std::size_t>(p.token)] = static_cast<double>(p.probability);
        }
        return out;
    };
    for (std::size_t cell = 0; cell < expected.size(); ++cell) {
        std::vector<TokenId> history = prompt;
        double p = 1;
        std::size_t rest = cell;
        for (int i = 0; i < 4; ++i) {
            const auto token = static_cast<TokenId>(rest % kVocab);
            rest /= kVocab;
            p *= probabilities(history)[static_cast<std::size_t>(token)];
            history.push_back(token);
        }
        expected[cell] = p;
    }

    constexpr std::size_t kSamples = 60'000;
    std::vector<Request> requests(kSamples);
    for (std::size_t i = 0; i < kSamples; ++i) {
        requests[i].prompt = prompt;
        requests[i].max_new_tokens = 4;
        requests[i].sampling = sampling;
        requests[i].sampling.seed = i;
        requests[i].ignore_eos = true;
    }
    FakeBackend target(kVocab);
    FakeBackend draft(kVocab);
    target.set_soft();
    draft.set_soft(9);
    SchedulerOptions options;
    options.draft_tokens = 2;
    const Outcome run = schedule(target, &draft, requests, options);
    std::vector<std::size_t> seen(expected.size(), 0);
    for (const std::vector<TokenId>& tokens : run.tokens) {
        ASSERT_EQ(tokens.size(), 4U);
        std::size_t cell = 0;
        for (std::size_t i = 4; i > 0; --i) {
            cell = (cell * kVocab) + static_cast<std::size_t>(tokens[i - 1]);
        }
        ++seen[cell];
    }
    EXPECT_LT(chi_squared(seen, expected), chi_squared_limit(expected.size() - 1));
    // The draft is wrong often enough for the test to exercise rejection.
    EXPECT_LT(run.stats.accepted_tokens * 10, run.stats.drafted_tokens * 9);
    EXPECT_GT(run.stats.accepted_tokens, 0U);
}

TEST(KvCacheSetTokens, CorrectsOnlyWhatIsNotPublished) {
    FakeBackend backend;
    KvCache cache(backend, 8, 4);
    const SequenceId sequence = cache.create();
    ASSERT_TRUE(cache.append(sequence, std::vector<TokenId>(10, 1)));
    cache.publish(sequence);  // the first 8 positions
    const std::vector<TokenId> two = {2, 3};
    cache.set_tokens(sequence, 8, two);
    EXPECT_EQ(cache.tokens(sequence)[8], 2);
    EXPECT_EQ(cache.tokens(sequence)[9], 3);
    EXPECT_THROW(cache.set_tokens(sequence, 7, two), Error);
    EXPECT_THROW(cache.set_tokens(sequence, 9, two), Error);
    EXPECT_THROW(cache.set_tokens(sequence, 11, {}), Error);
}

}  // namespace
}  // namespace miniserve
