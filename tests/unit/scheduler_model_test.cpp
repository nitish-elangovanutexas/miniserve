// The scheduler on the real CPU backend: what a request gets must not depend on
// what runs beside it, how its prompt is chunked, whether it reused a cached
// prefix or how often it was preempted.

#include <gtest/gtest.h>

#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/generate.hpp"
#include "miniserve/runtime/thread_pool.hpp"
#include "miniserve/sched/scheduler.hpp"
#include "test_model.hpp"

namespace miniserve {
namespace {

constexpr testing::TinyModelSpec kSpec{};
constexpr std::size_t kNewTokens = 24;

std::unique_ptr<CpuBackend> backend_with(std::string_view kernels, ThreadPool* pool,
                                         const testing::TinyModelSpec& spec = kSpec) {
    const testing::TempDir dir;
    testing::write_tiny_model(dir, spec);
    return std::make_unique<CpuBackend>(ModelFile(dir.path()),
                                        make_kernels(kernels, {.pool = pool}));
}

struct Case {
    std::vector<TokenId> prompt;
    SamplingParams sampling;
};

// Prompts with a long common prefix and some without, half of them sampled: a
// high temperature makes the draw sensitive to every bit of the logits.
std::vector<Case> cases() {
    Rng rng(7);
    const auto token = [&] { return static_cast<TokenId>(1 + (rng.next() % (kSpec.vocab - 1))); };
    std::vector<TokenId> shared(37);
    for (TokenId& t : shared) {
        t = token();
    }
    std::vector<Case> out(10);
    for (std::size_t i = 0; i < out.size(); ++i) {
        if (i % 3 != 0) {
            out[i].prompt = shared;
        }
        for (std::size_t n = 1 + (i * 3); n > 0; --n) {
            out[i].prompt.push_back(token());
        }
        out[i].sampling.temperature = i % 2 == 0 ? 0.0F : 1.5F;
        out[i].sampling.seed = i;
    }
    return out;
}

struct Outcome {
    std::vector<std::vector<TokenId>> tokens;
    SchedulerStats stats;
};

Outcome schedule(Backend& backend, const SchedulerOptions& options, Backend* draft = nullptr) {
    Scheduler scheduler(backend, options, draft);
    const std::vector<Case> requests = cases();
    std::map<RequestId, std::size_t> index;
    Outcome out;
    out.tokens.resize(requests.size());
    std::size_t sent = 0;
    // One arrives every third step, so that later ones find earlier prompts cached.
    for (int step = 0; step < 100'000 && (sent < requests.size() || scheduler.has_work()); ++step) {
        if (sent < requests.size() && step % 3 == 0) {
            Request request;
            request.client = sent % 2;
            request.prompt = requests[sent].prompt;
            request.max_new_tokens = kNewTokens;
            request.sampling = requests[sent].sampling;
            request.ignore_eos = true;
            RequestId id = 0;
            EXPECT_EQ(scheduler.submit(std::move(request), 0, id), Admission::kAccepted);
            index.emplace(id, sent++);
        }
        for (const Event& event : scheduler.step(0)) {
            if (event.token) {
                out.tokens[index.at(event.id)].push_back(*event.token);
            }
        }
    }
    EXPECT_FALSE(scheduler.has_work());
    out.stats = scheduler.stats();
    return out;
}

class SchedulerModel : public ::testing::TestWithParam<std::string_view> {};

TEST_P(SchedulerModel, EveryScheduleGivesTheSameTokens) {
    ThreadPool pool(3);
    const auto backend = backend_with(GetParam(), &pool);
    const auto single = backend_with(GetParam(), nullptr);

    std::vector<std::vector<TokenId>> expected;
    for (const Case& c : cases()) {
        expected.push_back(
            generate(*single, c.prompt, {.sampling = c.sampling, .max_new_tokens = kNewTokens}));
    }
    // generate() stops at end of sequence and the scheduler here does not, so
    // compare as far as generate went.
    const auto agrees = [&](const Outcome& outcome) {
        for (std::size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(outcome.tokens[i].size(), kNewTokens) << i;
            for (std::size_t t = 0; t < expected[i].size(); ++t) {
                ASSERT_EQ(outcome.tokens[i][t], expected[i][t])
                    << "request " << i << " token " << t;
            }
        }
    };

    SchedulerOptions roomy;
    roomy.block_tokens = 4;
    roomy.num_blocks = 512;

    SchedulerOptions one_at_a_time = roomy;
    one_at_a_time.max_running = 1;
    one_at_a_time.prefix_caching = false;
    const Outcome alone = schedule(*backend, one_at_a_time);
    agrees(alone);

    const Outcome together = schedule(*backend, roomy);
    agrees(together);
    EXPECT_EQ(together.tokens, alone.tokens);

    SchedulerOptions chunked = roomy;
    chunked.prefill_chunk = 5;
    chunked.step_tokens = 13;
    const Outcome in_pieces = schedule(*backend, chunked);
    agrees(in_pieces);
    EXPECT_EQ(in_pieces.tokens, alone.tokens);

    SchedulerOptions tight = roomy;
    tight.num_blocks = 40;
    tight.reserve_blocks = 0;
    const Outcome preempted = schedule(*backend, tight);
    agrees(preempted);
    EXPECT_EQ(preempted.tokens, alone.tokens);
    EXPECT_GT(preempted.stats.preemptions, 0U);
    EXPECT_GT(preempted.stats.prefix_reused_tokens, 0U);
    EXPECT_GT(together.stats.prefix_reused_tokens, 0U);
    EXPECT_EQ(alone.stats.prefix_reused_tokens, 0U);
}

// The draft is the model itself, which is nearly always right, or an unrelated
// one, which nearly never is.
TEST_P(SchedulerModel, SpeculationKeepsGreedyOutputAndReproducesSampled) {
    ThreadPool pool(3);
    const auto backend = backend_with(GetParam(), &pool);
    const auto single = backend_with(GetParam(), nullptr);
    testing::TinyModelSpec other = kSpec;
    other.seed = kSpec.seed + 1;

    for (const testing::TinyModelSpec& spec : {kSpec, other}) {
        const auto draft = backend_with(GetParam(), &pool, spec);
        SchedulerOptions roomy;
        roomy.block_tokens = 4;
        roomy.draft_tokens = 3;
        SchedulerOptions one_at_a_time = roomy;
        one_at_a_time.max_running = 1;
        one_at_a_time.prefix_caching = false;
        const Outcome alone = schedule(*backend, one_at_a_time, draft.get());
        SchedulerOptions tight = roomy;
        tight.num_blocks = 24;  // barely more than the longest request needs
        tight.reserve_blocks = 0;
        tight.step_tokens = 13;
        tight.prefill_chunk = 5;
        const Outcome squeezed = schedule(*backend, tight, draft.get());

        EXPECT_EQ(squeezed.tokens, alone.tokens);
        EXPECT_GT(squeezed.stats.preemptions, 0U);
        EXPECT_GT(alone.stats.drafted_tokens, 0U);
        const std::vector<Case> requests = cases();
        for (std::size_t i = 0; i < requests.size(); ++i) {
            if (requests[i].sampling.temperature != 0) {
                continue;
            }
            const auto expected =
                generate(*single, requests[i].prompt,
                         {.sampling = requests[i].sampling, .max_new_tokens = kNewTokens});
            for (std::size_t t = 0; t < expected.size(); ++t) {
                ASSERT_EQ(alone.tokens[i][t], expected[t]) << "request " << i << " token " << t;
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Kernels, SchedulerModel, ::testing::ValuesIn(supported_kernels()),
                         [](const auto& param_info) { return std::string(param_info.param); });

}  // namespace
}  // namespace miniserve
