// Properties of the forward pass that need no reference implementation: a
// sequence's logits must not depend on how the work is batched or where its
// cache lives.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/kvcache/kv_cache.hpp"
#include "miniserve/model/cpu_backend.hpp"
#include "miniserve/model/generate.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/runtime/thread_pool.hpp"
#include "test_model.hpp"

namespace miniserve {
namespace {

constexpr testing::TinyModelSpec kSpec{};

std::unique_ptr<CpuBackend> tiny_backend(std::string_view kernels = "scalar",
                                         ThreadPool* pool = nullptr,
                                         const testing::TinyModelSpec& spec = kSpec) {
    const testing::TempDir dir;
    testing::write_tiny_model(dir, spec);
    return std::make_unique<CpuBackend>(ModelFile(dir.path()),
                                        make_kernels(kernels, {.pool = pool}));
}

std::vector<TokenId> tokens(std::size_t n, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<TokenId> out(n);
    for (TokenId& t : out) {
        t = static_cast<TokenId>(rng.next() % kSpec.vocab);
    }
    return out;
}

// Logits of every position of one sequence, computed in a single pass.
std::vector<float> run_alone(Backend& backend, const std::vector<TokenId>& sequence) {
    backend.reset_kv(1, sequence.size());
    const std::vector<BlockId> blocks = {0};
    std::vector<float> logits(sequence.size() * kSpec.vocab);
    const SequenceBatch batch{blocks, 0, sequence, sequence.size()};
    backend.forward({&batch, 1}, logits);
    return logits;
}

// The determinism guarantee holds for each kernel set separately.
class Forward : public ::testing::TestWithParam<std::string_view> {
protected:
    std::unique_ptr<CpuBackend> backend_ = tiny_backend(GetParam());
};

INSTANTIATE_TEST_SUITE_P(Cpu, Forward, ::testing::ValuesIn(supported_kernels()),
                         [](const auto& param_info) { return std::string(param_info.param); });

TEST_P(Forward, ChunkingDoesNotChangeAnyBit) {
    auto& backend = backend_;
    const auto sequence = tokens(23, 7);
    const auto whole = run_alone(*backend, sequence);

    for (const std::size_t chunk : {1U, 2U, 5U, 22U}) {
        backend->reset_kv(1, sequence.size());
        const std::vector<BlockId> blocks = {0};
        std::vector<float> logits(sequence.size() * kSpec.vocab);
        for (std::size_t start = 0; start < sequence.size(); start += chunk) {
            const std::size_t n = std::min<std::size_t>(chunk, sequence.size() - start);
            const SequenceBatch batch{blocks, start, std::span(sequence).subspan(start, n), n};
            backend->forward({&batch, 1},
                             std::span(logits).subspan(start * kSpec.vocab, n * kSpec.vocab));
        }
        EXPECT_EQ(logits, whole) << "chunk " << chunk;
    }
}

TEST_P(Forward, PagedAndScatteredBlocksDoNotChangeAnyBit) {
    auto& backend = backend_;
    const auto sequence = tokens(17, 3);
    const auto whole = run_alone(*backend, sequence);

    for (const std::size_t block_tokens : {1U, 3U, 4U, 16U}) {
        const std::size_t needed = (sequence.size() + block_tokens - 1) / block_tokens;
        backend->reset_kv(needed * 2, block_tokens);
        std::vector<BlockId> blocks;
        blocks.reserve(needed);
        for (std::size_t i = 0; i < needed; ++i) {
            blocks.push_back(static_cast<BlockId>(2 * (needed - 1 - i) + 1));  // odd, reversed
        }
        std::vector<float> logits(sequence.size() * kSpec.vocab);
        const SequenceBatch batch{blocks, 0, sequence, sequence.size()};
        backend->forward({&batch, 1}, logits);
        EXPECT_EQ(logits, whole) << "block " << block_tokens;
    }
}

TEST_P(Forward, BatchingDoesNotChangeAnyBit) {
    auto& backend = backend_;
    const std::vector<std::vector<TokenId>> sequences = {tokens(9, 1), tokens(1, 2), tokens(14, 3),
                                                         tokens(4, 4)};
    std::vector<std::vector<float>> alone;
    alone.reserve(sequences.size());
    for (const auto& s : sequences) {
        alone.push_back(run_alone(*backend, s));
    }

    constexpr std::size_t kBlock = 4;
    backend->reset_kv(32, kBlock);
    std::vector<std::vector<BlockId>> blocks(sequences.size());
    BlockId next = 0;
    std::vector<SequenceBatch> batch;
    std::size_t rows = 0;
    for (std::size_t s = 0; s < sequences.size(); ++s) {
        for (std::size_t t = 0; t < sequences[s].size(); t += kBlock) {
            blocks[s].push_back(next++);
        }
        batch.push_back({blocks[s], 0, sequences[s], sequences[s].size()});
        rows += sequences[s].size();
    }
    std::vector<float> logits(rows * kSpec.vocab);
    backend->forward(batch, logits);

    auto it = logits.begin();
    for (std::size_t s = 0; s < sequences.size(); ++s) {
        const std::vector<float> got(it, it + static_cast<std::ptrdiff_t>(alone[s].size()));
        EXPECT_EQ(got, alone[s]) << "sequence " << s;
        it += static_cast<std::ptrdiff_t>(alone[s].size());
    }
}

TEST_P(Forward, LaterTokensDoNotAffectEarlierLogits) {
    auto& backend = backend_;
    auto sequence = tokens(12, 5);
    const auto before = run_alone(*backend, sequence);
    sequence.back() = static_cast<TokenId>((sequence.back() + 1) % static_cast<int>(kSpec.vocab));
    const auto after = run_alone(*backend, sequence);
    const auto prefix = static_cast<std::ptrdiff_t>(11 * kSpec.vocab);
    EXPECT_TRUE(std::equal(before.begin(), before.begin() + prefix, after.begin()));
    EXPECT_NE(before, after);
    EXPECT_TRUE(
        std::all_of(before.begin(), before.end(), [](float x) { return std::isfinite(x); }));
}

TEST_P(Forward, CopiedBlocksContinueTheSameSequence) {
    auto& backend = backend_;
    const auto sequence = tokens(10, 11);
    const auto whole = run_alone(*backend, sequence);

    backend->reset_kv(4, 8);
    const std::vector<BlockId> original = {0, 1};
    const std::vector<BlockId> copy = {2, 3};
    const SequenceBatch prefix{original, 0, std::span(sequence).first(6), 0};
    backend->forward({&prefix, 1}, {});
    backend->copy_block(0, 2);
    std::vector<float> logits(4 * kSpec.vocab);
    const SequenceBatch rest{copy, 6, std::span(sequence).subspan(6), 4};
    backend->forward({&rest, 1}, logits);
    const auto tail = whole.end() - static_cast<std::ptrdiff_t>(logits.size());
    EXPECT_TRUE(std::equal(logits.begin(), logits.end(), tail));
}

TEST_P(Forward, RejectsImpossibleBatches) {
    auto& backend = backend_;
    const std::vector<TokenId> one = {1};
    const std::vector<BlockId> blocks = {0};
    std::vector<float> logits(kSpec.vocab);
    const auto run = [&](SequenceBatch b) { backend->forward({&b, 1}, logits); };

    EXPECT_THROW(run({blocks, 0, one, 1}), Error);  // no KV pool yet
    backend->reset_kv(1, 4);
    EXPECT_NO_THROW(run({blocks, 0, one, 1}));
    EXPECT_THROW(run({blocks, 4, one, 1}), Error);  // past the last block
    EXPECT_THROW(run({blocks, 0, one, 2}), Error);  // more logits than tokens
    const std::vector<TokenId> out_of_range = {static_cast<TokenId>(kSpec.vocab)};
    EXPECT_THROW(run({blocks, 0, out_of_range, 1}), Error);
    const std::vector<BlockId> no_such_block = {1};
    EXPECT_THROW(run({no_such_block, 0, one, 1}), Error);
}

// A model wide enough that the matrix multiplies are really split up.
TEST_P(Forward, ThreadCountDoesNotChangeAnyBit) {
    constexpr testing::TinyModelSpec kWide{
        .hidden = 128, .intermediate = 640, .layers = 2, .heads = 4, .kv_heads = 2, .vocab = 3001};
    const auto sequence = tokens(31, 13);
    const auto run = [&](Backend& backend) {
        backend.reset_kv(1, sequence.size());
        const std::vector<BlockId> blocks = {0};
        std::vector<float> logits(sequence.size() * kWide.vocab);
        const SequenceBatch batch{blocks, 0, sequence, sequence.size()};
        backend.forward({&batch, 1}, logits);
        return logits;
    };
    const auto single = tiny_backend(GetParam(), nullptr, kWide);
    const auto want = run(*single);
    for (const std::size_t threads : {2U, 3U, 7U}) {
        for (const Schedule schedule : {Schedule::kDynamic, Schedule::kStatic}) {
            ThreadPool pool(threads, schedule);
            const auto backend = tiny_backend(GetParam(), &pool, kWide);
            EXPECT_EQ(run(*backend), want) << threads << " threads";
        }
    }
}

TEST_P(Forward, AgreesWithTheScalarKernels) {
    const auto scalar = tiny_backend("scalar");
    const auto sequence = tokens(19, 21);
    const auto want = run_alone(*scalar, sequence);
    const auto got = run_alone(*backend_, sequence);
    for (std::size_t i = 0; i < want.size(); ++i) {
        ASSERT_NEAR(got[i], want[i], 1e-4F) << "logit " << i;
    }
}

// Sequences that share prefixes go through the KV cache in a pool too small to
// hold them all, so blocks are reused, evicted and copied. Each logit must be
// the one a fresh, contiguous computation gives.
TEST_P(Forward, CacheReuseEvictionAndPreemptionKeepEveryBit) {
    const auto reference = tiny_backend(GetParam());
    constexpr std::size_t kBlock = 4;
    KvCache cache(*backend_, 14, kBlock);
    const auto shared = tokens(13, 31);

    Rng rng(5);
    for (int round = 0; round < 40; ++round) {
        std::vector<TokenId> prompt(shared.begin(),
                                    shared.begin() + static_cast<std::ptrdiff_t>(rng.next() % 14));
        const auto own = tokens(1 + rng.next() % 9, 100 + rng.next() % 4);
        prompt.insert(prompt.end(), own.begin(), own.end());

        const SequenceId id = cache.create();
        const std::size_t cached = cache.reuse_prefix(id, prompt);
        const auto rest = std::span<const TokenId>(prompt).subspan(cached);
        ASSERT_TRUE(cache.append(id, rest));
        std::vector<float> logits(rest.size() * kSpec.vocab);
        const SequenceBatch batch{cache.blocks(id), cached, rest, rest.size()};
        backend_->forward({&batch, 1}, logits);
        cache.publish(id);

        const auto whole = run_alone(*reference, prompt);
        ASSERT_TRUE(std::equal(logits.begin(), logits.end(),
                               whole.begin() + static_cast<std::ptrdiff_t>(cached * kSpec.vocab)))
            << "round " << round << " reusing " << cached;

        // A fork diverges from the original: it must copy the shared block.
        const SequenceId fork = cache.fork(id);
        const std::vector<TokenId> next = {static_cast<TokenId>(rng.next() % kSpec.vocab)};
        ASSERT_TRUE(cache.append(fork, next));
        std::vector<float> forked(kSpec.vocab);
        const SequenceBatch step{cache.blocks(fork), prompt.size(), next, 1};
        backend_->forward({&step, 1}, forked);
        std::vector<TokenId> extended = prompt;
        extended.push_back(next.front());
        const auto longer = run_alone(*reference, extended);
        ASSERT_TRUE(std::equal(forked.begin(), forked.end(),
                               longer.end() - static_cast<std::ptrdiff_t>(kSpec.vocab)))
            << "round " << round;
        cache.release(fork);
        cache.release(id);
    }
    EXPECT_GT(cache.reused_tokens(), 0U);
    EXPECT_GT(cache.evictions(), 0U);
    EXPECT_GT(cache.copies(), 0U);
}

TEST(Generate, IsReproducibleForASeedAndStopsAtTheLimit) {
    const auto backend = tiny_backend();
    const auto prompt = tokens(5, 9);
    GenerateOptions options;
    options.max_new_tokens = 20;
    options.sampling.seed = 42;
    const auto first = generate(*backend, prompt, options);
    options.prefill_chunk = 2;
    EXPECT_EQ(generate(*backend, prompt, options), first);
    EXPECT_LE(first.size(), 20U);
    EXPECT_EQ(std::count(first.begin(), first.end(), 0), 0);  // 0 is end-of-sequence
}

std::vector<TokenId> ids(const std::vector<TokenProbability>& d) {
    std::vector<TokenId> out;
    out.reserve(d.size());
    for (const auto& p : d) {
        out.push_back(p.token);
    }
    return out;
}

TEST(Sampler, GreedyTakesTheFirstMaximum) {
    Sampler sampler({.temperature = 0});
    const std::vector<float> logits = {0, 3, 1, 3};
    EXPECT_EQ(sampler.sample(logits), 1);
}

// Dividing by it would overflow to infinity and leave no distribution at all.
TEST(Sampler, ATinyTemperatureIsGreedy) {
    const std::vector<float> logits = {1, 30, 20, 30, 5};
    Sampler sampler({.temperature = 1e-39F});
    EXPECT_EQ(sampler.distribution(logits).size(), 1U);
    for (int i = 0; i < 20; ++i) {
        EXPECT_EQ(sampler.sample(logits), 1);
    }
}

TEST(Sampler, SurvivesLogitsThatAreNotFinite) {
    constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    Sampler sampler({.seed = 1});
    const std::vector<float> logits = {kNan, 1, kNan, 2, -kInfinity};
    for (int i = 0; i < 100; ++i) {
        const TokenId token = sampler.sample(logits);
        EXPECT_TRUE(token == 1 || token == 3) << token;
    }
    for (const auto& c : sampler.distribution(std::vector<float>{kInfinity, 0, kInfinity})) {
        EXPECT_TRUE(std::isfinite(c.probability));
    }
}

TEST(Sampler, FiltersTopKThenTopP) {
    const std::vector<float> logits = {std::log(0.1F), std::log(0.4F), std::log(0.2F),
                                       std::log(0.3F)};
    EXPECT_EQ(ids(Sampler({.top_k = 2}).distribution(logits)), (std::vector<TokenId>{1, 3}));
    EXPECT_EQ(ids(Sampler({.top_p = 0.65F}).distribution(logits)), (std::vector<TokenId>{1, 3}));
    EXPECT_EQ(ids(Sampler({.top_p = 0.75F}).distribution(logits)), (std::vector<TokenId>{1, 3, 2}));
    EXPECT_EQ(ids(Sampler({.top_p = 0.01F}).distribution(logits)), (std::vector<TokenId>{1}));
    const auto both = Sampler({.top_k = 3, .top_p = 0.5F}).distribution(logits);
    ASSERT_EQ(ids(both), (std::vector<TokenId>{1, 3}));
    EXPECT_NEAR(both[0].probability, 4.0 / 7.0, 1e-6);
}

TEST(Sampler, TopKKeepsTies) {
    const std::vector<float> logits = {1, 2, 2, 2, 0};
    EXPECT_EQ(ids(Sampler({.top_k = 1}).distribution(logits)), (std::vector<TokenId>{1, 2, 3}));
}

TEST(Sampler, PenalizesSeenTokensInBothDirections) {
    Sampler sampler({.temperature = 0, .repetition_penalty = 2.0F});
    EXPECT_EQ(sampler.sample(std::vector<float>{3, 2}), 0);
    EXPECT_EQ(sampler.sample(std::vector<float>{3, 2}), 1);    // 1.5 < 2
    EXPECT_EQ(sampler.sample(std::vector<float>{-3, -2}), 1);  // -6 < -4
    // A penalty must also lower negative logits: -2 becomes -4, not -1.
    Sampler negative({.temperature = 0, .repetition_penalty = 2.0F});
    negative.observe(0);
    EXPECT_EQ(negative.sample(std::vector<float>{-2, -3}), 1);
}

TEST(Sampler, DrawFrequenciesMatchTheDistribution) {
    Sampler sampler({.seed = 123});
    const std::vector<float> logits = {std::log(0.5F), std::log(0.3F), std::log(0.2F)};
    std::vector<int> counts(3);
    constexpr int kDraws = 200000;
    for (int i = 0; i < kDraws; ++i) {
        ++counts[static_cast<std::size_t>(sampler.sample(logits))];
    }
    EXPECT_NEAR(counts[0] / double{kDraws}, 0.5, 0.005);
    EXPECT_NEAR(counts[1] / double{kDraws}, 0.3, 0.005);
    EXPECT_NEAR(counts[2] / double{kDraws}, 0.2, 0.005);
}

TEST(Sampler, RejectsBadParameters) {
    EXPECT_THROW(Sampler({.temperature = -1}), Error);
    EXPECT_THROW(Sampler({.top_p = 0}), Error);
    EXPECT_THROW(Sampler({.repetition_penalty = 0}), Error);
}

}  // namespace
}  // namespace miniserve
