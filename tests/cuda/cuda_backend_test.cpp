// The CUDA backend against the CPU's scalar kernels, and against itself: its
// logits must not depend on what shares the batch, how a prompt is chunked,
// where its blocks lie or how attention is grouped. Needs a GPU.

#include "miniserve/cuda/cuda_backend.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <numeric>
#include <vector>

#include "miniserve/model/cpu_backend.hpp"
#include "test_model.hpp"

namespace miniserve {
namespace {

constexpr std::size_t kVocab = 96;
constexpr std::size_t kBlockTokens = 4;
constexpr std::size_t kBlocks = 64;

// Wider than the default so that rows span several thread blocks' strides.
testing::TinyModelSpec spec(bool tied = true) {
    testing::TinyModelSpec out;
    out.hidden = 64;
    out.intermediate = 128;
    out.vocab = kVocab;
    out.tied = tied;
    return out;
}

std::unique_ptr<Backend> cuda_backend(CudaOptions options = {}, bool tied = true) {
    const testing::TempDir dir;
    testing::write_tiny_model(dir, spec(tied));
    auto backend = make_cuda_backend(ModelFile(dir.path()), options);
    backend->reset_kv(kBlocks, kBlockTokens);
    return backend;
}

std::vector<TokenId> prompt(std::size_t length, std::size_t salt) {
    std::vector<TokenId> out(length);
    for (std::size_t i = 0; i < length; ++i) {
        out[i] = static_cast<TokenId>((salt + 7 * i + 1) % kVocab);
    }
    return out;
}

std::vector<BlockId> blocks_from(BlockId first, std::size_t count, int step = 1) {
    std::vector<BlockId> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<BlockId>(static_cast<int>(first) + step * static_cast<int>(i));
    }
    return out;
}

// Logits of every position of one prompt run alone, in pieces of `chunk`.
std::vector<float> alone(Backend& backend, const std::vector<TokenId>& tokens,
                         const std::vector<BlockId>& blocks, std::size_t chunk) {
    std::vector<float> out(tokens.size() * kVocab);
    for (std::size_t at = 0; at < tokens.size(); at += chunk) {
        const std::size_t count = std::min(chunk, tokens.size() - at);
        const SequenceBatch batch{blocks, at, std::span(tokens).subspan(at, count), count};
        backend.forward({&batch, 1}, std::span(out).subspan(at * kVocab, count * kVocab));
    }
    return out;
}

double relative_l2(const std::vector<float>& got, const std::vector<float>& want) {
    double error = 0;
    double norm = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double d = double{got[i]} - double{want[i]};
        error += d * d;
        norm += double{want[i]} * double{want[i]};
    }
    return std::sqrt(error / norm);
}

// FP16 rounds to one part in 2,000; this is a bound for a two-layer model, not
// the parity claim, which the real models carry.
constexpr double kAgainstScalar = 1e-2;

TEST(CudaBackend, AgreesWithTheScalarKernels) {
    for (const bool tied : {true, false}) {
        const testing::TempDir dir;
        testing::write_tiny_model(dir, spec(tied));
        CpuBackend cpu(ModelFile(dir.path()), make_kernels("scalar"));
        cpu.reset_kv(kBlocks, kBlockTokens);
        const auto tokens = prompt(37, 3);
        const auto blocks = blocks_from(0, 10);
        const auto want = alone(cpu, tokens, blocks, tokens.size());
        for (const CudaMatmul how : {CudaMatmul::kNaive, CudaMatmul::kTiled, CudaMatmul::kTensor}) {
            const auto gpu = cuda_backend({.matmul = how}, tied);
            EXPECT_LE(relative_l2(alone(*gpu, tokens, blocks, tokens.size()), want), kAgainstScalar)
                << "matmul " << static_cast<int>(how) << " tied " << tied;
        }
    }
}

// Both add an element's products in the same order.
TEST(CudaBackend, NaiveAndTiledMatmulAreBitIdentical) {
    const auto tokens = prompt(33, 5);
    const auto blocks = blocks_from(0, 9);
    const auto naive = cuda_backend({.matmul = CudaMatmul::kNaive});
    const auto tiled = cuda_backend({.matmul = CudaMatmul::kTiled});
    EXPECT_EQ(alone(*naive, tokens, blocks, 33), alone(*tiled, tokens, blocks, 33));
}

TEST(CudaBackend, LogitsDoNotDependOnChunkingPlacementOrGrouping) {
    const auto tokens = prompt(41, 9);
    const auto backend = cuda_backend();
    const auto want = alone(*backend, tokens, blocks_from(0, 11), tokens.size());
    for (const std::size_t chunk : {1U, 3U, 16U, 17U}) {
        backend->reset_kv(kBlocks, kBlockTokens);
        EXPECT_EQ(alone(*backend, tokens, blocks_from(0, 11), chunk), want) << "chunk " << chunk;
    }
    backend->reset_kv(kBlocks, kBlockTokens);
    EXPECT_EQ(alone(*backend, tokens, blocks_from(60, 11, -3), 5), want) << "scattered blocks";
    const auto grouped = cuda_backend({.max_scores = 1});  // one row at a time
    EXPECT_EQ(alone(*grouped, tokens, blocks_from(0, 11), tokens.size()), want) << "grouping";
}

TEST(CudaBackend, LogitsDoNotDependOnTheRestOfTheBatch) {
    const auto backend = cuda_backend();
    const std::vector<std::vector<TokenId>> prompts = {prompt(19, 1), prompt(1, 2), prompt(30, 3)};
    const std::vector<std::vector<BlockId>> blocks = {blocks_from(0, 5), blocks_from(5, 1),
                                                      blocks_from(6, 8)};
    std::vector<std::vector<float>> want;
    for (std::size_t s = 0; s < prompts.size(); ++s) {
        want.push_back(alone(*backend, prompts[s], blocks[s], prompts[s].size()));
    }
    backend->reset_kv(kBlocks, kBlockTokens);
    std::vector<SequenceBatch> batch;
    std::size_t rows = 0;
    for (std::size_t s = 0; s < prompts.size(); ++s) {
        batch.push_back({blocks[s], 0, prompts[s], prompts[s].size()});
        rows += prompts[s].size();
    }
    std::vector<float> got(rows * kVocab);
    backend->forward(batch, got);
    std::vector<float> expected;
    for (const auto& one : want) {
        expected.insert(expected.end(), one.begin(), one.end());
    }
    EXPECT_EQ(got, expected);
}

TEST(CudaBackend, ACopiedBlockContinuesLikeTheOriginal) {
    const auto tokens = prompt(12, 4);
    const auto backend = cuda_backend();
    const auto want = alone(*backend, tokens, blocks_from(0, 3), 6);
    backend->reset_kv(kBlocks, kBlockTokens);
    const auto original = blocks_from(0, 3);
    std::vector<float> first(6 * kVocab);
    const SequenceBatch head{original, 0, std::span(tokens).first(6), 6};
    backend->forward({&head, 1}, first);
    for (BlockId b = 0; b < 3; ++b) {
        backend->copy_block(b, b + 20);
    }
    const auto copy = blocks_from(20, 3);
    std::vector<float> rest(6 * kVocab);
    const SequenceBatch tail{copy, 6, std::span(tokens).subspan(6), 6};
    backend->forward({&tail, 1}, rest);
    EXPECT_EQ(rest, std::vector<float>(want.begin() + 6 * kVocab, want.end()));
}

}  // namespace
}  // namespace miniserve
