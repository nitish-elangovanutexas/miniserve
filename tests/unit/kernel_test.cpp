// Every kernel set this CPU can run, checked against a double-precision
// reference within the rounding error FP32 allows, and for the bit-exactness
// the determinism guarantee needs.

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "miniserve/model/kernels.hpp"
#include "miniserve/model/sampler.hpp"

namespace miniserve {
namespace {

// Unit roundoff of FP32.
constexpr double kRoundoff = 0x1p-24;

AlignedVector<float> random_floats(std::size_t n, std::uint64_t seed, float scale = 1.0F) {
    Rng rng(seed);
    AlignedVector<float> out(n);
    for (float& x : out) {
        x = static_cast<float>(rng.uniform() * 2 - 1) * scale;
    }
    return out;
}

// The dot product and the largest error any summation order may make on it.
struct Reference {
    double value = 0;
    double bound = 0;
};

Reference dot_reference(const float* a, const float* b, std::size_t n) {
    Reference r;
    double magnitude = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double product = static_cast<double>(a[i]) * static_cast<double>(b[i]);
        r.value += product;
        magnitude += std::abs(product);
    }
    const double nu = static_cast<double>(n + 8) * kRoundoff;
    r.bound = nu / (1 - nu) * magnitude;
    return r;
}

class KernelSet : public ::testing::TestWithParam<std::string_view> {
protected:
    std::unique_ptr<Kernels> kernels_ = make_kernels(GetParam());
};

INSTANTIATE_TEST_SUITE_P(Cpu, KernelSet, ::testing::ValuesIn(supported_kernels()),
                         [](const auto& param_info) { return std::string(param_info.param); });

// Every tuning of the matrix multiply that changes which code runs.
std::vector<KernelOptions> tunings() {
    std::vector<KernelOptions> out = {{}};
    for (const std::size_t depth : {1U, 7U, 64U}) {
        for (const bool pack : {false, true}) {
            out.push_back({.depth_block = depth, .pack_activations = pack});
        }
    }
    out.push_back({.pack_activations = true});
    return out;
}

// Sizes around every vector width and unrolling factor, to reach the tail code.
const std::vector<std::size_t> kSizes = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 129};

TEST_P(KernelSet, LinearMatchesTheReference) {
    for (const KernelOptions& tuning : tunings()) {
        SCOPED_TRACE("depth block " + std::to_string(tuning.depth_block) + ", pack " +
                     std::to_string(static_cast<int>(tuning.pack_activations)));
        const auto kernels = make_kernels(GetParam(), tuning);
        for (const std::size_t in : {1U, 8U, 13U, 64U, 300U, 1030U}) {
            for (const std::size_t out : {1U, 3U, 4U, 17U, 33U, 100U}) {
                auto weights =
                    std::make_shared<const AlignedVector<float>>(random_floats(out * in, in + out));
                const auto linear = kernels->make_linear(weights, out, in);
                for (const std::size_t rows : {1U, 2U, 5U, 13U}) {
                    const auto x = random_floats(rows * in, rows);
                    AlignedVector<float> y(rows * out, -1.0F);
                    linear->forward(x.data(), rows, y.data());
                    for (std::size_t r = 0; r < rows; ++r) {
                        for (std::size_t o = 0; o < out; ++o) {
                            const Reference want =
                                dot_reference(x.data() + r * in, weights->data() + o * in, in);
                            ASSERT_NEAR(y[r * out + o], want.value, want.bound)
                                << "in " << in << " out " << out << " rows " << rows;
                        }
                    }
                }
            }
        }
    }
}

TEST_P(KernelSet, LinearGivesEachRowTheSameBitsInAnyBatch) {
    for (const KernelOptions& tuning : tunings()) {
        SCOPED_TRACE("depth block " + std::to_string(tuning.depth_block) + ", pack " +
                     std::to_string(static_cast<int>(tuning.pack_activations)));
        const auto kernels = make_kernels(GetParam(), tuning);
        for (const std::size_t out : {5U, 40U, 203U}) {
            constexpr std::size_t kIn = 533;
            auto weights =
                std::make_shared<const AlignedVector<float>>(random_floats(out * kIn, 1));
            const auto linear = kernels->make_linear(weights, out, kIn);
            constexpr std::size_t kRows = 23;
            const auto x = random_floats(kRows * kIn, 2);
            AlignedVector<float> together(kRows * out);
            linear->forward(x.data(), kRows, together.data());
            for (std::size_t first = 0; first < kRows; ++first) {
                for (const std::size_t rows : {1U, 2U, 7U}) {
                    if (first + rows > kRows) {
                        continue;
                    }
                    AlignedVector<float> part(rows * out);
                    linear->forward(x.data() + first * kIn, rows, part.data());
                    for (std::size_t i = 0; i < part.size(); ++i) {
                        ASSERT_EQ(std::bit_cast<std::uint32_t>(part[i]),
                                  std::bit_cast<std::uint32_t>(together[first * out + i]))
                            << "rows " << rows << " from " << first << " out " << out;
                    }
                }
            }
        }
    }
}

TEST_P(KernelSet, AttentionScoresDoNotDependOnGrouping) {
    constexpr std::size_t kCount = 21;
    for (const std::size_t dim : kSizes) {
        const auto rows = random_floats(kCount * dim, dim);
        const auto query = random_floats(dim, 3);
        AlignedVector<float> together(kCount);
        kernels_->attention_scores(rows.data(), kCount, dim, query.data(), 0.25F, together.data());
        for (std::size_t t = 0; t < kCount; ++t) {
            float alone = 0;
            kernels_->attention_scores(rows.data() + t * dim, 1, dim, query.data(), 0.25F, &alone);
            ASSERT_EQ(alone, together[t]) << "dim " << dim << " row " << t;
            const Reference want = dot_reference(rows.data() + t * dim, query.data(), dim);
            ASSERT_NEAR(alone, want.value * 0.25, want.bound * 0.25 + 1e-6);
        }
    }
}

TEST_P(KernelSet, WeightedSumAddsRowsInOrderAndStaysInBounds) {
    constexpr std::size_t kCount = 9;
    for (const std::size_t dim : kSizes) {
        const auto rows = random_floats(kCount * dim, dim);
        const auto weights = random_floats(kCount, 5);
        AlignedVector<float> together(dim + 1, 0.5F);
        kernels_->weighted_sum(rows.data(), kCount, dim, weights.data(), together.data());
        EXPECT_EQ(together[dim], 0.5F) << "wrote past the end, dim " << dim;
        // Splitting the rows into two calls must give the same bits.
        AlignedVector<float> split(dim, 0.5F);
        kernels_->weighted_sum(rows.data(), 4, dim, weights.data(), split.data());
        kernels_->weighted_sum(rows.data() + 4 * dim, kCount - 4, dim, weights.data() + 4,
                               split.data());
        for (std::size_t i = 0; i < dim; ++i) {
            ASSERT_EQ(split[i], together[i]) << "dim " << dim;
            double want = 0.5;
            for (std::size_t t = 0; t < kCount; ++t) {
                want += static_cast<double>(weights[t]) * static_cast<double>(rows[t * dim + i]);
            }
            ASSERT_NEAR(together[i], want, 1e-5);
        }
    }
}

TEST_P(KernelSet, RmsNormMatchesTheReference) {
    for (const std::size_t n : kSizes) {
        const auto x = random_floats(n, n, 3.0F);
        const auto weight = random_floats(n, 7);
        AlignedVector<float> y(n + 1, 0.5F);
        kernels_->rms_norm(x.data(), weight.data(), 1e-6F, y.data(), n);
        EXPECT_EQ(y[n], 0.5F) << "wrote past the end, n " << n;
        double squares = 0;
        for (std::size_t i = 0; i < n; ++i) {
            squares += static_cast<double>(x[i]) * static_cast<double>(x[i]);
        }
        const double scale = 1 / std::sqrt(squares / static_cast<double>(n) + 1e-6);
        for (std::size_t i = 0; i < n; ++i) {
            const double want = x[i] * scale * weight[i];
            ASSERT_NEAR(y[i], want, std::abs(want) * 1e-5 + 1e-9) << "n " << n;
        }
    }
}

TEST_P(KernelSet, RopeRotatesPairs) {
    for (const std::size_t half : kSizes) {
        auto x = random_floats(2 * half, half);
        x.push_back(0.5F);
        const AlignedVector<float> before = x;
        const auto cos = random_floats(half, 2);
        const auto sin = random_floats(half, 3);
        kernels_->rope(x.data(), cos.data(), sin.data(), half);
        EXPECT_EQ(x[2 * half], 0.5F) << "wrote past the end, half " << half;
        for (std::size_t i = 0; i < half; ++i) {
            const double a = before[i];
            const double b = before[i + half];
            ASSERT_NEAR(x[i], a * cos[i] - b * sin[i], 1e-6) << "half " << half;
            ASSERT_NEAR(x[i + half], b * cos[i] + a * sin[i], 1e-6) << "half " << half;
        }
    }
}

TEST_P(KernelSet, SoftmaxIsAProbabilityDistribution) {
    for (const std::size_t n : kSizes) {
        // Large values check that the maximum is subtracted before exponentiating.
        auto x = random_floats(n, n, 5.0F);
        for (float& value : x) {
            value += 500.0F;
        }
        const AlignedVector<float> logits = x;
        x.push_back(0.5F);
        kernels_->softmax(x.data(), n);
        EXPECT_EQ(x[n], 0.5F) << "wrote past the end, n " << n;
        double total = 0;
        const float largest = *std::max_element(logits.begin(), logits.end());
        for (std::size_t i = 0; i < n; ++i) {
            total += std::exp(static_cast<double>(logits[i] - largest));
        }
        double sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double want = std::exp(static_cast<double>(logits[i] - largest)) / total;
            ASSERT_NEAR(x[i], want, want * 1e-5) << "n " << n;
            sum += x[i];
        }
        EXPECT_NEAR(sum, 1.0, 1e-5) << "n " << n;
    }
}

TEST_P(KernelSet, SiluMulMatchesTheReference) {
    for (const std::size_t n : kSizes) {
        const auto gate = random_floats(n, n, 20.0F);
        const auto up = random_floats(n, 11);
        AlignedVector<float> out(n + 1, 0.5F);
        kernels_->silu_mul(gate.data(), up.data(), out.data(), n);
        EXPECT_EQ(out[n], 0.5F) << "wrote past the end, n " << n;
        for (std::size_t i = 0; i < n; ++i) {
            const double g = gate[i];
            const double want = g / (1 + std::exp(-g)) * up[i];
            ASSERT_NEAR(out[i], want, std::abs(want) * 1e-6 + 1e-9) << "gate " << g;
        }
    }
}

// Every 509th float in the range where e^x is a normal number: about 4 million
// inputs, both signs, all exponents.
TEST_P(KernelSet, ExpHasSmallRelativeError) {
    constexpr float kLowest = -87.33F;
    constexpr float kHighest = 88.37F;
    double worst = 0;
    float worst_at = 0;
    AlignedVector<float> batch;
    batch.reserve(4096);
    AlignedVector<float> inputs;
    const auto flush = [&] {
        inputs = batch;
        kernels_->exp(batch.data(), batch.size());
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const double want = std::exp(static_cast<double>(inputs[i]));
            const double error = std::abs(batch[i] - want) / want;
            if (error > worst) {
                worst = error;
                worst_at = inputs[i];
            }
        }
        batch.clear();
    };
    for (const std::uint32_t sign : {0U, 0x80000000U}) {
        for (std::uint32_t bits = 0; bits < 0x7F800000U; bits += 509) {
            const auto x = std::bit_cast<float>(bits | sign);
            if (x < kLowest || x > kHighest) {
                continue;
            }
            batch.push_back(x);
            if (batch.size() == 4096) {
                flush();
            }
        }
    }
    flush();
    RecordProperty("worst_relative_error", std::to_string(worst));
    std::printf("exp (%s): worst relative error %.3g at %g\n", std::string(GetParam()).c_str(),
                worst, static_cast<double>(worst_at));
    EXPECT_LT(worst, 2.5e-7);
}

TEST_P(KernelSet, ExpHandlesTheEndsOfTheRange) {
    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    AlignedVector<float> x = {0.0F,    -1000.0F, -kInfinity,
                              1000.0F, 100.0F,   std::numeric_limits<float>::quiet_NaN(),
                              -200.0F, -0.0F,    1.0F};
    kernels_->exp(x.data(), x.size());
    EXPECT_EQ(x[0], 1.0F);
    for (const std::size_t tiny : {1U, 2U, 6U}) {
        EXPECT_GE(x[tiny], 0.0F);
        EXPECT_LT(x[tiny], 1e-37F);
    }
    EXPECT_GT(x[3], 1e38F);
    EXPECT_GT(x[4], 1e38F);
    EXPECT_TRUE(std::isnan(x[5]));
    EXPECT_EQ(x[7], 1.0F);
    EXPECT_NEAR(x[8], std::exp(1.0F), 3e-7F);
}

TEST(KernelDispatch, RefusesSetsItDoesNotHave) {
    EXPECT_THROW(make_kernels("avx512"), std::exception);
    for (const std::string_view name : supported_kernels()) {
        EXPECT_EQ(make_kernels(name)->name(), name);
    }
}

}  // namespace
}  // namespace miniserve
