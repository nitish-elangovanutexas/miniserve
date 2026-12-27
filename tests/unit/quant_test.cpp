#include <gtest/gtest.h>
#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/core/half.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/quant/quantized.hpp"

namespace miniserve {
namespace {

TEST(Half, EveryValueSurvivesTheRoundTrip) {
    for (std::uint32_t bits = 0; bits <= 0xFFFFU; ++bits) {
        const auto half = static_cast<std::uint16_t>(bits);
        const float value = half_to_float(half);
        if (std::isnan(value)) {
            EXPECT_TRUE(std::isnan(half_to_float(float_to_half(value))));
        } else {
            ASSERT_EQ(float_to_half(value), half) << bits;
        }
    }
}

__attribute__((target("f16c"))) std::uint16_t hardware_half(float value) {
    return static_cast<std::uint16_t>(
        _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// Ties, the subnormal range and overflow, against the F16C instruction.
TEST(Half, RoundsAsTheHardwareDoes) {
    if (!__builtin_cpu_supports("f16c")) {
        GTEST_SKIP() << "no F16C";
    }
    const auto check = [](std::uint32_t bits) {
        const auto value = std::bit_cast<float>(bits);
        if (!std::isnan(value)) {
            ASSERT_EQ(float_to_half(value), hardware_half(value)) << std::hexfloat << value;
        }
    };
    // Both sides of every half value and of every midpoint between two.
    for (std::uint32_t h = 0; h < 0x7C00U; ++h) {
        const float low = half_to_float(static_cast<std::uint16_t>(h));
        const float high =
            h + 1 == 0x7C00U ? 65536.0F : half_to_float(static_cast<std::uint16_t>(h + 1));
        const auto middle = std::bit_cast<std::uint32_t>((low + high) / 2.0F);
        for (const std::uint32_t bits :
             {std::bit_cast<std::uint32_t>(low), middle - 1, middle, middle + 1}) {
            check(bits);
            check(bits | 0x80000000U);
        }
    }
    Rng rng(3);
    for (int i = 0; i < 2'000'000; ++i) {
        check(static_cast<std::uint32_t>(rng.next()));
    }
}

std::vector<float> normal_weights(std::size_t n, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> out(n);
    for (float& w : out) {
        // Box-Muller, with an occasional outlier as trained weights have.
        const double radius = std::sqrt(-2.0 * std::log(1.0 - rng.uniform()));
        w = static_cast<float>(0.02 * radius * std::cos(6.283185307179586 * rng.uniform()));
        if (rng.uniform() < 0.01) {
            w *= 6.0F;
        }
    }
    return out;
}

class Quantize : public ::testing::TestWithParam<QuantFormat> {};

INSTANTIATE_TEST_SUITE_P(Formats, Quantize,
                         ::testing::Values(QuantFormat::kInt8, QuantFormat::kInt4),
                         [](const auto& param_info) {
                             return std::string(name_of(param_info.param));
                         });

double squared_error(const QuantizedMatrix& matrix, const std::vector<float>& weights,
                     std::size_t row, std::size_t block) {
    std::vector<float> back(matrix.in);
    matrix.dequantize_row(row, back.data());
    double error = 0;
    for (std::size_t k = block * kQuantBlock; k < std::min(matrix.in, (block + 1) * kQuantBlock);
         ++k) {
        const double difference = double{back[k]} - double{weights[row * matrix.in + k]};
        error += difference * difference;
    }
    return error;
}

TEST_P(Quantize, HasTheSizesOfTheFormat) {
    const auto weights = normal_weights(std::size_t{5} * 70, 1);
    const auto matrix = quantize(weights, 5, 70, GetParam(), ScaleChoice::kMaxAbs);
    EXPECT_EQ(matrix.blocks(), 3U);
    EXPECT_EQ(matrix.scales.size(), 15U);
    EXPECT_EQ(matrix.values.size(), 15U * quant_block_bytes(GetParam()));
}

// With the max-abs scale every value is within half a step of its quantum, plus
// what rounding the scale to 16 bits moves it. The exception is int4: the
// largest value is put at -8, so a value nearly as large with the other sign
// clips at +7.
TEST_P(Quantize, MaxAbsErrorIsWithinHalfAStepUnlessClipped) {
    const std::size_t in = 100;
    const auto weights = normal_weights(8 * in, 2);
    const auto matrix = quantize(weights, 8, in, GetParam(), ScaleChoice::kMaxAbs);
    const bool int8 = GetParam() == QuantFormat::kInt8;
    std::vector<float> back(in);
    for (std::size_t row = 0; row < 8; ++row) {
        matrix.dequantize_row(row, back.data());
        for (std::size_t k = 0; k < in; ++k) {
            const float d = matrix.scale(row, k / kQuantBlock);
            const float step = std::fabs(d);
            const float in_steps = weights[row * in + k] / d;
            const float clipped = int8 ? 0.0F : std::max(0.0F, in_steps - 7.0F);
            ASSERT_LE(clipped, 1.01F);
            const float rounding = step * (int8 ? 127.0F : 8.0F) * 0x1p-10F;
            ASSERT_NEAR(back[k], weights[row * in + k], step * std::max(0.5F, clipped) + rounding)
                << row << " " << k;
        }
    }
}

TEST_P(Quantize, SearchNeverDoesWorseAndUsuallyBetter) {
    const std::size_t out = 40;
    const std::size_t in = 256;
    const auto weights = normal_weights(out * in, 3);
    const auto naive = quantize(weights, out, in, GetParam(), ScaleChoice::kMaxAbs);
    const auto searched = quantize(weights, out, in, GetParam(), ScaleChoice::kSearch);
    double naive_total = 0;
    double searched_total = 0;
    for (std::size_t row = 0; row < out; ++row) {
        for (std::size_t block = 0; block < naive.blocks(); ++block) {
            const double a = squared_error(naive, weights, row, block);
            const double b = squared_error(searched, weights, row, block);
            ASSERT_LE(b, a * 1.000001);
            naive_total += a;
            searched_total += b;
        }
    }
    // int4 has few levels to move, so there is less to gain.
    EXPECT_LT(searched_total, (GetParam() == QuantFormat::kInt8 ? 0.9 : 0.95) * naive_total);
}

TEST_P(Quantize, KeepsValuesInRangeAndHandlesZeroBlocks) {
    std::vector<float> weights(std::size_t{2} * 64, 0.0F);
    for (std::size_t k = 0; k < 64; ++k) {
        weights[64 + k] = k % 2 == 0 ? 3.0F : -3.0F;
    }
    const auto matrix = quantize(weights, 2, 64, GetParam(), ScaleChoice::kSearch);
    const int low = GetParam() == QuantFormat::kInt8 ? -127 : -8;
    const int high = GetParam() == QuantFormat::kInt8 ? 127 : 7;
    std::vector<float> back(64);
    matrix.dequantize_row(0, back.data());
    EXPECT_TRUE(std::all_of(back.begin(), back.end(), [](float v) { return v == 0.0F; }));
    matrix.dequantize_row(1, back.data());
    for (std::size_t k = 0; k < 64; ++k) {
        ASSERT_GE(matrix.quantum(1, k), low);
        ASSERT_LE(matrix.quantum(1, k), high);
        ASSERT_NEAR(back[k], weights[64 + k], 0.2F);
    }
}

// The same bytes however many threads do the work.
TEST_P(Quantize, DoesNotDependOnTheThreadCount) {
    const auto weights = normal_weights(std::size_t{33} * 96, 4);
    ThreadPool pool(3);
    const auto one = quantize(weights, 33, 96, GetParam(), ScaleChoice::kSearch);
    const auto many = quantize(weights, 33, 96, GetParam(), ScaleChoice::kSearch, &pool);
    EXPECT_EQ(one.values, many.values);
    EXPECT_EQ(one.scales, many.scales);
}

TEST(QuantizeArguments, RejectsBadShapesAndNonFiniteValues) {
    std::vector<float> weights(64, 1.0F);
    EXPECT_THROW(quantize(weights, 3, 32, QuantFormat::kInt8, ScaleChoice::kMaxAbs), Error);
    EXPECT_THROW(quantize(weights, 0, 64, QuantFormat::kInt8, ScaleChoice::kMaxAbs), Error);
    weights[5] = std::numeric_limits<float>::infinity();
    EXPECT_THROW(quantize(weights, 2, 32, QuantFormat::kInt8, ScaleChoice::kMaxAbs), Error);
}

TEST(QuantizeActivations, UsesTheFullRangePerBlock) {
    std::vector<float> x(40, 0.0F);
    x[0] = -2.0F;
    x[1] = 1.0F;
    x[32] = 0.5F;
    x[39] = 0.25F;
    std::vector<std::int8_t> q(64, 55);
    std::vector<float> scales(2);
    quantize_activations(x.data(), 1, 40, q.data(), scales.data());
    EXPECT_EQ(q[0], -127);
    EXPECT_EQ(q[1], 64);  // 63.5 rounds to even
    EXPECT_EQ(scales[0], 2.0F / 127.0F);
    EXPECT_EQ(q[32], 127);
    EXPECT_EQ(q[39], 64);
    EXPECT_EQ(q[63], 0);  // padding
    EXPECT_EQ(scales[1], 0.5F / 127.0F);
}

}  // namespace
}  // namespace miniserve
