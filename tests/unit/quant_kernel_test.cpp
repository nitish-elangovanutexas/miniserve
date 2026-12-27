#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "miniserve/model/kernels.hpp"
#include "miniserve/model/sampler.hpp"
#include "miniserve/quant/quantized.hpp"

namespace miniserve {
namespace {

std::vector<float> random_floats(std::size_t n, std::uint64_t seed) {
    Rng rng(seed);
    std::vector<float> out(n);
    for (float& v : out) {
        v = static_cast<float>(2 * rng.uniform() - 1);
    }
    return out;
}

std::vector<std::uint32_t> bits(const std::vector<float>& values) {
    std::vector<std::uint32_t> out(values.size());
    std::transform(values.begin(), values.end(), out.begin(),
                   [](float v) { return std::bit_cast<std::uint32_t>(v); });
    return out;
}

SharedQuantized quantized(const std::vector<float>& weights, std::size_t out, std::size_t in,
                          QuantFormat format) {
    return std::make_shared<const QuantizedMatrix>(
        quantize(weights, out, in, format, ScaleChoice::kMaxAbs));
}

std::vector<float> run(const Linear& linear, const std::vector<float>& x, std::size_t rows) {
    std::vector<float> y(rows * linear.out(), -1.0F);
    linear.forward(x.data(), rows, y.data());
    return y;
}

using Param = std::tuple<std::string_view, QuantFormat>;

class QuantizedKernel : public ::testing::TestWithParam<Param> {
protected:
    static std::string_view kernels_name() { return std::get<0>(GetParam()); }
    static QuantFormat format() { return std::get<1>(GetParam()); }
};

INSTANTIATE_TEST_SUITE_P(Cpu, QuantizedKernel,
                         ::testing::Combine(::testing::ValuesIn(supported_kernels()),
                                            ::testing::Values(QuantFormat::kInt8,
                                                              QuantFormat::kInt4)),
                         [](const auto& param_info) {
                             return std::string(std::get<0>(param_info.param)) + "_" +
                                    std::string(name_of(std::get<1>(param_info.param)));
                         });

// Widths around the block and chunk sizes, output counts around the panel size,
// and row counts around every micro-kernel.
TEST_P(QuantizedKernel, MatchesTheScalarReferenceBitForBit) {
    const auto reference = make_kernels("scalar");
    const auto kernels = make_kernels(kernels_name());
    for (const std::size_t in : {1U, 3U, 31U, 32U, 33U, 64U, 95U, 896U}) {
        for (const std::size_t out : {1U, 7U, 8U, 9U, 16U, 31U, 33U, 40U}) {
            const auto weights = random_floats(out * in, in * 100 + out);
            const auto matrix = quantized(weights, out, in, format());
            const auto want_linear = reference->make_quantized_linear(matrix);
            const auto linear = kernels->make_quantized_linear(matrix);
            for (const std::size_t rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 13U}) {
                const auto x = random_floats(rows * in, rows);
                ASSERT_EQ(bits(run(*linear, x, rows)), bits(run(*want_linear, x, rows)))
                    << in << " -> " << out << ", " << rows << " rows";
            }
        }
    }
}

// Every product at its largest magnitude: the pair sums in the AVX2 path come
// closest to where vpmaddubsw would saturate.
TEST_P(QuantizedKernel, ExtremeValuesDoNotSaturate) {
    constexpr std::size_t kIn = 128;
    constexpr std::size_t kOut = 16;
    const auto reference = make_kernels("scalar");
    const auto kernels = make_kernels(kernels_name());
    for (const float weight_sign : {1.0F, -1.0F}) {
        for (const float x_sign : {1.0F, -1.0F}) {
            const std::vector<float> weights(kOut * kIn, weight_sign);
            const std::vector<float> x(kIn, x_sign);
            const auto matrix = quantized(weights, kOut, kIn, format());
            const auto y = run(*kernels->make_quantized_linear(matrix), x, 1);
            EXPECT_EQ(bits(y), bits(run(*reference->make_quantized_linear(matrix), x, 1)));
            EXPECT_NEAR(y[0], weight_sign * x_sign * kIn, 0.01F * kIn);
        }
    }
}

TEST_P(QuantizedKernel, ZeroAndSubnormalActivations) {
    const auto reference = make_kernels("scalar");
    const auto kernels = make_kernels(kernels_name());
    const auto matrix = quantized(random_floats(std::size_t{9} * 96, 1), 9, 96, format());
    std::vector<float> x(96, 0.0F);
    x[40] = 1e-41F;  // the second block's largest value is subnormal
    x[70] = -3.0F;
    x[71] = -0.0F;
    EXPECT_EQ(bits(run(*kernels->make_quantized_linear(matrix), x, 1)),
              bits(run(*reference->make_quantized_linear(matrix), x, 1)));
}

// The approximation itself: close to the float product, int8 more than int4.
TEST_P(QuantizedKernel, ApproximatesTheFloatProduct) {
    constexpr std::size_t kIn = 896;
    constexpr std::size_t kOut = 64;
    const auto weights = random_floats(kOut * kIn, 5);
    const auto x = random_floats(kIn, 6);
    const auto exact =
        run(*make_kernels("scalar")->make_linear(
                std::make_shared<const AlignedVector<float>>(weights.begin(), weights.end()), kOut,
                kIn),
            x, 1);
    const auto approximate =
        run(*make_kernels(kernels_name())
                 ->make_quantized_linear(quantized(weights, kOut, kIn, format())),
            x, 1);
    double error = 0;
    double norm = 0;
    for (std::size_t o = 0; o < kOut; ++o) {
        error += std::pow(double{approximate[o]} - exact[o], 2);
        norm += std::pow(double{exact[o]}, 2);
    }
    EXPECT_LT(std::sqrt(error / norm), format() == QuantFormat::kInt8 ? 0.02 : 0.2);
}

TEST_P(QuantizedKernel, RowsAndThreadsDoNotChangeAnyBit) {
    constexpr std::size_t kIn = 160;
    constexpr std::size_t kRows = 11;
    for (const std::size_t out : {24U, 1003U}) {
        const auto matrix = quantized(random_floats(out * kIn, out), out, kIn, format());
        const auto x = random_floats(kRows * kIn, 2);
        const auto single = make_kernels(kernels_name())->make_quantized_linear(matrix);
        const auto want = run(*single, x, kRows);
        for (std::size_t r = 0; r < kRows; ++r) {
            const std::vector<float> one(x.begin() + static_cast<std::ptrdiff_t>(r * kIn),
                                         x.begin() + static_cast<std::ptrdiff_t>((r + 1) * kIn));
            const auto y = run(*single, one, 1);
            ASSERT_TRUE(std::equal(y.begin(), y.end(),
                                   want.begin() + static_cast<std::ptrdiff_t>(r * out)));
        }
        for (const std::size_t threads : {2U, 5U}) {
            ThreadPool pool(threads);
            const auto kernels = make_kernels(kernels_name(), {.pool = &pool});
            EXPECT_EQ(bits(run(*kernels->make_quantized_linear(matrix), x, kRows)), bits(want))
                << out << " outputs, " << threads << " threads";
        }
    }
}

TEST_P(QuantizedKernel, CopiesDequantizedRows) {
    constexpr std::size_t kIn = 70;
    constexpr std::size_t kOut = 19;
    const auto matrix = quantized(random_floats(kOut * kIn, 8), kOut, kIn, format());
    const auto linear = make_kernels(kernels_name())->make_quantized_linear(matrix);
    std::vector<float> want(kIn);
    std::vector<float> got(kIn);
    for (std::size_t row = 0; row < kOut; ++row) {
        matrix->dequantize_row(row, want.data());
        linear->copy_weight_row(row, got.data());
        ASSERT_EQ(bits(got), bits(want)) << row;
    }
}

}  // namespace
}  // namespace miniserve
