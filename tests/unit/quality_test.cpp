#include "miniserve/quant/quality.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

std::vector<float> log_of(const std::vector<double>& probabilities, double shift) {
    std::vector<float> out;
    out.reserve(probabilities.size());
    for (const double p : probabilities) {
        out.push_back(static_cast<float>(std::log(p) + shift));
    }
    return out;
}

TEST(Quality, MatchesValuesWorkedByHand) {
    QualityMeter meter;
    // Adding a constant to every logit changes no probability.
    meter.add(log_of({0.5, 0.25, 0.25}, 3.0), log_of({0.25, 0.5, 0.25}, -700.0), 0);
    meter.add(log_of({0.1, 0.8, 0.1}, 0.0), log_of({0.1, 0.8, 0.1}, 800.0), 2);
    EXPECT_EQ(meter.tokens(), 2U);
    EXPECT_NEAR(meter.reference_perplexity(), 1.0 / std::sqrt(0.5 * 0.1), 1e-4);
    EXPECT_NEAR(meter.perplexity(), 1.0 / std::sqrt(0.25 * 0.1), 1e-4);
    const double kl = 0.5 * std::numbers::ln2 - 0.25 * std::numbers::ln2;
    EXPECT_NEAR(meter.mean_kl(), kl / 2, 1e-4);
    EXPECT_DOUBLE_EQ(meter.top1_agreement(), 0.5);
}

TEST(Quality, RejectsMismatchedInput) {
    QualityMeter meter;
    const std::vector<float> two = {0.0F, 1.0F};
    const std::vector<float> three = {0.0F, 1.0F, 2.0F};
    EXPECT_THROW(meter.add(two, three, 0), Error);
    EXPECT_THROW(meter.add(two, two, 2), Error);
    EXPECT_THROW(meter.add(two, two, -1), Error);
    EXPECT_EQ(meter.tokens(), 0U);
}

}  // namespace
}  // namespace miniserve
