#include "miniserve/spec/speculative.hpp"

#include <algorithm>
#include <vector>

namespace miniserve::spec {
namespace {

double probability_of(std::span<const TokenProbability> distribution, TokenId token) {
    for (const TokenProbability& entry : distribution) {
        if (entry.token == token) {
            return static_cast<double>(entry.probability);
        }
    }
    return 0.0;
}

}  // namespace

std::optional<TokenId> verify(std::span<const TokenProbability> target,
                              std::span<const TokenProbability> draft, TokenId token, Rng& rng) {
    const double p = probability_of(target, token);
    const double q = probability_of(draft, token);
    // u < p/q, written so that q = 0 needs no division.
    if (rng.uniform() * q < p) {
        return std::nullopt;
    }
    TokenId largest = 0;
    for (const TokenProbability& entry : draft) {
        largest = std::max(largest, entry.token);
    }
    std::vector<float> covered(static_cast<std::size_t>(largest) + 1, 0.0F);
    for (const TokenProbability& entry : draft) {
        covered[static_cast<std::size_t>(entry.token)] = entry.probability;
    }
    std::vector<TokenProbability> residual;
    double total = 0;
    for (const TokenProbability& entry : target) {
        const float q_of =
            entry.token <= largest ? covered[static_cast<std::size_t>(entry.token)] : 0.0F;
        if (entry.probability > q_of) {
            residual.push_back({entry.token, entry.probability - q_of});
            total += static_cast<double>(entry.probability - q_of);
        }
    }
    if (residual.empty()) {
        // p and q agree to rounding, so a rejection had no probability.
        return draw(target, rng.uniform());
    }
    for (TokenProbability& entry : residual) {
        entry.probability = static_cast<float>(static_cast<double>(entry.probability) / total);
    }
    return draw(residual, rng.uniform());
}

}  // namespace miniserve::spec
