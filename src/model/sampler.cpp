#include "miniserve/model/sampler.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

// Below this, sampling is indistinguishable from greedy, and dividing a logit by
// the temperature would overflow.
constexpr float kGreedyTemperature = 1e-6F;

// Keeps the softmax and the sort well defined whatever the model produced: no
// infinity to subtract from itself, and NaN ranks last.
float finite(float x) {
    constexpr float kMax = std::numeric_limits<float>::max();
    return std::isnan(x) ? -kMax : std::clamp(x, -kMax, kMax);
}

}  // namespace

Rng::Rng(std::uint64_t seed) noexcept {
    for (std::uint64_t& word : state_) {
        seed += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = seed;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        word = z ^ (z >> 31U);
    }
}

std::uint64_t Rng::next() noexcept {
    const std::uint64_t result = std::rotl(state_[1] * 5, 7) * 9;
    const std::uint64_t t = state_[1] << 17U;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = std::rotl(state_[3], 45);
    return result;
}

double Rng::uniform() noexcept {
    return static_cast<double>(next() >> 11U) * 0x1p-53;
}

Sampler::Sampler(const SamplingParams& params) : params_(params), rng_(params.seed) {
    const bool valid = std::isfinite(params.temperature) && params.temperature >= 0 &&
                       params.top_p > 0 && params.top_p <= 1 &&
                       std::isfinite(params.repetition_penalty) && params.repetition_penalty > 0;
    if (!valid) {
        throw Error(ErrorCode::invalid_argument, "sampling parameters out of range");
    }
}

void Sampler::observe(std::span<const TokenId> tokens) {
    if (params_.repetition_penalty != 1.0F) {
        seen_.insert(tokens.begin(), tokens.end());
    }
}

float Sampler::penalized(std::span<const float> logits, std::size_t token) const {
    const float logit = logits[token];
    if (seen_.empty() || !seen_.contains(static_cast<TokenId>(token))) {
        return logit;
    }
    return logit > 0 ? logit / params_.repetition_penalty : logit * params_.repetition_penalty;
}

TokenId Sampler::argmax(std::span<const float> logits) const {
    std::size_t best = 0;
    float best_logit = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float logit = penalized(logits, i);
        if (logit > best_logit) {
            best = i;
            best_logit = logit;
        }
    }
    return static_cast<TokenId>(best);
}

std::vector<TokenProbability> Sampler::distribution(std::span<const float> logits) const {
    if (logits.empty()) {
        throw Error(ErrorCode::invalid_argument, "empty logits");
    }
    if (params_.temperature < kGreedyTemperature) {
        return {{argmax(logits), 1.0F}};
    }

    std::vector<TokenProbability> candidates(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        // Holds the scaled logit until it is turned into a probability below.
        candidates[i] = {static_cast<TokenId>(i),
                         finite(penalized(logits, i) / params_.temperature)};
    }
    // Ties break towards the lower id, so the result does not depend on the sort.
    const auto better = [](const TokenProbability& a, const TokenProbability& b) {
        return a.probability > b.probability ||
               (a.probability == b.probability && a.token < b.token);
    };

    if (params_.top_k > 0 && params_.top_k < candidates.size()) {
        const auto kth = candidates.begin() + static_cast<std::ptrdiff_t>(params_.top_k) - 1;
        std::nth_element(candidates.begin(), kth, candidates.end(), better);
        const float threshold = kth->probability;
        // Like Hugging Face, keep every token that ties with the k-th.
        const auto end = std::partition(
            kth + 1, candidates.end(),
            [threshold](const TokenProbability& c) { return c.probability >= threshold; });
        candidates.erase(end, candidates.end());
    }
    std::sort(candidates.begin(), candidates.end(), better);

    const float max = candidates.front().probability;
    double sum = 0;
    for (TokenProbability& c : candidates) {
        c.probability = std::exp(c.probability - max);
        sum += c.probability;
    }

    if (params_.top_p < 1.0F) {
        const double target = static_cast<double>(params_.top_p) * sum;
        double before = 0;
        std::size_t keep = 0;
        while (keep < candidates.size() && (keep == 0 || before < target)) {
            before += candidates[keep].probability;
            ++keep;
        }
        candidates.resize(keep);
        sum = before;
    }
    for (TokenProbability& c : candidates) {
        c.probability = static_cast<float>(c.probability / sum);
    }
    return candidates;
}

TokenId draw(std::span<const TokenProbability> distribution, double uniform) {
    double cumulative = 0;
    for (const TokenProbability& c : distribution) {
        cumulative += c.probability;
        if (uniform < cumulative) {
            return c.token;
        }
    }
    return distribution.back().token;  // rounding left a sliver above the sum
}

TokenId Sampler::sample(std::span<const float> logits) {
    TokenId token = 0;
    if (params_.temperature < kGreedyTemperature) {
        token = argmax(logits);
    } else {
        token = draw(distribution(logits), rng_.uniform());
    }
    observe(token);
    return token;
}

}  // namespace miniserve
