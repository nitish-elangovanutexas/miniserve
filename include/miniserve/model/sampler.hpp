#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <unordered_set>
#include <vector>

#include "miniserve/loader/config.hpp"

namespace miniserve {

struct SamplingParams {
    float temperature = 1.0F;  // 0 selects greedy decoding
    std::uint32_t top_k = 0;   // 0 disables
    float top_p = 1.0F;
    float repetition_penalty = 1.0F;
    std::uint64_t seed = 0;
};

/// xoshiro256** with splitmix64 seeding. Own generator so that a seed gives the
/// same output with every standard library.
class Rng {
public:
    explicit Rng(std::uint64_t seed) noexcept;
    std::uint64_t next() noexcept;
    double uniform() noexcept;  // [0, 1)

private:
    std::array<std::uint64_t, 4> state_{};
};

struct TokenProbability {
    TokenId token;
    float probability;
};

/// Per-sequence token selection. Filtering follows Hugging Face generate():
/// repetition penalty, temperature, top-k, then top-p.
class Sampler {
public:
    explicit Sampler(const SamplingParams& params);

    /// Records tokens of the prompt or output, for the repetition penalty.
    void observe(std::span<const TokenId> tokens);
    void observe(TokenId token) { observe(std::span<const TokenId>(&token, 1)); }

    /// The distribution the next token is drawn from, most probable first.
    /// Greedy decoding gives a single token with probability 1.
    std::vector<TokenProbability> distribution(std::span<const float> logits) const;

    /// Draws the next token and records it.
    TokenId sample(std::span<const float> logits);

    Rng& rng() noexcept { return rng_; }

private:
    float penalized(std::span<const float> logits, std::size_t token) const;
    TokenId argmax(std::span<const float> logits) const;

    SamplingParams params_;
    Rng rng_;
    std::unordered_set<TokenId> seen_;
};

/// Picks from a distribution using a uniform value in [0, 1).
TokenId draw(std::span<const TokenProbability> distribution, double uniform);

}  // namespace miniserve
