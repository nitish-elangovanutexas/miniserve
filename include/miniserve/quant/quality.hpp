#pragma once

// How far a model's next-token distributions are from a reference model's, on
// the same text.

#include <cstddef>
#include <span>

#include "miniserve/loader/config.hpp"

namespace miniserve {

class QualityMeter {
public:
    /// One position: both models' logits and the token that actually came next.
    void add(std::span<const float> reference_logits, std::span<const float> logits, TokenId next);

    std::size_t tokens() const noexcept { return tokens_; }
    double reference_perplexity() const noexcept;
    double perplexity() const noexcept;
    /// Mean over positions of KL(reference || model), in nats.
    double mean_kl() const noexcept;
    /// Share of positions where both put the same token first.
    double top1_agreement() const noexcept;

private:
    std::size_t tokens_ = 0;
    std::size_t agreements_ = 0;
    double reference_nll_ = 0;
    double nll_ = 0;
    double kl_ = 0;
};

}  // namespace miniserve
