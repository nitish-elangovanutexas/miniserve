#include "miniserve/quant/quality.hpp"

#include <algorithm>
#include <cmath>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

// log of the sum of e^logits, computed around the largest so nothing overflows.
double log_sum_exp(std::span<const float> logits, std::size_t& argmax) {
    argmax =
        static_cast<std::size_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    const double largest = logits[argmax];
    double sum = 0;
    for (const float v : logits) {
        sum += std::exp(double{v} - largest);
    }
    return largest + std::log(sum);
}

}  // namespace

void QualityMeter::add(std::span<const float> reference_logits, std::span<const float> logits,
                       TokenId next) {
    if (reference_logits.size() != logits.size() || next < 0 ||
        static_cast<std::size_t>(next) >= logits.size()) {
        throw Error(ErrorCode::invalid_argument, "quality: mismatched logits or token");
    }
    std::size_t reference_first = 0;
    std::size_t first = 0;
    const double reference_total = log_sum_exp(reference_logits, reference_first);
    const double total = log_sum_exp(logits, first);
    const auto target = static_cast<std::size_t>(next);
    reference_nll_ += reference_total - reference_logits[target];
    nll_ += total - logits[target];
    double kl = 0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double reference_log = double{reference_logits[i]} - reference_total;
        kl += std::exp(reference_log) * (reference_log - (double{logits[i]} - total));
    }
    kl_ += kl;
    agreements_ += first == reference_first ? 1U : 0U;
    ++tokens_;
}

double QualityMeter::reference_perplexity() const noexcept {
    return tokens_ == 0 ? 0 : std::exp(reference_nll_ / static_cast<double>(tokens_));
}

double QualityMeter::perplexity() const noexcept {
    return tokens_ == 0 ? 0 : std::exp(nll_ / static_cast<double>(tokens_));
}

double QualityMeter::mean_kl() const noexcept {
    return tokens_ == 0 ? 0 : kl_ / static_cast<double>(tokens_);
}

double QualityMeter::top1_agreement() const noexcept {
    return tokens_ == 0 ? 0 : static_cast<double>(agreements_) / static_cast<double>(tokens_);
}

}  // namespace miniserve
