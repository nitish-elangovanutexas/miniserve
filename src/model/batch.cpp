#include "miniserve/model/batch.hpp"

#include <algorithm>
#include <cmath>
#include <string>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

[[noreturn]] void bad_argument(const char* what) {
    throw Error(ErrorCode::invalid_argument, std::string("backend: ") + what);
}

}  // namespace

std::size_t flatten_batch(std::span<const SequenceBatch> batch, const ModelConfig& config,
                          std::size_t block_tokens, std::size_t num_blocks, std::size_t logits_size,
                          std::vector<BatchRow>& rows) {
    if (block_tokens == 0) {
        bad_argument("reset_kv has not been called");
    }
    const std::size_t vocab = config.vocab_size;
    rows.clear();
    std::size_t logit_rows = 0;
    for (std::size_t s = 0; s < batch.size(); ++s) {
        const SequenceBatch& seq = batch[s];
        const std::size_t end = seq.start + seq.tokens.size();
        if (end < seq.start || end > config.max_position_embeddings) {
            bad_argument("sequence longer than the model supports");
        }
        if (end > seq.blocks.size() * block_tokens) {
            bad_argument("sequence has too few KV blocks");
        }
        if (std::any_of(seq.blocks.begin(), seq.blocks.end(),
                        [num_blocks](BlockId b) { return b >= num_blocks; })) {
            bad_argument("block id out of range");
        }
        if (seq.logit_rows > seq.tokens.size()) {
            bad_argument("more logit rows than tokens");
        }
        for (std::size_t i = 0; i < seq.tokens.size(); ++i) {
            const TokenId token = seq.tokens[i];
            if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
                bad_argument("token id out of range");
            }
            rows.push_back({s, seq.start + i, token});
        }
        logit_rows += seq.logit_rows;
    }
    if (logits_size != logit_rows * vocab) {
        bad_argument("logits buffer has the wrong size");
    }
    return logit_rows;
}

void rotary_tables(std::span<const BatchRow> rows, const ModelConfig& config, std::span<float> cos,
                   std::span<float> sin) {
    const std::size_t dim = config.head_dim();
    const std::size_t half = dim / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float inverse_frequency =
            1.0F / std::pow(config.rope_theta, static_cast<float>(2 * i) / static_cast<float>(dim));
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const float angle = static_cast<float>(rows[r].position) * inverse_frequency;
            cos[r * half + i] = std::cos(angle);
            sin[r * half + i] = std::sin(angle);
        }
    }
}

}  // namespace miniserve
