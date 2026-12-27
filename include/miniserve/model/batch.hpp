#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "miniserve/model/backend.hpp"

namespace miniserve {

/// One token of a forward pass's batch.
struct BatchRow {
    std::size_t sequence;
    std::size_t position;
    TokenId token;
};

/// Checks the arguments of Backend::forward before anything is touched, lists
/// the batch's tokens in `rows` and returns the number of logit rows. Throws
/// Error.
std::size_t flatten_batch(std::span<const SequenceBatch> batch, const ModelConfig& config,
                          std::size_t block_tokens, std::size_t num_blocks, std::size_t logits_size,
                          std::vector<BatchRow>& rows);

/// The cosine and sine of every row's rotary angles: head_dim / 2 values per
/// row, which `cos` and `sin` must have room for.
void rotary_tables(std::span<const BatchRow> rows, const ModelConfig& config, std::span<float> cos,
                   std::span<float> sin);

}  // namespace miniserve
