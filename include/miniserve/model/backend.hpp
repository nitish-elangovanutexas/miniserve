#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "miniserve/loader/config.hpp"

namespace miniserve {

using BlockId = std::uint32_t;

/// New tokens of one sequence in a forward pass.
struct SequenceBatch {
    /// The sequence's KV blocks in token order. They must cover
    /// start + tokens.size() positions.
    std::span<const BlockId> blocks;
    std::size_t start = 0;  // position of tokens[0]; earlier positions are cached
    std::span<const TokenId> tokens;
    std::size_t logit_rows = 0;  // how many trailing positions need logits
};

/// Runs the model. The backend owns the key/value memory, divided into blocks;
/// which sequence uses which block is decided by the caller, so that the same
/// bookkeeping serves host and device memory.
class Backend {
public:
    virtual ~Backend() = default;

    virtual const ModelConfig& config() const noexcept = 0;

    /// Discards all cached keys and values and creates `num_blocks` blocks of
    /// `block_tokens` positions each.
    virtual void reset_kv(std::size_t num_blocks, std::size_t block_tokens) = 0;
    virtual std::size_t block_tokens() const noexcept = 0;

    /// Copies every position of one block to another (for copy-on-write).
    virtual void copy_block(BlockId from, BlockId to) = 0;

    /// Writes one row of vocab_size logits per requested position, in batch
    /// order. `logits` must hold exactly the sum of logit_rows rows.
    virtual void forward(std::span<const SequenceBatch> batch, std::span<float> logits) = 0;
};

}  // namespace miniserve
