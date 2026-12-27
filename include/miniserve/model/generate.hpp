#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

#include "miniserve/model/backend.hpp"
#include "miniserve/model/sampler.hpp"

namespace miniserve {

struct GenerateOptions {
    SamplingParams sampling;
    std::size_t max_new_tokens = 128;
    std::size_t prefill_chunk = 64;  // bounds the activation memory of long prompts
};

/// Single-sequence generation in one contiguous block. Stops after an
/// end-of-sequence token, which is not included in the result. Resets the
/// backend's KV pool.
std::vector<TokenId> generate(Backend& backend, std::span<const TokenId> prompt,
                              const GenerateOptions& options,
                              const std::function<void(TokenId)>& on_token = {});

}  // namespace miniserve
