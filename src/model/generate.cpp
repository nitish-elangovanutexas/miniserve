#include "miniserve/model/generate.hpp"

#include <algorithm>

#include "miniserve/core/error.hpp"

namespace miniserve {

std::vector<TokenId> generate(Backend& backend, std::span<const TokenId> prompt,
                              const GenerateOptions& options,
                              const std::function<void(TokenId)>& on_token) {
    const ModelConfig& config = backend.config();
    if (prompt.empty() || prompt.size() >= config.max_position_embeddings) {
        throw Error(ErrorCode::invalid_argument, "generate: prompt length out of range");
    }
    if (options.prefill_chunk == 0) {
        throw Error(ErrorCode::invalid_argument, "generate: prefill chunk must be positive");
    }
    const std::size_t max_new =
        std::min(options.max_new_tokens, config.max_position_embeddings - prompt.size());
    std::vector<TokenId> output;
    if (max_new == 0) {
        return output;
    }

    Sampler sampler(options.sampling);
    sampler.observe(prompt);
    backend.reset_kv(1, prompt.size() + max_new);
    const std::vector<BlockId> blocks = {0};

    std::vector<float> logits(config.vocab_size);
    std::size_t position = 0;
    while (position < prompt.size()) {
        const std::size_t count = std::min(options.prefill_chunk, prompt.size() - position);
        const bool last = position + count == prompt.size();
        const SequenceBatch batch{blocks, position, prompt.subspan(position, count),
                                  last ? std::size_t{1} : std::size_t{0}};
        backend.forward({&batch, 1}, last ? std::span<float>(logits) : std::span<float>());
        position += count;
    }

    while (true) {
        const TokenId token = sampler.sample(logits);
        const auto& eos = config.eos_token_ids;
        if (std::find(eos.begin(), eos.end(), token) != eos.end()) {
            break;
        }
        output.push_back(token);
        if (on_token) {
            on_token(token);
        }
        if (output.size() >= max_new) {
            break;
        }
        const SequenceBatch batch{blocks, position, std::span<const TokenId>(&token, 1), 1};
        backend.forward({&batch, 1}, logits);
        ++position;
    }
    return output;
}

}  // namespace miniserve
