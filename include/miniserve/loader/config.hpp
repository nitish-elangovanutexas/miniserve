#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace miniserve {

using TokenId = std::int32_t;

/// The Qwen2 hyperparameters this engine needs, read from `config.json`.
struct ModelConfig {
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_layers = 0;
    std::size_t num_heads = 0;
    std::size_t num_kv_heads = 0;
    std::size_t vocab_size = 0;
    std::size_t max_position_embeddings = 0;
    float rms_norm_eps = 0;
    float rope_theta = 0;
    bool tie_word_embeddings = false;
    std::vector<TokenId> eos_token_ids;

    /// 0 for a default-constructed config, which has no heads.
    std::size_t head_dim() const noexcept { return num_heads == 0 ? 0 : hidden_size / num_heads; }
    std::size_t kv_dim() const noexcept { return num_kv_heads * head_dim(); }
};

/// Parses and range-checks a Qwen2 `config.json`. Throws Error.
ModelConfig parse_model_config(std::string_view json_text);

/// Reads the `eos_token_id` entry (number or list) of `generation_config.json`.
std::vector<TokenId> parse_eos_token_ids(std::string_view json_text);

/// Reads config.json and, if present, generation_config.json from a model directory.
ModelConfig load_model_config(const std::string& model_dir);

}  // namespace miniserve
