#include "miniserve/loader/config.hpp"

#include <unistd.h>

#include <cmath>
#include <limits>

#include "miniserve/core/error.hpp"
#include "miniserve/core/json.hpp"
#include "miniserve/core/mapped_file.hpp"

namespace miniserve {
namespace {

constexpr std::size_t kMaxJsonBytes = 1U << 20U;

[[noreturn]] void unsupported(const std::string& what) {
    throw Error(ErrorCode::unsupported, "config: " + what);
}

// Bounds every dimension so that later size arithmetic cannot overflow.
std::size_t bounded(const json::Value& root, std::string_view key, std::int64_t max) {
    const std::int64_t value = root.at(key).as_int();
    if (value <= 0 || value > max) {
        throw Error(ErrorCode::invalid_format, "config: " + std::string(key) + " out of range");
    }
    return static_cast<std::size_t>(value);
}

float positive(const json::Value& root, std::string_view key) {
    const double value = root.at(key).as_number();
    if (!std::isfinite(value) || value <= 0) {
        throw Error(ErrorCode::invalid_format, "config: " + std::string(key) + " must be positive");
    }
    return static_cast<float>(value);
}

TokenId token_id(const json::Value& value) {
    const std::int64_t id = value.as_int();
    if (id < 0 || id > std::numeric_limits<TokenId>::max()) {
        throw Error(ErrorCode::invalid_format, "config: token id out of range");
    }
    return static_cast<TokenId>(id);
}

}  // namespace

ModelConfig parse_model_config(std::string_view json_text) {
    const json::Value root = json::parse(json_text);
    if (root.at("model_type").as_string() != "qwen2") {
        unsupported("only model_type \"qwen2\" is implemented");
    }
    if (root.at("hidden_act").as_string() != "silu") {
        unsupported("only the silu activation is implemented");
    }
    if (const json::Value* sliding = root.find("use_sliding_window");
        sliding != nullptr && sliding->as_bool()) {
        unsupported("sliding window attention is not implemented");
    }
    // Older files put rope_theta at the top level; Transformers 5 nests it.
    const json::Value* rope = root.find("rope_parameters");
    if (rope != nullptr && !rope->is_null()) {
        if (rope->at("rope_type").as_string() != "default") {
            unsupported("RoPE scaling is not implemented");
        }
    } else {
        rope = &root;
    }
    if (const json::Value* scaling = root.find("rope_scaling");
        scaling != nullptr && !scaling->is_null()) {
        const json::Value* type = scaling->find("rope_type");
        if (type == nullptr || type->as_string() != "default") {
            unsupported("RoPE scaling is not implemented");
        }
    }

    ModelConfig config;
    config.hidden_size = bounded(root, "hidden_size", 1 << 14);
    config.intermediate_size = bounded(root, "intermediate_size", 1 << 16);
    config.num_layers = bounded(root, "num_hidden_layers", 256);
    config.num_heads = bounded(root, "num_attention_heads", 256);
    config.num_kv_heads = bounded(root, "num_key_value_heads", 256);
    config.vocab_size = bounded(root, "vocab_size", 1 << 20);
    config.max_position_embeddings = bounded(root, "max_position_embeddings", 1 << 20);
    config.rms_norm_eps = positive(root, "rms_norm_eps");
    config.rope_theta = positive(*rope, "rope_theta");
    config.tie_word_embeddings = root.at("tie_word_embeddings").as_bool();

    if (config.hidden_size % config.num_heads != 0) {
        unsupported("hidden_size must be divisible by num_attention_heads");
    }
    if (config.num_heads % config.num_kv_heads != 0) {
        unsupported("num_attention_heads must be divisible by num_key_value_heads");
    }
    if (config.head_dim() % 2 != 0) {
        unsupported("RoPE needs an even head dimension");
    }
    if (const json::Value* eos = root.find("eos_token_id"); eos != nullptr && !eos->is_null()) {
        config.eos_token_ids = {token_id(*eos)};
    }
    return config;
}

std::vector<TokenId> parse_eos_token_ids(std::string_view json_text) {
    const json::Value root = json::parse(json_text);
    const json::Value* eos = root.find("eos_token_id");
    if (eos == nullptr || eos->is_null()) {
        return {};
    }
    if (!eos->is_array()) {
        return {token_id(*eos)};
    }
    std::vector<TokenId> ids;
    for (const json::Value& id : eos->as_array()) {
        ids.push_back(token_id(id));
    }
    return ids;
}

ModelConfig load_model_config(const std::string& model_dir) {
    ModelConfig config =
        parse_model_config(read_text_file(model_dir + "/config.json", kMaxJsonBytes));
    const std::string generation = model_dir + "/generation_config.json";
    if (::access(generation.c_str(), F_OK) == 0) {
        std::vector<TokenId> eos = parse_eos_token_ids(read_text_file(generation, kMaxJsonBytes));
        if (!eos.empty()) {
            config.eos_token_ids = std::move(eos);
        }
    }
    return config;
}

}  // namespace miniserve
