#include "test_model.hpp"

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include "miniserve/model/sampler.hpp"

namespace miniserve::testing {
namespace {

struct Tensor {
    std::string name;
    std::vector<std::size_t> shape;
    float scale;  // values are uniform in [-scale, scale); norms are 1 +- scale
    bool is_norm;
};

std::vector<Tensor> tensor_list(const TinyModelSpec& s) {
    const std::size_t kv = s.kv_heads * (s.hidden / s.heads);
    std::vector<Tensor> out = {
        {"model.embed_tokens.weight", {s.vocab, s.hidden}, 0.5F, false},
        {"model.norm.weight", {s.hidden}, 0.3F, true},
    };
    for (std::size_t i = 0; i < s.layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        const auto weight = [&](const std::string& name, std::size_t rows, std::size_t cols) {
            out.push_back({p + name, {rows, cols}, 0.3F, false});
        };
        const auto bias = [&](const std::string& name, std::size_t n) {
            out.push_back({p + name, {n}, 0.1F, false});
        };
        out.push_back({p + "input_layernorm.weight", {s.hidden}, 0.3F, true});
        out.push_back({p + "post_attention_layernorm.weight", {s.hidden}, 0.3F, true});
        weight("self_attn.q_proj.weight", s.hidden, s.hidden);
        bias("self_attn.q_proj.bias", s.hidden);
        weight("self_attn.k_proj.weight", kv, s.hidden);
        bias("self_attn.k_proj.bias", kv);
        weight("self_attn.v_proj.weight", kv, s.hidden);
        bias("self_attn.v_proj.bias", kv);
        weight("self_attn.o_proj.weight", s.hidden, s.hidden);
        weight("mlp.gate_proj.weight", s.intermediate, s.hidden);
        weight("mlp.up_proj.weight", s.intermediate, s.hidden);
        weight("mlp.down_proj.weight", s.hidden, s.intermediate);
    }
    if (!s.tied) {
        out.push_back({"lm_head.weight", {s.vocab, s.hidden}, 0.3F, false});
    }
    return out;
}

}  // namespace

std::vector<std::byte> safetensors_image(const std::string& header, std::size_t data_bytes) {
    std::vector<std::byte> image(8 + header.size() + data_bytes);
    const std::uint64_t length = header.size();
    for (std::size_t i = 0; i < 8; ++i) {
        image[i] = static_cast<std::byte>(length >> (8 * i));
    }
    if (!header.empty()) {
        std::memcpy(image.data() + 8, header.data(), header.size());
    }
    return image;
}

TempDir::TempDir() {
    std::string pattern =
        (std::filesystem::temp_directory_path() / "miniserve-test-XXXXXX").string();
    if (::mkdtemp(pattern.data()) == nullptr) {
        throw std::runtime_error("mkdtemp failed");
    }
    path_ = pattern;
}

TempDir::~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path_, ignored);
}

void TempDir::write(const std::string& name, const std::string& contents) const {
    std::ofstream out(path_ / name, std::ios::binary);
    out << contents;
    if (!out) {
        throw std::runtime_error("cannot write " + name);
    }
}

void TempDir::write(const std::string& name, const std::vector<std::byte>& contents) const {
    write(name, std::string(reinterpret_cast<const char*>(contents.data()), contents.size()));
}

std::string tiny_config_json(const TinyModelSpec& s) {
    const auto n = [](std::size_t v) { return std::to_string(v); };
    return R"({"model_type": "qwen2", "hidden_act": "silu", "hidden_size": )" + n(s.hidden) +
           R"(, "intermediate_size": )" + n(s.intermediate) + R"(, "num_hidden_layers": )" +
           n(s.layers) + R"(, "num_attention_heads": )" + n(s.heads) +
           R"(, "num_key_value_heads": )" + n(s.kv_heads) + R"(, "vocab_size": )" + n(s.vocab) +
           R"(, "max_position_embeddings": 4096, "rms_norm_eps": 1e-06,)" +
           R"( "rope_theta": 10000.0, "eos_token_id": 0, "tie_word_embeddings": )" +
           (s.tied ? "true}" : "false}");
}

void write_tiny_model(const TempDir& dir, const TinyModelSpec& spec) {
    const std::vector<Tensor> tensors = tensor_list(spec);
    std::string header = "{";
    std::vector<float> data;
    Rng rng(spec.seed);
    for (const Tensor& tensor : tensors) {
        std::size_t count = 1;
        std::string shape;
        for (const std::size_t dim : tensor.shape) {
            count *= dim;
            shape += (shape.empty() ? "" : ",") + std::to_string(dim);
        }
        const std::size_t begin = data.size() * sizeof(float);
        for (std::size_t i = 0; i < count; ++i) {
            const auto unit = static_cast<float>(rng.uniform() * 2 - 1);
            data.push_back((tensor.is_norm ? 1.0F : 0.0F) + unit * tensor.scale);
        }
        header += (header.size() > 1 ? "," : "") + std::string("\"") + tensor.name +
                  R"(":{"dtype":"F32","shape":[)" + shape + R"(],"data_offsets":[)" +
                  std::to_string(begin) + "," + std::to_string(data.size() * sizeof(float)) + "]}";
    }
    header += "}";

    std::vector<std::byte> image = safetensors_image(header, data.size() * sizeof(float));
    std::memcpy(image.data() + 8 + header.size(), data.data(), data.size() * sizeof(float));
    dir.write("config.json", tiny_config_json(spec));
    dir.write("model.safetensors", image);
}

}  // namespace miniserve::testing
