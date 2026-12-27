#include "miniserve/loader/model_file.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

using Shape = std::vector<std::uint64_t>;

[[noreturn]] void invalid(const std::string& what) {
    throw Error(ErrorCode::invalid_format, "model: " + what);
}

std::map<std::string, Shape> expected_tensors(const ModelConfig& c) {
    const std::uint64_t hidden = c.hidden_size;
    const std::uint64_t mlp = c.intermediate_size;
    const std::uint64_t kv = c.kv_dim();
    std::map<std::string, Shape> out = {
        {"model.embed_tokens.weight", {c.vocab_size, hidden}},
        {"model.norm.weight", {hidden}},
    };
    for (std::size_t i = 0; i < c.num_layers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        out.insert({
            {p + "input_layernorm.weight", {hidden}},
            {p + "post_attention_layernorm.weight", {hidden}},
            {p + "self_attn.q_proj.weight", {hidden, hidden}},
            {p + "self_attn.q_proj.bias", {hidden}},
            {p + "self_attn.k_proj.weight", {kv, hidden}},
            {p + "self_attn.k_proj.bias", {kv}},
            {p + "self_attn.v_proj.weight", {kv, hidden}},
            {p + "self_attn.v_proj.bias", {kv}},
            {p + "self_attn.o_proj.weight", {hidden, hidden}},
            {p + "mlp.gate_proj.weight", {mlp, hidden}},
            {p + "mlp.up_proj.weight", {mlp, hidden}},
            {p + "mlp.down_proj.weight", {hidden, mlp}},
        });
    }
    if (!c.tie_word_embeddings) {
        out.insert({"lm_head.weight", {c.vocab_size, hidden}});
    }
    return out;
}

bool is_supported_float(safetensors::DType dtype) {
    using safetensors::DType;
    return dtype == DType::kF32 || dtype == DType::kF16 || dtype == DType::kBF16;
}

float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000U) << 16U;
    const std::uint32_t exponent = (h >> 10U) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0x1FU) {  // infinity or NaN
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
    }
    if (exponent == 0) {  // zero or subnormal: value is mantissa * 2^-24
        const float magnitude = static_cast<float>(mantissa) * 0x1p-24F;
        return sign != 0 ? -magnitude : magnitude;
    }
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (mantissa << 13U));
}

}  // namespace

void widen_to_f32(safetensors::DType dtype, std::span<const std::byte> src, std::span<float> dst) {
    using safetensors::DType;
    if (!is_supported_float(dtype)) {
        invalid("unsupported weight dtype " + std::string(safetensors::name_of(dtype)));
    }
    const std::size_t width = safetensors::bits_per_element(dtype) / 8;
    if (src.size() != dst.size() * width) {
        invalid("tensor size mismatch");
    }
    if (dtype == DType::kF32) {
        if (!src.empty()) {
            std::memcpy(dst.data(), src.data(), src.size());
        }
        return;
    }
    for (std::size_t i = 0; i < dst.size(); ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src.data() + i * 2, sizeof(bits));
        dst[i] = dtype == DType::kBF16
                     ? std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U)
                     : half_to_float(bits);
    }
}

ModelFile::ModelFile(const std::string& model_dir)
    : config_(load_model_config(model_dir)), file_(model_dir + "/model.safetensors") {
    const auto expected = expected_tensors(config_);
    for (const auto& [name, shape] : expected) {
        const safetensors::TensorInfo& info = file_.info(name);
        if (info.shape != shape) {
            invalid("tensor \"" + name + "\" has the wrong shape");
        }
        if (!is_supported_float(info.dtype)) {
            invalid("tensor \"" + name + "\" is not F32, F16 or BF16");
        }
    }
    for (const auto& [name, info] : file_.index().tensors) {
        // Some exporters store the tied output layer a second time.
        const bool tied_copy = config_.tie_word_embeddings && name == "lm_head.weight";
        if (!expected.contains(name) && !tied_copy) {
            invalid("unexpected tensor \"" + name + "\"");
        }
    }
}

bool ModelFile::has(std::string_view name) const noexcept {
    return file_.index().tensors.find(name) != file_.index().tensors.end();
}

AlignedVector<float> ModelFile::read_f32(std::string_view name) const {
    const safetensors::TensorInfo& info = file_.info(name);
    AlignedVector<float> out(static_cast<std::size_t>(info.element_count()));
    widen_to_f32(info.dtype, file_.data(info), out);
    return out;
}

}  // namespace miniserve
