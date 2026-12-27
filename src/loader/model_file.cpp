#include "miniserve/loader/model_file.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/core/half.hpp"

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
    std::set<std::string, std::less<>> quantized_parts;
    for (const auto& [name, shape] : expected) {
        if (shape.size() == 2 && is_quantized(name)) {
            check_quantized(name, shape);
            quantized_parts.insert(name + ".quant");
            quantized_parts.insert(name + ".scale");
            continue;
        }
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
        if (!expected.contains(name) && !tied_copy && !quantized_parts.contains(name)) {
            invalid("unexpected tensor \"" + name + "\"");
        }
    }
}

bool ModelFile::has(std::string_view name) const noexcept {
    return file_.index().tensors.find(name) != file_.index().tensors.end();
}

bool ModelFile::is_quantized(std::string_view name) const noexcept {
    return !has(name) && has(std::string(name) + ".quant");
}

void ModelFile::check_quantized(const std::string& name, const Shape& shape) const {
    using safetensors::DType;
    const safetensors::TensorInfo& values = file_.info(name + ".quant");
    const safetensors::TensorInfo& scales = file_.info(name + ".scale");
    const std::uint64_t blocks = (shape[1] + kQuantBlock - 1) / kQuantBlock;
    if (values.dtype != DType::kU8 || values.shape.size() != 3 || values.shape[0] != shape[0] ||
        values.shape[1] != blocks ||
        (values.shape[2] != quant_block_bytes(QuantFormat::kInt8) &&
         values.shape[2] != quant_block_bytes(QuantFormat::kInt4))) {
        invalid("tensor \"" + name + ".quant\" has the wrong type or shape");
    }
    if (scales.dtype != DType::kF16 || scales.shape != Shape{shape[0], blocks}) {
        invalid("tensor \"" + name + ".scale\" has the wrong type or shape");
    }
}

QuantizedMatrix ModelFile::read_quantized(std::string_view name) const {
    const std::string base(name);
    const safetensors::TensorInfo& values = file_.info(base + ".quant");
    const safetensors::TensorInfo& scales = file_.info(base + ".scale");
    const auto expected = expected_tensors(config_);
    const auto found = expected.find(base);
    if (found == expected.end() || found->second.size() != 2) {
        invalid("\"" + base + "\" is not a weight matrix");
    }
    QuantizedMatrix matrix;
    matrix.format = values.shape[2] == quant_block_bytes(QuantFormat::kInt8) ? QuantFormat::kInt8
                                                                             : QuantFormat::kInt4;
    matrix.out = static_cast<std::size_t>(found->second[0]);
    matrix.in = static_cast<std::size_t>(found->second[1]);
    const auto value_bytes = file_.data(values);
    const auto scale_bytes = file_.data(scales);
    matrix.values.resize(value_bytes.size());
    std::memcpy(matrix.values.data(), value_bytes.data(), value_bytes.size());
    matrix.scales.resize(scale_bytes.size() / sizeof(std::uint16_t));
    std::memcpy(matrix.scales.data(), scale_bytes.data(), scale_bytes.size());
    // int8 uses a symmetric range: the SIMD kernels cannot negate -128.
    if (matrix.format == QuantFormat::kInt8 &&
        std::find(matrix.values.begin(), matrix.values.end(), std::uint8_t{0x80}) !=
            matrix.values.end()) {
        invalid("tensor \"" + base + ".quant\" holds -128");
    }
    if (std::any_of(matrix.scales.begin(), matrix.scales.end(),
                    [](std::uint16_t h) { return (h & 0x7C00U) == 0x7C00U; })) {
        invalid("tensor \"" + base + ".scale\" holds an infinity or NaN");
    }
    return matrix;
}

AlignedVector<float> ModelFile::read_f32(std::string_view name) const {
    if (is_quantized(name)) {
        const QuantizedMatrix matrix = read_quantized(name);
        AlignedVector<float> out(matrix.out * matrix.in);
        for (std::size_t row = 0; row < matrix.out; ++row) {
            matrix.dequantize_row(row, out.data() + row * matrix.in);
        }
        return out;
    }
    const safetensors::TensorInfo& info = file_.info(name);
    AlignedVector<float> out(static_cast<std::size_t>(info.element_count()));
    widen_to_f32(info.dtype, file_.data(info), out);
    return out;
}

}  // namespace miniserve
