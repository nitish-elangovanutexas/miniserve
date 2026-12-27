#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "miniserve/core/aligned.hpp"
#include "miniserve/loader/config.hpp"
#include "miniserve/loader/safetensors.hpp"
#include "miniserve/quant/quantized.hpp"

namespace miniserve {

/// A model directory whose tensors have been checked against its config: every
/// expected tensor is present with the right shape and a floating-point type,
/// and there is nothing else in the file. A weight matrix NAME may instead be
/// block-quantized, as written by miniserve-quantize: NAME.quant (U8, rows x
/// blocks x 32 or 16 bytes, for int8 or int4) and NAME.scale (F16, rows x
/// blocks).
class ModelFile {
public:
    explicit ModelFile(const std::string& model_dir);

    const ModelConfig& config() const noexcept { return config_; }
    bool has(std::string_view name) const noexcept;

    bool is_quantized(std::string_view name) const noexcept;
    /// The weight matrix `name`, which must be quantized.
    QuantizedMatrix read_quantized(std::string_view name) const;

    /// A tensor widened to FP32 (lossless for BF16 and F16), row-major. A
    /// quantized one is dequantized.
    AlignedVector<float> read_f32(std::string_view name) const;

private:
    void check_quantized(const std::string& name, const std::vector<std::uint64_t>& shape) const;

    ModelConfig config_;
    safetensors::File file_;
};

/// Converts little-endian BF16, F16 or F32 bytes to FP32.
void widen_to_f32(safetensors::DType dtype, std::span<const std::byte> src, std::span<float> dst);

}  // namespace miniserve
