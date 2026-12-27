#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

#include "miniserve/core/aligned.hpp"
#include "miniserve/loader/config.hpp"
#include "miniserve/loader/safetensors.hpp"

namespace miniserve {

/// A model directory whose tensors have been checked against its config: every
/// expected tensor is present with the right shape and a floating-point type,
/// and there is nothing else in the file.
class ModelFile {
public:
    explicit ModelFile(const std::string& model_dir);

    const ModelConfig& config() const noexcept { return config_; }
    bool has(std::string_view name) const noexcept;

    /// A tensor widened to FP32 (lossless for BF16 and F16), row-major.
    AlignedVector<float> read_f32(std::string_view name) const;

private:
    ModelConfig config_;
    safetensors::File file_;
};

/// Converts little-endian BF16, F16 or F32 bytes to FP32.
void widen_to_f32(safetensors::DType dtype, std::span<const std::byte> src, std::span<float> dst);

}  // namespace miniserve
