#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/backend.hpp"

namespace miniserve {

/// How the CUDA backend multiplies matrices. Each is a step on the way to the
/// next, kept so that the steps can be measured.
enum class CudaMatmul : std::uint8_t {
    kNaive,   // one thread per output element
    kTiled,   // operand tiles shared between a block's threads
    kTensor,  // tensor cores, one warp per 16x16 tile
};

struct CudaOptions {
    CudaMatmul matmul = CudaMatmul::kTensor;
    // Attention scores held at once; a longer batch attends in groups of rows.
    std::size_t max_scores = std::size_t{1} << 25U;  // 128 MiB of floats
};

/// The Qwen2 forward pass on the current CUDA device, with weights and the
/// key/value cache in FP16 and sums in FP32. The model's widths must be
/// multiples of 16, and it must not be quantized. Throws Error.
std::unique_ptr<Backend> make_cuda_backend(const ModelFile& model, CudaOptions options = {});

}  // namespace miniserve
