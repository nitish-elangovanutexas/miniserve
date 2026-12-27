#pragma once

#include <cstddef>
#include <string>

#include "miniserve/quant/quantized.hpp"

namespace miniserve {

struct QuantizeSummary {
    std::size_t matrices = 0;
    std::size_t float_bytes = 0;      // weight matrices before, as stored
    std::size_t quantized_bytes = 0;  // and after, values and scales
};

/// Reads the model in `model_dir` and writes a quantized copy to `out_dir`,
/// which is created and must differ from `model_dir`: a model.safetensors with
/// every weight matrix quantized (biases and norms copied as they are), and the
/// config and tokenizer files.
///
/// The embedding matrix, which tied models also use as the output layer, is
/// int8 even in int4 mode: its errors reach every logit. llama.cpp's default
/// int4 quantization also keeps it finer than the rest.
QuantizeSummary quantize_model(const std::string& model_dir, const std::string& out_dir,
                               QuantFormat format, ScaleChoice choice, ThreadPool* pool = nullptr);

}  // namespace miniserve
