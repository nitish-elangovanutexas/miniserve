#include "miniserve/quant/quantize_model.hpp"

#include <deque>
#include <filesystem>
#include <vector>

#include "miniserve/core/error.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/loader/safetensors_writer.hpp"

namespace miniserve {
namespace {

bool is_embedding_or_output(const std::string& name) {
    return name == "model.embed_tokens.weight" || name == "lm_head.weight";
}

}  // namespace

QuantizeSummary quantize_model(const std::string& model_dir, const std::string& out_dir,
                               QuantFormat format, ScaleChoice choice, ThreadPool* pool) {
    namespace fs = std::filesystem;
    const ModelFile model(model_dir);  // validates names, shapes and types
    std::error_code error;
    fs::create_directories(out_dir, error);
    if (error || fs::equivalent(model_dir, out_dir, error)) {
        throw Error(ErrorCode::invalid_argument,
                    "quantize: the output must be a directory other than the input");
    }
    const safetensors::File file(model_dir + "/model.safetensors");

    QuantizeSummary summary;
    std::deque<QuantizedMatrix> matrices;  // a deque: the writer holds pointers
    std::vector<safetensors::Tensor> tensors;
    for (const auto& [name, info] : file.index().tensors) {
        if (name.ends_with(".quant") || name.ends_with(".scale")) {
            throw Error(ErrorCode::invalid_argument, "quantize: the model is already quantized");
        }
        const bool tied_copy = model.config().tie_word_embeddings && name == "lm_head.weight";
        if (tied_copy) {
            continue;
        }
        if (info.shape.size() != 2) {
            tensors.push_back({name, info.dtype, info.shape, file.data(info)});
            continue;
        }
        const AlignedVector<float> weights = model.read_f32(name);
        const QuantFormat chosen = is_embedding_or_output(name) ? QuantFormat::kInt8 : format;
        const QuantizedMatrix& matrix = matrices.emplace_back(
            quantize(weights, static_cast<std::size_t>(info.shape[0]),
                     static_cast<std::size_t>(info.shape[1]), chosen, choice, pool));
        const std::uint64_t out = matrix.out;
        const std::uint64_t blocks = matrix.blocks();
        tensors.push_back({name + ".quant",
                           safetensors::DType::kU8,
                           {out, blocks, quant_block_bytes(chosen)},
                           std::as_bytes(std::span(matrix.values))});
        tensors.push_back({name + ".scale",
                           safetensors::DType::kF16,
                           {out, blocks},
                           std::as_bytes(std::span(matrix.scales))});
        ++summary.matrices;
        summary.float_bytes += file.data(info).size();
        summary.quantized_bytes +=
            matrix.values.size() + matrix.scales.size() * sizeof(std::uint16_t);
    }
    safetensors::write(out_dir + "/model.safetensors", tensors,
                       {{"miniserve.quantization", std::string(name_of(format))}});

    for (const char* name :
         {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json"}) {
        const fs::path source = fs::path(model_dir) / name;
        if (fs::exists(source)) {
            fs::copy_file(source, fs::path(out_dir) / name, fs::copy_options::overwrite_existing);
        }
    }
    return summary;
}

}  // namespace miniserve
