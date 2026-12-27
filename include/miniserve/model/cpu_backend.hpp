#pragma once

#include <functional>
#include <memory>
#include <string_view>
#include <vector>

#include "miniserve/core/aligned.hpp"
#include "miniserve/loader/model_file.hpp"
#include "miniserve/model/backend.hpp"
#include "miniserve/model/kernels.hpp"

namespace miniserve {

/// The Qwen2 forward pass over a CPU kernel set.
class CpuBackend final : public Backend {
public:
    /// Observes intermediate activations, for comparison against a reference.
    /// `data` holds one row per token of the batch.
    using TraceSink =
        std::function<void(std::string_view name, std::size_t layer, std::span<const float> data)>;

    struct Options {
        /// Run a quantized model's weights as FP32: the error that remains is
        /// the weights' alone, without that of quantized activations.
        bool dequantize_weights = false;
    };

    CpuBackend(const ModelFile& model, std::unique_ptr<Kernels> kernels)
        : CpuBackend(model, std::move(kernels), Options{}) {}
    CpuBackend(const ModelFile& model, std::unique_ptr<Kernels> kernels, Options options);

    const ModelConfig& config() const noexcept override { return config_; }
    void reset_kv(std::size_t num_blocks, std::size_t block_tokens) override;
    std::size_t block_tokens() const noexcept override { return block_tokens_; }
    void copy_block(BlockId from, BlockId to) override;
    void forward(std::span<const SequenceBatch> batch, std::span<float> logits) override;

    void set_trace(TraceSink sink) { trace_ = std::move(sink); }

private:
    struct Layer {
        AlignedVector<float> input_norm;
        AlignedVector<float> post_norm;
        std::unique_ptr<Linear> q, k, v, o, gate, up, down;
        AlignedVector<float> q_bias, k_bias, v_bias;
    };

    // One token of the batch.
    struct Row {
        std::size_t sequence;
        std::size_t position;
        TokenId token;
    };

    // Runs body(begin, end) over [0, count), on the kernels' pool if they have one.
    template <typename Body>
    void split(std::size_t count, std::size_t grain, Body&& body) const {
        if (ThreadPool* pool = kernels_->pool()) {
            pool->parallel_for(count, grain, body);
        } else {
            body(std::size_t{0}, count);
        }
    }

    float* keys(BlockId block, std::size_t layer, std::size_t head);
    float* values(BlockId block, std::size_t layer, std::size_t head);
    void attention(std::span<const SequenceBatch> batch, std::size_t layer, const float* q,
                   float* out);
    void store_and_rotate(std::span<const SequenceBatch> batch, std::size_t layer, float* q,
                          float* k, const float* v);
    void trace(std::string_view name, std::size_t layer, const AlignedVector<float>& data) const;

    ModelConfig config_;
    std::unique_ptr<Kernels> kernels_;
    SharedWeights embedding_;  // null when tied: lm_head_ holds the values
    std::vector<Layer> layers_;
    AlignedVector<float> final_norm_;
    std::unique_ptr<Linear> lm_head_;

    std::size_t num_blocks_ = 0;
    std::size_t block_tokens_ = 0;
    std::size_t block_floats_ = 0;
    AlignedVector<float> kv_;

    std::vector<Row> rows_;
    AlignedVector<float> rope_cos_, rope_sin_;  // one half head_dim per row
    TraceSink trace_;
};

}  // namespace miniserve
