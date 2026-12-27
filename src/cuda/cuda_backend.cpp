#include "miniserve/cuda/cuda_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "kernels.hpp"
#include "miniserve/core/error.hpp"
#include "miniserve/core/half.hpp"
#include "miniserve/model/batch.hpp"

namespace miniserve {
namespace {

using cuda::Half;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw Error(ErrorCode::io,
                    std::string("cuda: ") + what + ": " + cudaGetErrorString(status));
    }
}

int to_int(std::size_t value) {
    if (value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw Error(ErrorCode::invalid_argument, "cuda: size does not fit the device's indices");
    }
    return static_cast<int>(value);
}

std::size_t round_up(std::size_t value, std::size_t step) {
    return (value + step - 1) / step * step;
}

cuda::Matmul device_matmul(CudaMatmul how) {
    switch (how) {
        case CudaMatmul::kNaive:
            return cuda::Matmul::kNaive;
        case CudaMatmul::kTiled:
            return cuda::Matmul::kTiled;
        case CudaMatmul::kTensor:
            break;
    }
    return cuda::Matmul::kTensor;
}

/// An array in device memory.
template <typename T>
class Device {
public:
    Device() = default;
    explicit Device(std::size_t count) { reserve(count); }
    Device(Device&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    Device& operator=(Device&& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
        return *this;
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { cudaFree(data_); }

    /// Makes room for `count` elements. Growing discards the contents.
    void reserve(std::size_t count) {
        if (count <= size_) {
            return;
        }
        cudaFree(data_);
        data_ = nullptr;
        size_ = 0;
        void* memory = nullptr;
        check(cudaMalloc(&memory, count * sizeof(T)), "allocating device memory");
        data_ = static_cast<T*>(memory);
        size_ = count;
    }

    void upload(const T* from, std::size_t count) {
        reserve(count);
        check(cudaMemcpy(data_, from, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }

    T* get() const noexcept { return data_; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

class CudaBackend final : public Backend {
public:
    CudaBackend(const ModelFile& model, CudaOptions options);

    const ModelConfig& config() const noexcept override { return config_; }
    void reset_kv(std::size_t num_blocks, std::size_t block_tokens) override;
    std::size_t block_tokens() const noexcept override { return block_tokens_; }
    void copy_block(BlockId from, BlockId to) override;
    void forward(std::span<const SequenceBatch> batch, std::span<float> logits) override;
    void set_trace(TraceSink sink) override { trace_ = std::move(sink); }

private:
    struct Linear {
        Device<Half> weights;  // outputs x inputs
        std::size_t out = 0;
        std::size_t in = 0;
    };

    struct Layer {
        Device<float> input_norm, post_norm, q_bias, k_bias, v_bias;
        Linear q, k, v, o, gate, up, down;
    };

    void multiply(const Linear& linear, const Device<Half>& x, float* y, std::size_t rows) const {
        cuda::matmul(matmul_, x.get(), linear.weights.get(), y, to_int(rows), to_int(linear.out),
                     to_int(linear.in), stream_);
        check(cudaGetLastError(), "matmul");
    }

    void attention(std::size_t layer, std::size_t rows);
    void trace(const char* name, std::size_t layer, const float* data, std::size_t count);
    void trace_half(const char* name, std::size_t layer, const Half* data, std::size_t count);

    ModelConfig config_;
    cuda::Matmul matmul_ = cuda::Matmul::kTensor;
    cudaStream_t stream_ = nullptr;  // the default stream: everything runs in order
    std::vector<Layer> layers_;
    Device<float> final_norm_;
    Linear lm_head_;
    Device<Half> embedding_;  // empty when tied: the output layer holds the values

    std::size_t num_blocks_ = 0;
    std::size_t block_tokens_ = 0;
    std::size_t block_elements_ = 0;
    std::size_t max_scores_ = 0;
    Device<Half> kv_;

    // Per forward pass; kept to reuse their memory.
    std::vector<BatchRow> rows_;
    std::vector<int> host_blocks_, host_tokens_, host_from_;
    std::vector<cuda::RowSpan> host_spans_;
    std::vector<long long> host_slots_;
    std::vector<float> host_cos_, host_sin_, host_trace_;
    Device<int> blocks_, tokens_, from_;
    Device<cuda::RowSpan> spans_;
    Device<long long> slots_;
    Device<float> cos_, sin_, x_, q_, k_, v_, gate_, up_, projected_, scores_, logits_, widened_;
    Device<Half> normed_, attended_, activated_;
    TraceSink trace_;
};

CudaBackend::CudaBackend(const ModelFile& model, CudaOptions options) : config_(model.config()) {
    max_scores_ = options.max_scores;
    matmul_ = device_matmul(options.matmul);
    const std::size_t hidden = config_.hidden_size;
    const std::size_t mlp = config_.intermediate_size;
    const std::size_t kv = config_.kv_dim();
    const auto tile = static_cast<std::size_t>(cuda::kTile);
    if (hidden % tile != 0 || mlp % tile != 0 || kv % tile != 0 || config_.vocab_size % tile != 0 ||
        config_.head_dim() % 2 != 0 || config_.head_dim() > 512) {
        throw Error(ErrorCode::unsupported,
                    "cuda: the model's widths must be multiples of 16 and heads at most 512 wide");
    }

    std::vector<Half> halves;
    const auto upload_half = [&](const std::string& name, Device<Half>& to) {
        if (model.is_quantized(name)) {
            throw Error(ErrorCode::unsupported, "cuda: quantized models are not supported");
        }
        const AlignedVector<float> values = model.read_f32(name);
        halves.resize(values.size());
        std::transform(values.begin(), values.end(), halves.begin(), float_to_half);
        to.upload(halves.data(), halves.size());
    };
    const auto vector = [&](const std::string& name) {
        const AlignedVector<float> values = model.read_f32(name);
        Device<float> out;
        out.upload(values.data(), values.size());
        return out;
    };
    const auto linear = [&](const std::string& name, std::size_t out, std::size_t in) {
        Linear l;
        l.out = out;
        l.in = in;
        upload_half(name, l.weights);
        return l;
    };

    final_norm_ = vector("model.norm.weight");
    layers_.resize(config_.num_layers);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer& layer = layers_[i];
        layer.input_norm = vector(p + "input_layernorm.weight");
        layer.post_norm = vector(p + "post_attention_layernorm.weight");
        layer.q = linear(p + "self_attn.q_proj.weight", hidden, hidden);
        layer.q_bias = vector(p + "self_attn.q_proj.bias");
        layer.k = linear(p + "self_attn.k_proj.weight", kv, hidden);
        layer.k_bias = vector(p + "self_attn.k_proj.bias");
        layer.v = linear(p + "self_attn.v_proj.weight", kv, hidden);
        layer.v_bias = vector(p + "self_attn.v_proj.bias");
        layer.o = linear(p + "self_attn.o_proj.weight", hidden, hidden);
        layer.gate = linear(p + "mlp.gate_proj.weight", mlp, hidden);
        layer.up = linear(p + "mlp.up_proj.weight", mlp, hidden);
        layer.down = linear(p + "mlp.down_proj.weight", hidden, mlp);
    }
    if (config_.tie_word_embeddings) {
        lm_head_ = linear("model.embed_tokens.weight", config_.vocab_size, hidden);
    } else {
        upload_half("model.embed_tokens.weight", embedding_);
        lm_head_ = linear("lm_head.weight", config_.vocab_size, hidden);
    }
}

// A block is laid out as [layer][keys, values][kv head][position][head_dim], as
// in the CPU backend.
void CudaBackend::reset_kv(std::size_t num_blocks, std::size_t block_tokens) {
    if (num_blocks == 0 || block_tokens == 0 || num_blocks > std::numeric_limits<BlockId>::max()) {
        throw Error(ErrorCode::invalid_argument, "backend: invalid KV pool size");
    }
    const std::size_t block_elements = 2 * config_.num_layers * config_.kv_dim() * block_tokens;
    if (block_elements == 0 ||
        num_blocks > std::numeric_limits<std::size_t>::max() / sizeof(Half) / block_elements) {
        throw Error(ErrorCode::invalid_argument, "backend: KV pool size overflows");
    }
    kv_ = Device<Half>();  // free the old pool first
    num_blocks_ = 0;
    block_tokens_ = 0;
    kv_.reserve(num_blocks * block_elements);
    check(cudaMemset(kv_.get(), 0, num_blocks * block_elements * sizeof(Half)), "clearing KV");
    num_blocks_ = num_blocks;
    block_tokens_ = block_tokens;
    block_elements_ = block_elements;
}

void CudaBackend::copy_block(BlockId from, BlockId to) {
    if (from >= num_blocks_ || to >= num_blocks_) {
        throw Error(ErrorCode::invalid_argument, "backend: block id out of range");
    }
    if (from != to) {
        check(cudaMemcpy(kv_.get() + to * block_elements_, kv_.get() + from * block_elements_,
                         block_elements_ * sizeof(Half), cudaMemcpyDeviceToDevice),
              "copying a block");
    }
}

void CudaBackend::trace(const char* name, std::size_t layer, const float* data, std::size_t count) {
    if (!trace_) {
        return;
    }
    host_trace_.resize(count);
    check(cudaMemcpy(host_trace_.data(), data, count * sizeof(float), cudaMemcpyDeviceToHost),
          "tracing");
    trace_(name, layer, host_trace_);
}

void CudaBackend::trace_half(const char* name, std::size_t layer, const Half* data,
                             std::size_t count) {
    if (!trace_) {
        return;
    }
    widened_.reserve(count);
    cuda::widen(data, widened_.get(), to_int(count), stream_);
    trace(name, layer, widened_.get(), count);
}

// Each token attends to itself and every earlier position of its sequence.
void CudaBackend::attention(std::size_t layer, std::size_t rows) {
    const std::size_t heads = config_.num_heads;
    const std::size_t dim = config_.head_dim();
    const std::size_t kv_heads = config_.num_kv_heads;
    const std::size_t head_stride = block_tokens_ * dim;
    const cuda::KvLayout layout{to_int(block_tokens_), to_int(dim),
                                static_cast<long long>(block_elements_),
                                static_cast<long long>(head_stride)};
    const Half* keys = kv_.get() + layer * 2 * kv_heads * head_stride;
    const Half* values = keys + kv_heads * head_stride;
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));

    // Rows are grouped so that the scores of a group fit in the scratch space.
    for (std::size_t first = 0; first < rows;) {
        std::size_t count = 0;
        std::size_t longest = 0;
        while (first + count < rows) {
            const std::size_t length =
                std::max(longest, static_cast<std::size_t>(host_spans_[first + count].length));
            if (count > 0 && (count + 1) * heads * length > max_scores_) {
                break;
            }
            longest = length;
            ++count;
        }
        scores_.reserve(count * heads * longest);
        cuda::attention_scores(q_.get() + first * heads * dim, keys, blocks_.get(),
                               spans_.get() + first, scores_.get(), to_int(count), to_int(heads),
                               to_int(heads / kv_heads), to_int(longest), scale, layout, stream_);
        check(cudaGetLastError(), "attention scores");
        cuda::attention_values(scores_.get(), values, blocks_.get(), spans_.get() + first,
                               attended_.get() + first * heads * dim, to_int(count), to_int(heads),
                               to_int(heads / kv_heads), to_int(longest), layout, stream_);
        check(cudaGetLastError(), "attention values");
        first += count;
    }
}

void CudaBackend::forward(std::span<const SequenceBatch> batch, std::span<float> logits) {
    const std::size_t logit_rows =
        flatten_batch(batch, config_, block_tokens_, num_blocks_, logits.size(), rows_);
    const std::size_t n = rows_.size();
    if (n == 0) {
        return;
    }
    const std::size_t hidden = config_.hidden_size;
    const std::size_t mlp = config_.intermediate_size;
    const std::size_t kv = config_.kv_dim();
    const std::size_t dim = config_.head_dim();
    const std::size_t heads = config_.num_heads;
    const std::size_t kv_heads = config_.num_kv_heads;
    const std::size_t half = dim / 2;
    const std::size_t vocab = config_.vocab_size;
    const auto tile = static_cast<std::size_t>(cuda::kTile);
    // Matrix multiplication works on whole tiles; the extra rows hold whatever
    // was there, and no other row's result depends on them.
    const std::size_t padded = round_up(n, tile);

    // Where each sequence's blocks and each row's keys are.
    host_blocks_.clear();
    std::vector<int> first_block(batch.size());
    for (std::size_t s = 0; s < batch.size(); ++s) {
        first_block[s] = to_int(host_blocks_.size());
        for (const BlockId block : batch[s].blocks) {
            host_blocks_.push_back(to_int(block));
        }
    }
    host_tokens_.resize(n);
    host_spans_.resize(n);
    host_slots_.resize(n);
    for (std::size_t r = 0; r < n; ++r) {
        const BatchRow& row = rows_[r];
        host_tokens_[r] = row.token;
        host_spans_[r] = {first_block[row.sequence], to_int(row.position + 1)};
        const BlockId block = batch[row.sequence].blocks[row.position / block_tokens_];
        host_slots_[r] = static_cast<long long>(block) * static_cast<long long>(block_elements_) +
                         static_cast<long long>((row.position % block_tokens_) * dim);
    }
    host_cos_.resize(n * half);
    host_sin_.resize(n * half);
    rotary_tables(rows_, config_, host_cos_, host_sin_);
    blocks_.upload(host_blocks_.data(), host_blocks_.size());
    tokens_.upload(host_tokens_.data(), n);
    spans_.upload(host_spans_.data(), n);
    slots_.upload(host_slots_.data(), n);
    cos_.upload(host_cos_.data(), host_cos_.size());
    sin_.upload(host_sin_.data(), host_sin_.size());

    x_.reserve(padded * hidden);
    normed_.reserve(padded * hidden);
    q_.reserve(padded * hidden);
    k_.reserve(padded * kv);
    v_.reserve(padded * kv);
    attended_.reserve(padded * hidden);
    projected_.reserve(padded * hidden);
    gate_.reserve(padded * mlp);
    up_.reserve(padded * mlp);
    activated_.reserve(padded * mlp);

    const Device<Half>& embedding = config_.tie_word_embeddings ? lm_head_.weights : embedding_;
    cuda::embed(embedding.get(), tokens_.get(), x_.get(), to_int(n), to_int(hidden), stream_);
    check(cudaGetLastError(), "embedding");
    trace("embed", 0, x_.get(), n * hidden);

    const std::size_t head_stride = block_tokens_ * dim;
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];

        cuda::rms_norm(x_.get(), nullptr, layer.input_norm.get(), config_.rms_norm_eps,
                       normed_.get(), to_int(n), to_int(hidden), stream_);
        multiply(layer.q, normed_, q_.get(), padded);
        multiply(layer.k, normed_, k_.get(), padded);
        multiply(layer.v, normed_, v_.get(), padded);

        cuda::rotate_queries(q_.get(), layer.q_bias.get(), cos_.get(), sin_.get(), to_int(n),
                             to_int(heads), to_int(dim), stream_);
        Half* keys = kv_.get() + i * 2 * kv_heads * head_stride;
        cuda::store(k_.get(), layer.k_bias.get(), cos_.get(), sin_.get(), keys, slots_.get(),
                    to_int(n), to_int(kv_heads), to_int(dim), static_cast<long long>(head_stride),
                    stream_);
        cuda::store(v_.get(), layer.v_bias.get(), nullptr, nullptr, keys + kv_heads * head_stride,
                    slots_.get(), to_int(n), to_int(kv_heads), to_int(dim),
                    static_cast<long long>(head_stride), stream_);
        check(cudaGetLastError(), "keys and values");

        attention(i, n);
        multiply(layer.o, attended_, projected_.get(), padded);
        trace("attn", i, projected_.get(), n * hidden);
        cuda::add(x_.get(), projected_.get(), to_int(n * hidden), stream_);

        cuda::rms_norm(x_.get(), nullptr, layer.post_norm.get(), config_.rms_norm_eps,
                       normed_.get(), to_int(n), to_int(hidden), stream_);
        multiply(layer.gate, normed_, gate_.get(), padded);
        multiply(layer.up, normed_, up_.get(), padded);
        cuda::silu_mul(gate_.get(), up_.get(), activated_.get(), to_int(n * mlp), stream_);
        multiply(layer.down, activated_, projected_.get(), padded);
        trace("mlp", i, projected_.get(), n * hidden);
        cuda::add(x_.get(), projected_.get(), to_int(n * hidden), stream_);
        check(cudaGetLastError(), "layer");
        trace("layer", i, x_.get(), n * hidden);
    }

    if (logit_rows == 0) {
        check(cudaStreamSynchronize(stream_), "forward");
        return;
    }
    // Only the requested rows go through the final norm and the output layer.
    host_from_.clear();
    std::size_t row = 0;
    for (const SequenceBatch& seq : batch) {
        row += seq.tokens.size() - seq.logit_rows;
        for (std::size_t i = 0; i < seq.logit_rows; ++i, ++row) {
            host_from_.push_back(to_int(row));
        }
    }
    from_.upload(host_from_.data(), host_from_.size());
    const std::size_t padded_out = round_up(logit_rows, tile);
    normed_.reserve(padded_out * hidden);
    logits_.reserve(padded_out * vocab);
    cuda::rms_norm(x_.get(), from_.get(), final_norm_.get(), config_.rms_norm_eps, normed_.get(),
                   to_int(logit_rows), to_int(hidden), stream_);
    check(cudaGetLastError(), "final norm");
    trace_half("norm", 0, normed_.get(), logit_rows * hidden);
    multiply(lm_head_, normed_, logits_.get(), padded_out);
    // Waits for everything queued before it.
    check(cudaMemcpy(logits.data(), logits_.get(), logit_rows * vocab * sizeof(float),
                     cudaMemcpyDeviceToHost),
          "reading the logits");
}

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(const ModelFile& model, CudaOptions options) {
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "no usable GPU");
    return std::make_unique<CudaBackend>(model, options);
}

}  // namespace miniserve
