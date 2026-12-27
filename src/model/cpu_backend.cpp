#include "miniserve/model/cpu_backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "miniserve/core/error.hpp"

namespace miniserve {
namespace {

void add_bias(float* rows, std::size_t count, const AlignedVector<float>& bias) {
    const std::size_t width = bias.size();
    for (std::size_t r = 0; r < count; ++r) {
        for (std::size_t i = 0; i < width; ++i) {
            rows[r * width + i] += bias[i];
        }
    }
}

void add_in_place(AlignedVector<float>& into, const AlignedVector<float>& other) {
    for (std::size_t i = 0; i < into.size(); ++i) {
        into[i] += other[i];
    }
}

// Rows per chunk for the per-row loops, which are cheap.
constexpr std::size_t kRowGrain = 8;

[[noreturn]] void bad_argument(const char* what) {
    throw Error(ErrorCode::invalid_argument, std::string("backend: ") + what);
}

}  // namespace

CpuBackend::CpuBackend(const ModelFile& model, std::unique_ptr<Kernels> kernels, Options options)
    : config_(model.config()), kernels_(std::move(kernels)) {
    const std::size_t hidden = config_.hidden_size;
    const std::size_t mlp = config_.intermediate_size;
    const std::size_t kv = config_.kv_dim();

    const auto quantized = [&](const std::string& name) {
        return !options.dequantize_weights && model.is_quantized(name);
    };
    const auto linear = [&](const std::string& name, std::size_t out, std::size_t in) {
        if (quantized(name)) {
            return kernels_->make_quantized_linear(
                std::make_shared<const QuantizedMatrix>(model.read_quantized(name)));
        }
        auto weights = std::make_shared<const AlignedVector<float>>(model.read_f32(name));
        return kernels_->make_linear(std::move(weights), out, in);
    };

    final_norm_ = model.read_f32("model.norm.weight");

    layers_.resize(config_.num_layers);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer& layer = layers_[i];
        layer.input_norm = model.read_f32(p + "input_layernorm.weight");
        layer.post_norm = model.read_f32(p + "post_attention_layernorm.weight");
        layer.q = linear(p + "self_attn.q_proj.weight", hidden, hidden);
        layer.q_bias = model.read_f32(p + "self_attn.q_proj.bias");
        layer.k = linear(p + "self_attn.k_proj.weight", kv, hidden);
        layer.k_bias = model.read_f32(p + "self_attn.k_proj.bias");
        layer.v = linear(p + "self_attn.v_proj.weight", kv, hidden);
        layer.v_bias = model.read_f32(p + "self_attn.v_proj.bias");
        layer.o = linear(p + "self_attn.o_proj.weight", hidden, hidden);
        layer.gate = linear(p + "mlp.gate_proj.weight", mlp, hidden);
        layer.up = linear(p + "mlp.up_proj.weight", mlp, hidden);
        layer.down = linear(p + "mlp.down_proj.weight", hidden, mlp);
    }

    // Tied: the output layer holds the only copy, and lookups read rows of it.
    if (config_.tie_word_embeddings) {
        lm_head_ = linear("model.embed_tokens.weight", config_.vocab_size, hidden);
    } else {
        embedding_ = std::make_shared<const AlignedVector<float>>(
            model.read_f32("model.embed_tokens.weight"));
        lm_head_ = linear("lm_head.weight", config_.vocab_size, hidden);
    }
}

void CpuBackend::reset_kv(std::size_t num_blocks, std::size_t block_tokens) {
    if (num_blocks == 0 || block_tokens == 0 || num_blocks > std::numeric_limits<BlockId>::max()) {
        bad_argument("invalid KV pool size");
    }
    const std::size_t block_floats = 2 * config_.num_layers * config_.kv_dim() * block_tokens;
    if (block_floats == 0 ||
        num_blocks > std::numeric_limits<std::size_t>::max() / sizeof(float) / block_floats) {
        bad_argument("KV pool size overflows");
    }
    kv_ = AlignedVector<float>(num_blocks * block_floats);
    num_blocks_ = num_blocks;
    block_tokens_ = block_tokens;
    block_floats_ = block_floats;
}

// A block is laid out as [layer][keys, values][kv head][position][head_dim].
float* CpuBackend::keys(BlockId block, std::size_t layer, std::size_t head) {
    const std::size_t head_floats = block_tokens_ * config_.head_dim();
    return kv_.data() + block * block_floats_ +
           (layer * 2 * config_.num_kv_heads + head) * head_floats;
}

float* CpuBackend::values(BlockId block, std::size_t layer, std::size_t head) {
    return keys(block, layer, head + config_.num_kv_heads);
}

void CpuBackend::copy_block(BlockId from, BlockId to) {
    if (from >= num_blocks_ || to >= num_blocks_) {
        bad_argument("block id out of range");
    }
    if (from != to) {
        std::copy_n(kv_.data() + from * block_floats_, block_floats_,
                    kv_.data() + to * block_floats_);
    }
}

void CpuBackend::trace(std::string_view name, std::size_t layer,
                       const AlignedVector<float>& data) const {
    if (trace_) {
        trace_(name, layer, std::span<const float>(data.data(), data.size()));
    }
}

// Applies rotary embeddings to queries and keys and writes keys and values of
// the new tokens into their sequence's blocks.
void CpuBackend::store_and_rotate(std::span<const SequenceBatch> batch, std::size_t layer, float* q,
                                  float* k, const float* v) {
    const std::size_t hidden = config_.hidden_size;
    const std::size_t dim = config_.head_dim();
    const std::size_t half = dim / 2;
    const std::size_t kv = config_.kv_dim();
    for (std::size_t r = 0; r < rows_.size(); ++r) {
        const Row& row = rows_[r];
        const float* cos = rope_cos_.data() + r * half;
        const float* sin = rope_sin_.data() + r * half;
        for (std::size_t h = 0; h < config_.num_heads; ++h) {
            kernels_->rope(q + r * hidden + h * dim, cos, sin, half);
        }
        const BlockId block = batch[row.sequence].blocks[row.position / block_tokens_];
        const std::size_t slot = row.position % block_tokens_;
        for (std::size_t h = 0; h < config_.num_kv_heads; ++h) {
            float* key = k + r * kv + h * dim;
            kernels_->rope(key, cos, sin, half);
            std::copy_n(key, dim, keys(block, layer, h) + slot * dim);
            std::copy_n(v + r * kv + h * dim, dim, values(block, layer, h) + slot * dim);
        }
    }
}

// Each token attends to itself and every earlier position of its sequence.
void CpuBackend::attention(std::span<const SequenceBatch> batch, std::size_t layer, const float* q,
                           float* out) {
    const std::size_t hidden = config_.hidden_size;
    const std::size_t dim = config_.head_dim();
    const std::size_t heads = config_.num_heads;
    const std::size_t heads_per_kv = heads / config_.num_kv_heads;
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));

    std::fill_n(out, rows_.size() * hidden, 0.0F);
    // Each (row, head) pair is independent; a row's cost grows with its
    // position, which dynamic scheduling absorbs.
    split(rows_.size() * heads, 1, [&](std::size_t begin, std::size_t end) {
        thread_local AlignedVector<float> scores;
        for (std::size_t task = begin; task < end; ++task) {
            const std::size_t r = task / heads;
            const std::size_t h = task % heads;
            const Row& row = rows_[r];
            const std::span<const BlockId> blocks = batch[row.sequence].blocks;
            const std::size_t length = row.position + 1;
            scores.resize(length);
            const std::size_t kv_head = h / heads_per_kv;
            const float* query = q + r * hidden + h * dim;
            float* result = out + r * hidden + h * dim;
            for (std::size_t t = 0; t < length; t += block_tokens_) {
                const BlockId block = blocks[t / block_tokens_];
                kernels_->attention_scores(keys(block, layer, kv_head),
                                           std::min(block_tokens_, length - t), dim, query, scale,
                                           scores.data() + t);
            }
            kernels_->softmax(scores.data(), length);
            for (std::size_t t = 0; t < length; t += block_tokens_) {
                const BlockId block = blocks[t / block_tokens_];
                kernels_->weighted_sum(values(block, layer, kv_head),
                                       std::min(block_tokens_, length - t), dim, scores.data() + t,
                                       result);
            }
        }
    });
}

void CpuBackend::forward(std::span<const SequenceBatch> batch, std::span<float> logits) {
    const std::size_t hidden = config_.hidden_size;
    const std::size_t mlp = config_.intermediate_size;
    const std::size_t kv = config_.kv_dim();
    const std::size_t dim = config_.head_dim();
    const std::size_t half = dim / 2;
    const std::size_t vocab = config_.vocab_size;

    // Validate everything before touching the cache.
    if (block_tokens_ == 0) {
        bad_argument("reset_kv has not been called");
    }
    rows_.clear();
    std::size_t logit_rows = 0;
    for (std::size_t s = 0; s < batch.size(); ++s) {
        const SequenceBatch& seq = batch[s];
        const std::size_t end = seq.start + seq.tokens.size();
        if (end < seq.start || end > config_.max_position_embeddings) {
            bad_argument("sequence longer than the model supports");
        }
        if (end > seq.blocks.size() * block_tokens_) {
            bad_argument("sequence has too few KV blocks");
        }
        if (std::any_of(seq.blocks.begin(), seq.blocks.end(),
                        [this](BlockId b) { return b >= num_blocks_; })) {
            bad_argument("block id out of range");
        }
        if (seq.logit_rows > seq.tokens.size()) {
            bad_argument("more logit rows than tokens");
        }
        for (std::size_t i = 0; i < seq.tokens.size(); ++i) {
            const TokenId token = seq.tokens[i];
            if (token < 0 || static_cast<std::size_t>(token) >= vocab) {
                bad_argument("token id out of range");
            }
            rows_.push_back({s, seq.start + i, token});
        }
        logit_rows += seq.logit_rows;
    }
    if (logits.size() != logit_rows * vocab) {
        bad_argument("logits buffer has the wrong size");
    }
    const std::size_t n = rows_.size();
    if (n == 0) {
        return;
    }

    rope_cos_.resize(n * half);
    rope_sin_.resize(n * half);
    for (std::size_t i = 0; i < half; ++i) {
        const float inverse_frequency =
            1.0F /
            std::pow(config_.rope_theta, static_cast<float>(2 * i) / static_cast<float>(dim));
        for (std::size_t r = 0; r < n; ++r) {
            const float angle = static_cast<float>(rows_[r].position) * inverse_frequency;
            rope_cos_[r * half + i] = std::cos(angle);
            rope_sin_[r * half + i] = std::sin(angle);
        }
    }

    AlignedVector<float> x(n * hidden);
    for (std::size_t r = 0; r < n; ++r) {
        const auto token = static_cast<std::size_t>(rows_[r].token);
        if (embedding_ == nullptr) {
            lm_head_->copy_weight_row(token, x.data() + r * hidden);
        } else {
            std::copy_n(embedding_->data() + token * hidden, hidden, x.data() + r * hidden);
        }
    }
    trace("embed", 0, x);

    AlignedVector<float> normed(n * hidden);
    AlignedVector<float> q(n * hidden);
    AlignedVector<float> k(n * kv);
    AlignedVector<float> v(n * kv);
    AlignedVector<float> attended(n * hidden);
    AlignedVector<float> projected(n * hidden);
    AlignedVector<float> gate(n * mlp);
    AlignedVector<float> up(n * mlp);

    for (std::size_t i = 0; i < layers_.size(); ++i) {
        const Layer& layer = layers_[i];

        split(n, kRowGrain, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                kernels_->rms_norm(x.data() + r * hidden, layer.input_norm.data(),
                                   config_.rms_norm_eps, normed.data() + r * hidden, hidden);
            }
        });
        layer.q->forward(normed.data(), n, q.data());
        layer.k->forward(normed.data(), n, k.data());
        layer.v->forward(normed.data(), n, v.data());
        add_bias(q.data(), n, layer.q_bias);
        add_bias(k.data(), n, layer.k_bias);
        add_bias(v.data(), n, layer.v_bias);

        store_and_rotate(batch, i, q.data(), k.data(), v.data());
        attention(batch, i, q.data(), attended.data());
        layer.o->forward(attended.data(), n, projected.data());
        trace("attn", i, projected);
        add_in_place(x, projected);

        split(n, kRowGrain, [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                kernels_->rms_norm(x.data() + r * hidden, layer.post_norm.data(),
                                   config_.rms_norm_eps, normed.data() + r * hidden, hidden);
            }
        });
        layer.gate->forward(normed.data(), n, gate.data());
        layer.up->forward(normed.data(), n, up.data());
        split(n, 1, [&](std::size_t begin, std::size_t end) {
            float* rows = gate.data() + begin * mlp;
            kernels_->silu_mul(rows, up.data() + begin * mlp, rows, (end - begin) * mlp);
        });
        layer.down->forward(gate.data(), n, projected.data());
        trace("mlp", i, projected);
        add_in_place(x, projected);
        trace("layer", i, x);
    }

    // Only the requested rows go through the final norm and the output layer.
    AlignedVector<float> last(logit_rows * hidden);
    std::size_t row = 0;
    std::size_t out = 0;
    for (const SequenceBatch& seq : batch) {
        row += seq.tokens.size() - seq.logit_rows;
        for (std::size_t i = 0; i < seq.logit_rows; ++i, ++row, ++out) {
            kernels_->rms_norm(x.data() + row * hidden, final_norm_.data(), config_.rms_norm_eps,
                               last.data() + out * hidden, hidden);
        }
    }
    trace("norm", 0, last);
    if (logit_rows > 0) {
        lm_head_->forward(last.data(), logit_rows, logits.data());
    }
}

}  // namespace miniserve
