// Scalar reference kernels. Every other kernel set is tested against these, so
// they stay deliberately plain.

#include <algorithm>
#include <cmath>

#include "miniserve/model/kernels.hpp"

namespace miniserve {
namespace {

// Summed in double: a single float accumulator drifted about eight times
// further from Transformers than Transformers drifts from itself.
float dot(const float* a, const float* b, std::size_t n) {
    double sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(sum);
}

class ScalarLinear final : public Linear {
public:
    ScalarLinear(SharedWeights weights, std::size_t out_dim, std::size_t in_dim, ThreadPool* pool)
        : Linear(out_dim, in_dim), weights_(std::move(weights)), pool_(pool) {}

    void forward(const float* x, std::size_t rows, float* y) const override {
        const float* w = weights_->data();
        const auto outputs = [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = 0; r < rows; ++r) {
                for (std::size_t o = begin; o < end; ++o) {
                    y[r * out() + o] = dot(x + r * in(), w + o * in(), in());
                }
            }
        };
        if (pool_ == nullptr) {
            outputs(0, out());
        } else {
            pool_->parallel_for(out(), out() / (8 * pool_->size()) + 1, outputs);
        }
    }

    void copy_weight_row(std::size_t row, float* values) const override {
        std::copy_n(weights_->data() + row * in(), in(), values);
    }

private:
    SharedWeights weights_;
    ThreadPool* pool_;
};

class ScalarKernels final : public Kernels {
public:
    explicit ScalarKernels(ThreadPool* pool) : pool_(pool) {}

    std::string_view name() const noexcept override { return "scalar"; }
    ThreadPool* pool() const noexcept override { return pool_; }

    std::unique_ptr<Linear> make_linear(SharedWeights weights, std::size_t out,
                                        std::size_t in) const override {
        return std::make_unique<ScalarLinear>(std::move(weights), out, in, pool_);
    }

    void rms_norm(const float* x, const float* weight, float eps, float* y,
                  std::size_t n) const override {
        const float mean_square = dot(x, x, n) / static_cast<float>(n);
        const float scale = 1.0F / std::sqrt(mean_square + eps);
        for (std::size_t i = 0; i < n; ++i) {
            y[i] = x[i] * scale * weight[i];
        }
    }

    void rope(float* x, const float* cos, const float* sin, std::size_t half) const override {
        for (std::size_t i = 0; i < half; ++i) {
            const float a = x[i];
            const float b = x[i + half];
            x[i] = a * cos[i] - b * sin[i];
            x[i + half] = b * cos[i] + a * sin[i];
        }
    }

    void attention_scores(const float* rows, std::size_t count, std::size_t dim, const float* query,
                          float scale, float* out) const override {
        for (std::size_t t = 0; t < count; ++t) {
            out[t] = dot(rows + t * dim, query, dim) * scale;
        }
    }

    void weighted_sum(const float* rows, std::size_t count, std::size_t dim, const float* weights,
                      float* acc) const override {
        for (std::size_t t = 0; t < count; ++t) {
            for (std::size_t i = 0; i < dim; ++i) {
                acc[i] += weights[t] * rows[t * dim + i];
            }
        }
    }

    void softmax(float* x, std::size_t n) const override {
        if (n == 0) {
            return;
        }
        const float max = *std::max_element(x, x + n);
        float sum = 0;
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i] - max);
            sum += x[i];
        }
        for (std::size_t i = 0; i < n; ++i) {
            x[i] /= sum;
        }
    }

    void silu_mul(const float* gate, const float* up, float* out, std::size_t n) const override {
        for (std::size_t i = 0; i < n; ++i) {
            out[i] = gate[i] / (1.0F + std::exp(-gate[i])) * up[i];
        }
    }

    void exp(float* x, std::size_t n) const override {
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = std::exp(x[i]);
        }
    }

private:
    ThreadPool* pool_;
};

}  // namespace

std::unique_ptr<Kernels> make_scalar_kernels(KernelOptions options) {
    return std::make_unique<ScalarKernels>(options.pool);
}

}  // namespace miniserve
