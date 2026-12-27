#pragma once

#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "miniserve/core/aligned.hpp"
#include "miniserve/quant/quantized.hpp"
#include "miniserve/runtime/thread_pool.hpp"

namespace miniserve {

/// A weight matrix prepared for one kernel set (which may repack or quantize it).
class Linear {
public:
    virtual ~Linear() = default;

    /// x is rows x in(), y is rows x out(), both row-major. y = x * W^T, no bias.
    virtual void forward(const float* x, std::size_t rows, float* y) const = 0;

    /// Copies row `row` of W (in() values) to `out`: the embedding lookup of a
    /// tied model, which therefore needs no second copy of the matrix.
    virtual void copy_weight_row(std::size_t row, float* out) const = 0;

    std::size_t in() const noexcept { return in_; }
    std::size_t out() const noexcept { return out_; }

protected:
    Linear(std::size_t out, std::size_t in) : out_(out), in_(in) {}

private:
    std::size_t out_;
    std::size_t in_;
};

using SharedWeights = std::shared_ptr<const AlignedVector<float>>;
using SharedQuantized = std::shared_ptr<const QuantizedMatrix>;

/// Tuning knobs, exposed so that benchmarks can sweep them.
struct KernelOptions {
    /// Depth of one cache block in the matrix multiply. Each block is summed on
    /// its own, so the value also sets how much rounding error an output can
    /// gather: without blocking, the real model misses the parity tolerance.
    std::size_t depth_block = 128;
    /// Copy activations into the micro-kernel's order before multiplying.
    bool pack_activations = false;
    /// Threads to split work across; null runs everything on the caller. Must
    /// outlive the kernels and everything made from them.
    ThreadPool* pool = nullptr;
};

/// The numeric primitives of the forward pass. One implementation per ISA.
///
/// Contract relied on by the determinism guarantee: each output element is
/// accumulated in an order that depends only on its own inputs, never on the
/// number of rows, the thread count or how a sequence's tokens are split into
/// memory blocks.
class Kernels {
public:
    virtual ~Kernels() = default;

    virtual std::string_view name() const noexcept = 0;

    /// The pool from the options, for the loops around the kernels.
    virtual ThreadPool* pool() const noexcept = 0;

    /// `weights` is out x in, row-major (the Hugging Face layout).
    virtual std::unique_ptr<Linear> make_linear(SharedWeights weights, std::size_t out,
                                                std::size_t in) const = 0;

    /// The same product over quantized weights, with the activations quantized
    /// to int8. All kernel sets give bit-identical results for it.
    virtual std::unique_ptr<Linear> make_quantized_linear(SharedQuantized matrix) const = 0;

    /// y[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
    virtual void rms_norm(const float* x, const float* weight, float eps, float* y,
                          std::size_t n) const = 0;

    /// Rotary embedding of one head vector of 2 * half values, in the Hugging
    /// Face layout (first half paired with second half).
    virtual void rope(float* x, const float* cos, const float* sin, std::size_t half) const = 0;

    /// out[t] = dot(rows[t], query) * scale, for `count` rows of length `dim`.
    virtual void attention_scores(const float* rows, std::size_t count, std::size_t dim,
                                  const float* query, float scale, float* out) const = 0;

    /// acc += weights[t] * rows[t], for t = 0 .. count-1 in that order.
    virtual void weighted_sum(const float* rows, std::size_t count, std::size_t dim,
                              const float* weights, float* acc) const = 0;

    virtual void softmax(float* x, std::size_t n) const = 0;

    /// out[i] = silu(gate[i]) * up[i]
    virtual void silu_mul(const float* gate, const float* up, float* out, std::size_t n) const = 0;

    /// x[i] = e^x[i], as used by softmax and silu_mul.
    virtual void exp(float* x, std::size_t n) const = 0;
};

/// The portable reference implementation. Written for clarity, not speed.
std::unique_ptr<Kernels> make_scalar_kernels(KernelOptions options = {});

/// Names of the kernel sets this CPU can run, slowest first.
std::vector<std::string_view> supported_kernels();

/// The named set, or if `name` is empty the one in the MINISERVE_KERNELS
/// environment variable, or else the fastest supported. Throws
/// Error(unsupported) if this CPU or build cannot run it.
std::unique_ptr<Kernels> make_kernels(std::string_view name = {}, KernelOptions options = {});

}  // namespace miniserve
