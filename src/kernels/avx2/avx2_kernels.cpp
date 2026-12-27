// AVX2 and FMA kernels. See the determinism contract in kernels.hpp: every
// output element goes through the same operations in the same order however the
// work around it is grouped.

#include <algorithm>
#include <cmath>

#include "gemm.hpp"
#include "miniserve/model/kernels.hpp"
#include "quant_kernels.hpp"
#include "vector.hpp"

namespace miniserve {
namespace {

using avx2::dot;
using avx2::first_lanes;
using avx2::horizontal_sum;
using avx2::kWidth;

// Dot products of one query with four rows at once, sharing the query loads.
// Each row is accumulated exactly as avx2::dot does it.
MINISERVE_AVX2 void dot4(const float* rows, std::size_t stride, const float* query, std::size_t n,
                         float* out) {
    const float* r0 = rows;
    const float* r1 = rows + stride;
    const float* r2 = rows + 2 * stride;
    const float* r3 = rows + 3 * stride;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 d0 = _mm256_setzero_ps();
    __m256 d1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 2 * kWidth <= n; i += 2 * kWidth) {
        const __m256 q0 = _mm256_loadu_ps(query + i);
        const __m256 q1 = _mm256_loadu_ps(query + i + kWidth);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), q0, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i + kWidth), q1, a1);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), q0, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i + kWidth), q1, b1);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), q0, c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i + kWidth), q1, c1);
        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), q0, d0);
        d1 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i + kWidth), q1, d1);
    }
    if (i + kWidth <= n) {
        const __m256 q0 = _mm256_loadu_ps(query + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), q0, a0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), q0, b0);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), q0, c0);
        d0 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), q0, d0);
        i += kWidth;
    }
    if (i < n) {
        const __m256i mask = first_lanes(n - i);
        const __m256 q1 = _mm256_maskload_ps(query + i, mask);
        a1 = _mm256_fmadd_ps(_mm256_maskload_ps(r0 + i, mask), q1, a1);
        b1 = _mm256_fmadd_ps(_mm256_maskload_ps(r1 + i, mask), q1, b1);
        c1 = _mm256_fmadd_ps(_mm256_maskload_ps(r2 + i, mask), q1, c1);
        d1 = _mm256_fmadd_ps(_mm256_maskload_ps(r3 + i, mask), q1, d1);
    }
    out[0] = horizontal_sum(_mm256_add_ps(a0, a1));
    out[1] = horizontal_sum(_mm256_add_ps(b0, b1));
    out[2] = horizontal_sum(_mm256_add_ps(c0, c1));
    out[3] = horizontal_sum(_mm256_add_ps(d0, d1));
}

// out[t] = dot(rows[t], query) for `count` rows of length n.
MINISERVE_AVX2 void dot_rows(const float* rows, std::size_t count, std::size_t n,
                             const float* query, float* out) {
    std::size_t t = 0;
    for (; t + 4 <= count; t += 4) {
        dot4(rows + t * n, n, query, n, out + t);
    }
    for (; t < count; ++t) {
        out[t] = dot(rows + t * n, query, n);
    }
}

class Avx2Linear final : public Linear {
public:
    // The row-major weights are not kept: the packed copy holds the same values.
    Avx2Linear(const SharedWeights& weights, std::size_t out_dim, std::size_t in_dim,
               KernelOptions options)
        : Linear(out_dim, in_dim), packed_(weights->data(), out_dim, in_dim), options_(options) {}

    void forward(const float* x, std::size_t rows, float* y) const override {
        const avx2::Gemm gemm{&packed_, options_.depth_block, options_.pack_activations};
        ThreadPool* pool = options_.pool;
        if (pool == nullptr || rows * out() * in() < kSerialBelow) {
            gemm(x, rows, y, 0, packed_.panels);
            return;
        }
        // Split over output panels when there are plenty, else over rows.
        const std::size_t shares = 4 * pool->size();
        if (packed_.panels >= shares) {
            // Multiples of 6, so that single rows still fill the micro-kernel.
            const std::size_t grain = (packed_.panels / shares / avx2::kRows + 1) * avx2::kRows;
            pool->parallel_for(packed_.panels, grain, [&](std::size_t begin, std::size_t end) {
                gemm(x, rows, y, begin, end);
            });
        } else {
            pool->parallel_for(rows, avx2::kRows, [&](std::size_t begin, std::size_t end) {
                gemm(x + begin * in(), end - begin, y + begin * out(), 0, packed_.panels);
            });
        }
    }

    void copy_weight_row(std::size_t row, float* values) const override {
        for (std::size_t k = 0; k < in(); ++k) {
            values[k] = packed_.at(row, k);
        }
    }

private:
    // Multiply-adds below which starting the other threads costs more than it
    // saves.
    static constexpr std::size_t kSerialBelow = 1U << 16U;

    avx2::PackedWeights packed_;
    KernelOptions options_;
};

class Avx2Kernels final : public Kernels {
public:
    Avx2Kernels(KernelOptions options, bool vnni) : options_(options), vnni_(vnni) {}

    std::string_view name() const noexcept override { return vnni_ ? "vnni" : "avx2"; }
    ThreadPool* pool() const noexcept override { return options_.pool; }

    std::unique_ptr<Linear> make_linear(SharedWeights weights, std::size_t out,
                                        std::size_t in) const override {
        return std::make_unique<Avx2Linear>(weights, out, in, options_);
    }

    std::unique_ptr<Linear> make_quantized_linear(SharedQuantized matrix) const override {
        return avx2::make_quantized_linear(*matrix, options_.pool, vnni_);
    }

    MINISERVE_AVX2 void rms_norm(const float* x, const float* weight, float eps, float* y,
                                 std::size_t n) const override {
        const float mean_square = dot(x, x, n) / static_cast<float>(n);
        const __m256 scale = _mm256_set1_ps(1.0F / std::sqrt(mean_square + eps));
        std::size_t i = 0;
        for (; i + kWidth <= n; i += kWidth) {
            const __m256 scaled = _mm256_mul_ps(_mm256_loadu_ps(x + i), scale);
            _mm256_storeu_ps(y + i, _mm256_mul_ps(scaled, _mm256_loadu_ps(weight + i)));
        }
        if (i < n) {
            const __m256i mask = first_lanes(n - i);
            const __m256 scaled = _mm256_mul_ps(_mm256_maskload_ps(x + i, mask), scale);
            _mm256_maskstore_ps(y + i, mask,
                                _mm256_mul_ps(scaled, _mm256_maskload_ps(weight + i, mask)));
        }
    }

    MINISERVE_AVX2 void rope(float* x, const float* cos, const float* sin,
                             std::size_t half) const override {
        for (std::size_t i = 0; i < half; i += kWidth) {
            const __m256i mask = first_lanes(half - i);
            const __m256 a = _mm256_maskload_ps(x + i, mask);
            const __m256 b = _mm256_maskload_ps(x + i + half, mask);
            const __m256 c = _mm256_maskload_ps(cos + i, mask);
            const __m256 s = _mm256_maskload_ps(sin + i, mask);
            _mm256_maskstore_ps(x + i, mask, _mm256_fmsub_ps(a, c, _mm256_mul_ps(b, s)));
            _mm256_maskstore_ps(x + i + half, mask, _mm256_fmadd_ps(b, c, _mm256_mul_ps(a, s)));
        }
    }

    MINISERVE_AVX2 void attention_scores(const float* rows, std::size_t count, std::size_t dim,
                                         const float* query, float scale,
                                         float* out) const override {
        dot_rows(rows, count, dim, query, out);
        const __m256 factor = _mm256_set1_ps(scale);
        for (std::size_t t = 0; t < count; t += kWidth) {
            const __m256i mask = first_lanes(count - t);
            _mm256_maskstore_ps(out + t, mask,
                                _mm256_mul_ps(_mm256_maskload_ps(out + t, mask), factor));
        }
    }

    MINISERVE_AVX2 void weighted_sum(const float* rows, std::size_t count, std::size_t dim,
                                     const float* weights, float* acc) const override {
        // Column blocks on the outside keep the accumulators in registers; each
        // element still receives the rows in order t = 0, 1, ...
        std::size_t i = 0;
        for (; i + 4 * kWidth <= dim; i += 4 * kWidth) {
            __m256 a0 = _mm256_loadu_ps(acc + i);
            __m256 a1 = _mm256_loadu_ps(acc + i + kWidth);
            __m256 a2 = _mm256_loadu_ps(acc + i + 2 * kWidth);
            __m256 a3 = _mm256_loadu_ps(acc + i + 3 * kWidth);
            for (std::size_t t = 0; t < count; ++t) {
                const float* row = rows + t * dim + i;
                const __m256 w = _mm256_broadcast_ss(weights + t);
                a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(row), a0);
                a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(row + kWidth), a1);
                a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(row + 2 * kWidth), a2);
                a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(row + 3 * kWidth), a3);
            }
            _mm256_storeu_ps(acc + i, a0);
            _mm256_storeu_ps(acc + i + kWidth, a1);
            _mm256_storeu_ps(acc + i + 2 * kWidth, a2);
            _mm256_storeu_ps(acc + i + 3 * kWidth, a3);
        }
        for (; i < dim; i += kWidth) {
            const __m256i mask = first_lanes(dim - i);
            __m256 a = _mm256_maskload_ps(acc + i, mask);
            for (std::size_t t = 0; t < count; ++t) {
                const __m256 w = _mm256_broadcast_ss(weights + t);
                a = _mm256_fmadd_ps(w, _mm256_maskload_ps(rows + t * dim + i, mask), a);
            }
            _mm256_maskstore_ps(acc + i, mask, a);
        }
    }

    MINISERVE_AVX2 void softmax(float* x, std::size_t n) const override {
        if (n == 0) {
            return;
        }
        float largest = x[0];
        for (std::size_t i = 1; i < n; ++i) {
            largest = std::max(largest, x[i]);
        }
        const __m256 shift = _mm256_set1_ps(largest);
        __m256 sum = _mm256_setzero_ps();
        for (std::size_t i = 0; i < n; i += kWidth) {
            const __m256i mask = first_lanes(n - i);
            const __m256 e = avx2::exp(_mm256_sub_ps(_mm256_maskload_ps(x + i, mask), shift));
            // Lanes past the end must not contribute to the sum.
            sum = _mm256_add_ps(sum, _mm256_and_ps(e, _mm256_castsi256_ps(mask)));
            _mm256_maskstore_ps(x + i, mask, e);
        }
        const __m256 total = _mm256_set1_ps(horizontal_sum(sum));
        for (std::size_t i = 0; i < n; i += kWidth) {
            const __m256i mask = first_lanes(n - i);
            _mm256_maskstore_ps(x + i, mask, _mm256_div_ps(_mm256_maskload_ps(x + i, mask), total));
        }
    }

    MINISERVE_AVX2 void silu_mul(const float* gate, const float* up, float* out,
                                 std::size_t n) const override {
        const __m256 one = _mm256_set1_ps(1.0F);
        const __m256 sign = _mm256_set1_ps(-0.0F);
        for (std::size_t i = 0; i < n; i += kWidth) {
            const __m256i mask = first_lanes(n - i);
            const __m256 g = _mm256_maskload_ps(gate + i, mask);
            const __m256 denominator = _mm256_add_ps(one, avx2::exp(_mm256_xor_ps(g, sign)));
            const __m256 activated = _mm256_div_ps(g, denominator);
            _mm256_maskstore_ps(out + i, mask,
                                _mm256_mul_ps(activated, _mm256_maskload_ps(up + i, mask)));
        }
    }

    MINISERVE_AVX2 void exp(float* x, std::size_t n) const override {
        for (std::size_t i = 0; i < n; i += kWidth) {
            const __m256i mask = first_lanes(n - i);
            _mm256_maskstore_ps(x + i, mask, avx2::exp(_mm256_maskload_ps(x + i, mask)));
        }
    }

private:
    KernelOptions options_;
    bool vnni_;
};

}  // namespace

std::unique_ptr<Kernels> make_avx2_kernels(KernelOptions options, bool vnni) {
    return std::make_unique<Avx2Kernels>(options, vnni);
}

}  // namespace miniserve
