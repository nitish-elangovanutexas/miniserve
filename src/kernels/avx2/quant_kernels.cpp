// Matrix multiply over block-quantized weights. The activations are quantized
// to int8 per block of 32, each block's dot product is an exact integer, and
// the blocks are summed in float in increasing order, so every output has the
// same bits as the scalar reference whatever the batch or thread count.
//
// Weights are repacked at load into panels of 8 outputs. Within a panel's
// block, each of the 8 chunks holds 4 inputs for all 8 outputs: one register,
// matched against 4 activations broadcast to every lane.

#include "quant_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "miniserve/core/aligned.hpp"
#include "miniserve/core/half.hpp"
#include "miniserve/quant/quantized.hpp"
#include "vector.hpp"

namespace miniserve::avx2 {
namespace {

constexpr std::size_t kOutputs = 8;  // per panel
constexpr std::size_t kChunks = kQuantBlock / 4;
constexpr std::size_t kMaxRows = 6;

struct Operands {
    const std::uint8_t* weights;  // first panel of the call
    std::size_t weight_stride;    // from one panel to the next, in bytes
    const std::uint16_t* w_scales;
    std::size_t scale_stride;
    const std::int8_t* q;  // first row's quantized activations
    const float* x_scales;
    const std::int32_t* x_sums;  // only filled for int4
    std::size_t blocks;
    float* y;
    std::size_t y_stride;
    std::size_t valid;  // outputs that exist among the panels' columns
};

constexpr std::size_t max_panels(std::size_t rows) {
    if (rows >= 4) {
        return 1;
    }
    return rows >= 2 ? 2 : 4;
}

MINISERVE_AVX2_INLINE __m256i broadcast_four(const std::int8_t* bytes) {
    std::int32_t four = 0;
    std::memcpy(&four, bytes, sizeof(four));
    return _mm256_set1_epi32(four);
}

// 32 values of 4 bits from 16 bytes, low half first, as bytes 0..15.
MINISERVE_AVX2_INLINE __m256i unpack_nibbles(const std::uint8_t* packed) {
    const __m256i wide =
        _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(packed)));
    return _mm256_and_si256(_mm256_or_si256(wide, _mm256_slli_epi16(wide, 4)),
                            _mm256_set1_epi8(0x0F));
}

namespace with_avx2 {
#define MINISERVE_QK_TARGET __attribute__((target("avx2,fma,f16c")))
#define MINISERVE_QK_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#define MINISERVE_QK_VNNI 0
#include "quant_kernel.inc"
#undef MINISERVE_QK_TARGET
#undef MINISERVE_QK_INLINE
#undef MINISERVE_QK_VNNI
}  // namespace with_avx2

namespace with_vnni {
#define MINISERVE_QK_TARGET __attribute__((target("avx2,fma,f16c,avxvnni")))
#define MINISERVE_QK_INLINE __attribute__((target("avx2,fma,f16c,avxvnni"), always_inline)) inline
#define MINISERVE_QK_VNNI 1
#include "quant_kernel.inc"
#undef MINISERVE_QK_TARGET
#undef MINISERVE_QK_INLINE
#undef MINISERVE_QK_VNNI
}  // namespace with_vnni

// The same bytes and scales as miniserve::quantize_activations, plus each
// block's sum of quanta.
MINISERVE_AVX2 void quantize_rows(const float* x, std::size_t rows, std::size_t in, std::int8_t* q,
                                  float* scales, std::int32_t* sums) {
    const std::size_t blocks = (in + kQuantBlock - 1) / kQuantBlock;
    const __m256 sign = _mm256_set1_ps(-0.0F);
    // packs interleaves the two halves of the registers; this undoes it.
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::size_t first = b * kQuantBlock;
            const std::size_t count = std::min(kQuantBlock, in - first);
            __m256 values[4];  // NOLINT(modernize-avoid-c-arrays)
            __m256 running = _mm256_setzero_ps();
            for (std::size_t i = 0; i < 4; ++i) {
                const std::size_t at = i * kWidth;
                values[i] = at < count ? _mm256_maskload_ps(x + row * in + first + at,
                                                            first_lanes(count - at))
                                       : _mm256_setzero_ps();
                // In this order a NaN is ignored, as std::max ignores it.
                running = _mm256_max_ps(_mm256_andnot_ps(sign, values[i]), running);
            }
            __m128 four =
                _mm_max_ps(_mm256_castps256_ps128(running), _mm256_extractf128_ps(running, 1));
            four = _mm_max_ps(four, _mm_movehl_ps(four, four));
            four = _mm_max_ss(four, _mm_movehdup_ps(four));
            const float largest = _mm_cvtss_f32(four);
            scales[row * blocks + b] = largest / 127.0F;
            const __m256 inverse = _mm256_set1_ps(largest != 0.0F ? 127.0F / largest : 0.0F);
            __m256i rounded[4];  // NOLINT(modernize-avoid-c-arrays)
            for (std::size_t i = 0; i < 4; ++i) {
                rounded[i] = _mm256_cvtps_epi32(_mm256_mul_ps(values[i], inverse));
            }
            __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(rounded[0], rounded[1]),
                                               _mm256_packs_epi32(rounded[2], rounded[3]));
            bytes = _mm256_permutevar8x32_epi32(bytes, order);
            bytes = _mm256_max_epi8(bytes, _mm256_set1_epi8(-127));
            // The padding of a short block is zero even if the scale is not.
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + (row * blocks + b) * kQuantBlock),
                                bytes);
            if (sums != nullptr) {
                const __m256i pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
                const __m256i quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
                __m128i half = _mm_add_epi32(_mm256_castsi256_si128(quads),
                                             _mm256_extracti128_si256(quads, 1));
                half = _mm_add_epi32(half, _mm_shuffle_epi32(half, 0x4E));
                half = _mm_add_epi32(half, _mm_shuffle_epi32(half, 0xB1));
                sums[row * blocks + b] = _mm_cvtsi128_si32(half);
            }
        }
    }
}

class QuantizedLinear final : public Linear {
public:
    QuantizedLinear(const QuantizedMatrix& matrix, ThreadPool* pool, bool vnni)
        : Linear(matrix.out, matrix.in),
          int4_(matrix.format == QuantFormat::kInt4),
          vnni_(vnni),
          pool_(pool),
          blocks_(matrix.blocks()),
          panels_((matrix.out + kOutputs - 1) / kOutputs),
          chunk_row_(int4_ ? 2 : 4),
          panel_bytes_(blocks_ * kChunks * kOutputs * chunk_row_),
          // Padding outputs stand for zero, which int4 stores as 8.
          weights_(panels_ * panel_bytes_, int4_ ? std::uint8_t{0x88} : std::uint8_t{0}),
          scales_(panels_ * blocks_ * kOutputs, 0) {
        const std::size_t block_bytes = quant_block_bytes(matrix.format);
        for (std::size_t o = 0; o < matrix.out; ++o) {
            for (std::size_t b = 0; b < blocks_; ++b) {
                const std::uint8_t* block = matrix.values.data() + (o * blocks_ + b) * block_bytes;
                for (std::size_t c = 0; c < kChunks; ++c) {
                    std::copy_n(block + c * chunk_row_, chunk_row_, weights_.data() + at(o, b, c));
                }
                scales_[(o / kOutputs) * blocks_ * kOutputs + b * kOutputs + o % kOutputs] =
                    matrix.scales[o * blocks_ + b];
            }
        }
    }

    void forward(const float* x, std::size_t rows, float* y) const override {
        // Quantized once here; the workers only read it.
        thread_local AlignedVector<std::int8_t> q;
        thread_local std::vector<float> x_scales;
        thread_local std::vector<std::int32_t> x_sums;
        q.resize(rows * blocks_ * kQuantBlock);
        x_scales.resize(rows * blocks_);
        x_sums.resize(int4_ ? rows * blocks_ : 0);
        quantize_rows(x, rows, in(), q.data(), x_scales.data(), int4_ ? x_sums.data() : nullptr);
        const Activations activations{q.data(), x_scales.data(), x_sums.data()};

        if (pool_ == nullptr || rows * out() * in() < kSerialBelow) {
            multiply(activations, 0, rows, y, 0, panels_);
            return;
        }
        const std::size_t shares = 4 * pool_->size();
        if (panels_ >= shares) {
            const std::size_t grain = (panels_ / shares / 4 + 1) * 4;
            pool_->parallel_for(panels_, grain, [&](std::size_t begin, std::size_t end) {
                multiply(activations, 0, rows, y, begin, end);
            });
        } else {
            pool_->parallel_for(rows, kMaxRows, [&](std::size_t begin, std::size_t end) {
                multiply(activations, begin, end, y, 0, panels_);
            });
        }
    }

    void copy_weight_row(std::size_t row, float* values) const override {
        for (std::size_t k = 0; k < in(); ++k) {
            const std::size_t b = k / kQuantBlock;
            const std::size_t i = k % kQuantBlock;
            const std::uint8_t* chunk = weights_.data() + at(row, b, i / 4);
            const int quantum =
                int4_
                    ? static_cast<int>((unsigned{chunk[(i % 4) / 2]} >> (4U * (i % 2))) & 0xFU) - 8
                    : int{static_cast<std::int8_t>(chunk[i % 4])};
            const std::uint16_t scale =
                scales_[(row / kOutputs) * blocks_ * kOutputs + b * kOutputs + row % kOutputs];
            values[k] = static_cast<float>(quantum) * half_to_float(scale);
        }
    }

private:
    static constexpr std::size_t kSerialBelow = 1U << 16U;

    struct Activations {
        const std::int8_t* q;
        const float* scales;
        const std::int32_t* sums;
    };

    // Byte offset of output o's four values in chunk c of block b.
    std::size_t at(std::size_t o, std::size_t b, std::size_t c) const {
        return (o / kOutputs) * panel_bytes_ + (b * kChunks + c) * kOutputs * chunk_row_ +
               (o % kOutputs) * chunk_row_;
    }

    void multiply(const Activations& x, std::size_t first_row, std::size_t last_row, float* y,
                  std::size_t first_panel, std::size_t last_panel) const {
        for (std::size_t row = first_row; row < last_row; row += kMaxRows) {
            const std::size_t rows = std::min(kMaxRows, last_row - row);
            for (std::size_t p = first_panel; p < last_panel;) {
                const std::size_t take = std::min(max_panels(rows), last_panel - p);
                const Operands op{
                    .weights = weights_.data() + p * panel_bytes_,
                    .weight_stride = panel_bytes_,
                    .w_scales = scales_.data() + p * blocks_ * kOutputs,
                    .scale_stride = blocks_ * kOutputs,
                    .q = x.q + row * blocks_ * kQuantBlock,
                    .x_scales = x.scales + row * blocks_,
                    .x_sums = int4_ ? x.sums + row * blocks_ : nullptr,
                    .blocks = blocks_,
                    .y = y + row * out() + p * kOutputs,
                    .y_stride = out(),
                    .valid = std::min(take * kOutputs, out() - p * kOutputs),
                };
                if (vnni_) {
                    int4_ ? with_vnni::run_rows<true>(rows, take, op)
                          : with_vnni::run_rows<false>(rows, take, op);
                } else {
                    int4_ ? with_avx2::run_rows<true>(rows, take, op)
                          : with_avx2::run_rows<false>(rows, take, op);
                }
                p += take;
            }
        }
    }

    bool int4_;
    bool vnni_;
    ThreadPool* pool_;
    std::size_t blocks_;
    std::size_t panels_;
    std::size_t chunk_row_;  // bytes holding one output's four values
    std::size_t panel_bytes_;
    AlignedVector<std::uint8_t> weights_;
    std::vector<std::uint16_t> scales_;
};

}  // namespace

std::unique_ptr<Linear> make_quantized_linear(const QuantizedMatrix& matrix, ThreadPool* pool,
                                              bool vnni) {
    return std::make_unique<QuantizedLinear>(matrix, pool, vnni);
}

}  // namespace miniserve::avx2
