#pragma once

// Y = X * W^T for activations X (rows x in) and weights W (out x in), after
// BLIS. The weights are repacked once, at load, into panels of 16 outputs. A
// micro-kernel multiplies a few rows by a few panels with the accumulators in
// registers; the depth `in` is cut into blocks so that one panel's share of a
// block stays in the L1 cache.
//
// Determinism: every output is the sum, block by block, of a chain of fused
// multiply-adds over k in increasing order. Which rows and outputs share a
// micro-kernel call changes nothing.

#include <algorithm>

#include "miniserve/core/aligned.hpp"
#include "vector.hpp"

namespace miniserve::avx2 {

inline constexpr std::size_t kPanel = 2 * kWidth;  // outputs per packed panel
inline constexpr std::size_t kRows = 6;            // rows per full micro-kernel

/// Weights in panel order: panel p holds, for each k, W[16p .. 16p+15][k].
/// Panels past the last output are padded with zeros.
struct PackedWeights {
    PackedWeights(const float* weights, std::size_t out_dim, std::size_t in_dim)
        : out(out_dim),
          in(in_dim),
          panels((out_dim + kPanel - 1) / kPanel),
          data(panels * in_dim * kPanel, 0.0F) {
        for (std::size_t o = 0; o < out; ++o) {
            float* column = data.data() + (o / kPanel) * in * kPanel + o % kPanel;
            for (std::size_t k = 0; k < in; ++k) {
                column[k * kPanel] = weights[o * in + k];
            }
        }
    }

    const float* panel(std::size_t p) const { return data.data() + p * in * kPanel; }
    float at(std::size_t o, std::size_t k) const {
        return panel(o / kPanel)[k * kPanel + o % kPanel];
    }

    std::size_t out;
    std::size_t in;
    std::size_t panels;
    AlignedVector<float> data;
};

/// One micro-kernel's operands for one depth block.
struct Block {
    const float* x;          // first row, first k of the block
    std::size_t row_stride;  // from one row of x to the next
    std::size_t k_stride;    // from one k to the next within a row
    const float* panels;     // first panel, first k of the block
    std::size_t panel_stride;
    std::size_t depth;
    float* y;  // first row, first output
    std::size_t y_stride;
    std::size_t valid;  // outputs that exist among the panels' columns
    bool first;         // store the block's sum, or add it to y
};

MINISERVE_AVX2_INLINE void store(const Block& block, std::size_t row, std::size_t offset,
                                 __m256 sum) {
    const __m256i mask = first_lanes(block.valid - offset);
    float* y = block.y + row * block.y_stride + offset;
    if (!block.first) {
        sum = _mm256_add_ps(_mm256_maskload_ps(y, mask), sum);
    }
    _mm256_maskstore_ps(y, mask, sum);
}

// The loops over rows and panels are fully unrolled so that the accumulators
// stay in registers; without that GCC also writes each one to the stack on every
// step of k.
template <std::size_t MR, std::size_t NP>
MINISERVE_AVX2 void micro_kernel(const Block& block) {
    // A built-in array: std::array drops the vector type's alignment attribute.
    __m256 acc[MR][NP][2];  // NOLINT(modernize-avoid-c-arrays)
#pragma GCC unroll 6
    for (std::size_t r = 0; r < MR; ++r) {
#pragma GCC unroll 6
        for (std::size_t p = 0; p < NP; ++p) {
            acc[r][p][0] = _mm256_setzero_ps();
            acc[r][p][1] = _mm256_setzero_ps();
        }
    }
    const float* x = block.x;
    const float* w = block.panels;
    for (std::size_t k = 0; k < block.depth; ++k, x += block.k_stride, w += kPanel) {
#pragma GCC unroll 6
        for (std::size_t p = 0; p < NP; ++p) {
            const __m256 w0 = _mm256_load_ps(w + p * block.panel_stride);
            const __m256 w1 = _mm256_load_ps(w + p * block.panel_stride + kWidth);
#pragma GCC unroll 6
            for (std::size_t r = 0; r < MR; ++r) {
                const __m256 a = _mm256_broadcast_ss(x + r * block.row_stride);
                acc[r][p][0] = _mm256_fmadd_ps(a, w0, acc[r][p][0]);
                acc[r][p][1] = _mm256_fmadd_ps(a, w1, acc[r][p][1]);
            }
        }
    }
    // Unrolled too: a variable index into acc would force it into memory.
#pragma GCC unroll 6
    for (std::size_t r = 0; r < MR; ++r) {
#pragma GCC unroll 12
        for (std::size_t half = 0; half < 2 * NP; ++half) {
            const std::size_t offset = half * kWidth;
            if (offset < block.valid) {
                store(block, r, offset, acc[r][half / 2][half % 2]);
            }
        }
    }
}

/// The most panels MR rows can take while keeping 12 accumulators.
constexpr std::size_t max_panels(std::size_t rows) {
    return rows >= 4 ? 1 : kRows / rows;
}

template <std::size_t MR, std::size_t NP = max_panels(MR)>
MINISERVE_AVX2 void run_kernel(std::size_t panels, const Block& block) {
    if constexpr (NP > 1) {
        if (panels < NP) {
            run_kernel<MR, NP - 1>(panels, block);
            return;
        }
    }
    micro_kernel<MR, NP>(block);
}

/// Multiplies `rows` rows by panels [first_panel, last_panel).
struct Gemm {
    const PackedWeights* weights;
    std::size_t depth_block;
    bool pack_rows;  // copy each block of activations into interleaved order

    MINISERVE_AVX2 void operator()(const float* x, std::size_t rows, float* y,
                                   std::size_t first_panel, std::size_t last_panel) const {
        const std::size_t in = weights->in;
        const std::size_t out = weights->out;
        for (std::size_t k = 0; k < in; k += depth_block) {
            const std::size_t depth = std::min(depth_block, in - k);
            for (std::size_t row = 0; row < rows; row += kRows) {
                const std::size_t mr = std::min(kRows, rows - row);
                Block block{.x = x + row * in + k,
                            .row_stride = in,
                            .k_stride = 1,
                            .panels = nullptr,
                            .panel_stride = in * kPanel,
                            .depth = depth,
                            .y = nullptr,
                            .y_stride = out,
                            .valid = 0,
                            .first = k == 0};
                if (pack_rows && mr > 1) {
                    block.x = interleave(block.x, in, mr, depth);
                    block.row_stride = 1;
                    block.k_stride = mr;
                }
                for (std::size_t p = first_panel; p < last_panel;) {
                    const std::size_t take = std::min(max_panels(mr), last_panel - p);
                    block.panels = weights->panel(p) + k * kPanel;
                    block.y = y + row * out + p * kPanel;
                    block.valid = std::min(take * kPanel, out - p * kPanel);
                    dispatch(mr, take, block);
                    p += take;
                }
            }
        }
    }

private:
    static const float* interleave(const float* x, std::size_t stride, std::size_t rows,
                                   std::size_t depth) {
        thread_local AlignedVector<float> buffer;
        buffer.resize(rows * depth);
        for (std::size_t k = 0; k < depth; ++k) {
            for (std::size_t r = 0; r < rows; ++r) {
                buffer[k * rows + r] = x[r * stride + k];
            }
        }
        return buffer.data();
    }

    MINISERVE_AVX2 static void dispatch(std::size_t rows, std::size_t panels, const Block& block) {
        switch (rows) {
            case 1:
                run_kernel<1>(panels, block);
                break;
            case 2:
                run_kernel<2>(panels, block);
                break;
            case 3:
                run_kernel<3>(panels, block);
                break;
            case 4:
                run_kernel<4>(panels, block);
                break;
            case 5:
                run_kernel<5>(panels, block);
                break;
            default:
                run_kernel<kRows>(panels, block);
                break;
        }
    }
};

}  // namespace miniserve::avx2
