#pragma once

// Block-quantized weight matrices. Each row is cut into blocks of 32 values
// with one half-precision scale per block, so an int8 matrix takes 34 bytes per
// block and an int4 matrix 18, the sizes of llama.cpp's Q8_0 and Q4_0.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "miniserve/runtime/thread_pool.hpp"

namespace miniserve {

inline constexpr std::size_t kQuantBlock = 32;

enum class QuantFormat : std::uint8_t {
    kInt8,  // values in [-127, 127], one byte each
    kInt4,  // values in [-8, 7], stored as value + 8, two to a byte
};

constexpr std::size_t quant_block_bytes(QuantFormat format) {
    return format == QuantFormat::kInt8 ? kQuantBlock : kQuantBlock / 2;
}

std::string_view name_of(QuantFormat format) noexcept;

struct QuantizedMatrix {
    QuantFormat format = QuantFormat::kInt8;
    std::size_t out = 0;                // rows
    std::size_t in = 0;                 // values per row; the last block is padded with zeros
    std::vector<std::uint16_t> scales;  // out x blocks(), binary16
    // out x blocks() x quant_block_bytes(format). In int4, value 2i of a block
    // is the low half of byte i and value 2i+1 the high half.
    std::vector<std::uint8_t> values;

    std::size_t blocks() const noexcept { return (in + kQuantBlock - 1) / kQuantBlock; }

    /// The stored integer for column `k` of row `row`, without the offset.
    int quantum(std::size_t row, std::size_t k) const noexcept;
    float scale(std::size_t row, std::size_t block) const noexcept;
    /// Writes the `in` values that row `row` now stands for.
    void dequantize_row(std::size_t row, float* out_values) const noexcept;
};

enum class ScaleChoice : std::uint8_t {
    kMaxAbs,  // the scale that just fits the largest value, as llama.cpp does
    kSearch,  // the scale among many with the least squared error per block
};

/// Quantizes a row-major out x in matrix.
QuantizedMatrix quantize(std::span<const float> weights, std::size_t out, std::size_t in,
                         QuantFormat format, ScaleChoice choice, ThreadPool* pool = nullptr);

/// Quantizes activations to int8, one scale per block of each row. `q` gets
/// rows x blocks x 32 values and `scales` rows x blocks. This is the reference:
/// the SIMD versions must produce the same bytes and bits.
void quantize_activations(const float* x, std::size_t rows, std::size_t in, std::int8_t* q,
                          float* scales);

}  // namespace miniserve
