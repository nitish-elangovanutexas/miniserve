#include <algorithm>
#include <array>
#include <cmath>

#include "miniserve/core/error.hpp"
#include "miniserve/core/half.hpp"
#include "miniserve/quant/quantized.hpp"

namespace miniserve {
namespace {

using Block = std::array<float, kQuantBlock>;
using Quanta = std::array<int, kQuantBlock>;

struct Range {
    int low;
    int high;
};

constexpr Range range_of(QuantFormat format) {
    return format == QuantFormat::kInt8 ? Range{-127, 127} : Range{-8, 7};
}

// Quantizes with the given scale (after rounding it to binary16, as it will be
// stored) and returns the squared error.
double try_scale(const Block& x, float scale, Range range, Quanta& q, std::uint16_t& stored) {
    stored = float_to_half(scale);
    const float d = half_to_float(stored);
    const float inverse = d != 0.0F ? 1.0F / d : 0.0F;
    double error = 0;
    for (std::size_t i = 0; i < kQuantBlock; ++i) {
        const float rounded = std::nearbyint(x[i] * inverse);
        q[i] = static_cast<int>(
            std::clamp(rounded, static_cast<float>(range.low), static_cast<float>(range.high)));
        const double difference = double{x[i]} - double{static_cast<float>(q[i]) * d};
        error += difference * difference;
    }
    return error;
}

// The scale that maps the largest magnitude to the end of the range. For int4
// that is -8, which has one more step than +7, so the sign of the scale is
// chosen to put the largest value there.
float max_abs_scale(const Block& x, QuantFormat format) {
    float largest = 0;
    for (const float v : x) {
        if (std::fabs(v) > std::fabs(largest)) {
            largest = v;
        }
    }
    return format == QuantFormat::kInt8 ? std::fabs(largest) / 127.0F : largest / -8.0F;
}

void quantize_block(const Block& x, QuantFormat format, ScaleChoice choice, Quanta& best,
                    std::uint16_t& best_scale) {
    const Range range = range_of(format);
    const float base = max_abs_scale(x, format);
    double best_error = try_scale(x, base, range, best, best_scale);
    if (choice == ScaleChoice::kMaxAbs || base == 0.0F) {
        return;
    }
    Quanta q{};
    std::uint16_t stored = 0;
    const auto consider = [&](float scale) {
        const double error = try_scale(x, scale, range, q, stored);
        if (error < best_error) {
            best_error = error;
            best = q;
            best_scale = stored;
        }
    };
    // Shrinking the scale clips the largest values but spaces the rest more
    // finely. For each candidate, also try the scale that fits its rounding
    // best in the least-squares sense.
    constexpr int kSteps = 40;
    const int signs = format == QuantFormat::kInt4 ? 2 : 1;
    for (int sign = 0; sign < signs; ++sign) {
        const float signed_base = sign == 0 ? base : -base;
        for (int step = 0; step <= kSteps; ++step) {
            consider(signed_base * (0.7F + 0.01F * static_cast<float>(step)));
            double xq = 0;
            double qq = 0;
            for (std::size_t i = 0; i < kQuantBlock; ++i) {
                xq += double{x[i]} * q[i];
                qq += double{static_cast<float>(q[i])} * q[i];
            }
            if (qq > 0) {
                consider(static_cast<float>(xq / qq));
            }
        }
    }
}

}  // namespace

std::string_view name_of(QuantFormat format) noexcept {
    return format == QuantFormat::kInt8 ? "int8" : "int4";
}

int QuantizedMatrix::quantum(std::size_t row, std::size_t k) const noexcept {
    const std::size_t block = (row * blocks() + k / kQuantBlock) * quant_block_bytes(format);
    const std::size_t i = k % kQuantBlock;
    if (format == QuantFormat::kInt8) {
        return static_cast<std::int8_t>(values[block + i]);
    }
    const unsigned byte = values[block + i / 2];
    return static_cast<int>((byte >> (4U * (i % 2))) & 0xFU) - 8;
}

float QuantizedMatrix::scale(std::size_t row, std::size_t block) const noexcept {
    return half_to_float(scales[row * blocks() + block]);
}

void QuantizedMatrix::dequantize_row(std::size_t row, float* out_values) const noexcept {
    for (std::size_t k = 0; k < in; ++k) {
        out_values[k] = static_cast<float>(quantum(row, k)) * scale(row, k / kQuantBlock);
    }
}

QuantizedMatrix quantize(std::span<const float> weights, std::size_t out, std::size_t in,
                         QuantFormat format, ScaleChoice choice, ThreadPool* pool) {
    if (out == 0 || in == 0 || weights.size() / out != in || weights.size() % out != 0) {
        throw Error(ErrorCode::invalid_argument, "quantize: bad shape");
    }
    if (!std::all_of(weights.begin(), weights.end(), [](float w) { return std::isfinite(w); })) {
        throw Error(ErrorCode::invalid_argument, "quantize: weights must be finite");
    }
    QuantizedMatrix matrix{.format = format, .out = out, .in = in, .scales = {}, .values = {}};
    const std::size_t blocks = matrix.blocks();
    const std::size_t bytes = quant_block_bytes(format);
    matrix.scales.resize(out * blocks);
    matrix.values.resize(out * blocks * bytes);

    const auto rows = [&](std::size_t begin, std::size_t end) {
        Block x{};
        Quanta q{};
        for (std::size_t row = begin; row < end; ++row) {
            for (std::size_t b = 0; b < blocks; ++b) {
                const std::size_t first = b * kQuantBlock;
                const std::size_t count = std::min(kQuantBlock, in - first);
                x.fill(0.0F);
                std::copy_n(weights.data() + row * in + first, count, x.begin());
                quantize_block(x, format, choice, q, matrix.scales[row * blocks + b]);
                std::uint8_t* out_bytes = matrix.values.data() + (row * blocks + b) * bytes;
                for (std::size_t i = 0; i < kQuantBlock; ++i) {
                    if (format == QuantFormat::kInt8) {
                        out_bytes[i] = static_cast<std::uint8_t>(q[i]);
                    } else {
                        const auto nibble = static_cast<unsigned>(q[i] + 8);
                        out_bytes[i / 2] = static_cast<std::uint8_t>(out_bytes[i / 2] |
                                                                     (nibble << (4U * (i % 2))));
                    }
                }
            }
        }
    };
    if (pool != nullptr) {
        pool->parallel_for(out, 1, rows);
    } else {
        rows(0, out);
    }
    return matrix;
}

void quantize_activations(const float* x, std::size_t rows, std::size_t in, std::int8_t* q,
                          float* scales) {
    const std::size_t blocks = (in + kQuantBlock - 1) / kQuantBlock;
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t b = 0; b < blocks; ++b) {
            const std::size_t first = b * kQuantBlock;
            const std::size_t count = std::min(kQuantBlock, in - first);
            const float* values = x + row * in + first;
            float largest = 0;
            for (std::size_t i = 0; i < count; ++i) {
                largest = std::max(largest, std::fabs(values[i]));
            }
            scales[row * blocks + b] = largest / 127.0F;
            const float inverse = largest != 0.0F ? 127.0F / largest : 0.0F;
            std::int8_t* out = q + (row * blocks + b) * kQuantBlock;
            for (std::size_t i = 0; i < kQuantBlock; ++i) {
                const float scaled = i < count ? std::nearbyint(values[i] * inverse) : 0.0F;
                // Infinities and NaN end up here as NaN, which has no int8
                // value; -127 is what the SIMD conversion yields.
                out[i] = static_cast<std::int8_t>(
                    std::isnan(scaled) ? -127.0F : std::clamp(scaled, -127.0F, 127.0F));
            }
        }
    }
}

}  // namespace miniserve
