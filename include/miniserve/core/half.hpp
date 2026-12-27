#pragma once

// IEEE binary16, converted exactly: quantization scales and F16 weights.

#include <bit>
#include <cstdint>

namespace miniserve {

inline float half_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = (h & 0x8000U) << 16U;
    const std::uint32_t exponent = (h >> 10U) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0x1FU) {  // infinity or NaN
        return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13U));
    }
    if (exponent == 0) {  // zero or subnormal: value is mantissa * 2^-24
        const float magnitude = static_cast<float>(mantissa) * 0x1p-24F;
        return sign != 0 ? -magnitude : magnitude;
    }
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (mantissa << 13U));
}

/// Rounds to the nearest half, ties to even, as the F16C instructions do.
inline std::uint16_t float_to_half(float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
    if (magnitude > 0x7F800000U) {  // NaN, kept quiet
        return static_cast<std::uint16_t>(sign | 0x7E00U | ((magnitude >> 13U) & 0x3FFU));
    }
    if (magnitude >= 0x477FF000U) {  // rounds to 65536 or more: infinity
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (magnitude < 0x38800000U) {  // below 2^-14: subnormal or zero
        // Adding 0.5 leaves the value, rounded to a multiple of 2^-24, in the
        // low bits of the sum.
        const float shifted = std::bit_cast<float>(magnitude) + 0.5F;
        return static_cast<std::uint16_t>(
            sign | (std::bit_cast<std::uint32_t>(shifted) - std::bit_cast<std::uint32_t>(0.5F)));
    }
    // Rebias the exponent, then round the 13 bits that are dropped.
    const std::uint32_t rebased = magnitude - 0x38000000U;
    const std::uint32_t rounded = (rebased + 0x0FFFU + ((rebased >> 13U) & 1U)) >> 13U;
    return static_cast<std::uint16_t>(sign | rounded);
}

}  // namespace miniserve
