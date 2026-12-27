#pragma once

// Small AVX2 building blocks. Every function carries the target attribute, and
// the translation units are built for the baseline CPU: with -mavx2 on a whole
// file, an inline function from a shared header could be emitted with AVX2
// instructions and then picked by the linker for code that runs on any CPU.

#include <immintrin.h>

#include <cstddef>
#include <cstdint>

#define MINISERVE_AVX2 __attribute__((target("avx2,fma")))
#define MINISERVE_AVX2_INLINE __attribute__((target("avx2,fma"), always_inline)) inline

namespace miniserve::avx2 {

inline constexpr std::size_t kWidth = 8;  // floats per register

/// All bits set in the first `n` of 8 lanes, for masked loads and stores.
MINISERVE_AVX2_INLINE __m256i first_lanes(std::size_t n) {
    const __m256i index = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(n)), index);
}

/// The sum of the 8 lanes, always added in the same order.
MINISERVE_AVX2_INLINE float horizontal_sum(__m256 v) {
    __m128 half = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    half = _mm_add_ss(half, _mm_movehdup_ps(half));
    return _mm_cvtss_f32(half);
}

/// e^x, after Cephes: split x into n ln 2 + r, approximate e^r by a polynomial
/// and scale by 2^n. Inputs are clamped to [-87.33, 88.37], so results never
/// become denormal or infinite; NaN stays NaN. The test suite bounds the
/// relative error.
MINISERVE_AVX2_INLINE __m256 exp(__m256 x) {
    // The operand order makes min and max return x when it is NaN.
    x = _mm256_max_ps(_mm256_set1_ps(-87.33654F), x);
    x = _mm256_min_ps(_mm256_set1_ps(88.37626F), x);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341F)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // ln 2 in two parts: the first is short enough that n times it is exact, so
    // the subtraction loses nothing. It is deliberately not the nearest float.
    // NOLINTNEXTLINE(modernize-use-std-numbers)
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375F), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4F), x);
    __m256 p = _mm256_set1_ps(1.9875691500e-4F);
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.3981999507e-3F));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(8.3334519073e-3F));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(4.1665795894e-2F));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(1.6666665459e-1F));
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(5.0000001201e-1F));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(x, x), x);
    p = _mm256_add_ps(p, _mm256_set1_ps(1.0F));
    const __m256i exponent =
        _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
}

/// Dot product with a fixed accumulation order for a given length: two
/// accumulators over 16 elements at a time, then one register, then the rest.
MINISERVE_AVX2_INLINE float dot(const float* a, const float* b, std::size_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; i + 2 * kWidth <= n; i += 2 * kWidth) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + kWidth), _mm256_loadu_ps(b + i + kWidth), s1);
    }
    if (i + kWidth <= n) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        i += kWidth;
    }
    if (i < n) {
        const __m256i mask = first_lanes(n - i);
        s1 = _mm256_fmadd_ps(_mm256_maskload_ps(a + i, mask), _mm256_maskload_ps(b + i, mask), s1);
    }
    return horizontal_sum(_mm256_add_ps(s0, s1));
}

}  // namespace miniserve::avx2
