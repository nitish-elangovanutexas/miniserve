// The integer matrix multiply. quant_kernels.cpp includes this once per
// instruction set, with MINISERVE_QK_TARGET naming the target, MINISERVE_QK_INLINE
// the same for helpers, and MINISERVE_QK_VNNI choosing the dot product.

// acc[i] += sum over the four bytes of lane i of u (unsigned) * s (signed).
MINISERVE_QK_INLINE __m256i dot_bytes(__m256i acc, __m256i u, __m256i s) {
#if MINISERVE_QK_VNNI
    return _mm256_dpbusd_avx_epi32(acc, u, s);
#else
    // maddubs saturates at 32767: the callers keep each pair of products below
    // that (at most 2 * 127 * 127, or 2 * 15 * 127).
    const __m256i pairs = _mm256_maddubs_epi16(u, s);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}

// MR rows by NP panels of 8 outputs.
template <bool Int4, std::size_t MR, std::size_t NP>
MINISERVE_QK_TARGET void micro_kernel(const Operands& op) {
    __m256 total[MR][NP];  // NOLINT(modernize-avoid-c-arrays)
#pragma GCC unroll 6
    for (std::size_t r = 0; r < MR; ++r) {
#pragma GCC unroll 4
        for (std::size_t p = 0; p < NP; ++p) {
            total[r][p] = _mm256_setzero_ps();
        }
    }
    constexpr std::size_t kChunkBytes = Int4 ? 16 : 32;
    const std::uint8_t* w = op.weights;
    for (std::size_t b = 0; b < op.blocks; ++b, w += kChunks * kChunkBytes) {
        __m256i acc[MR][NP];  // NOLINT(modernize-avoid-c-arrays)
#pragma GCC unroll 6
        for (std::size_t r = 0; r < MR; ++r) {
#pragma GCC unroll 4
            for (std::size_t p = 0; p < NP; ++p) {
                acc[r][p] = _mm256_setzero_si256();
            }
        }
#pragma GCC unroll 8
        for (std::size_t c = 0; c < kChunks; ++c) {
            __m256i weight[NP];  // NOLINT(modernize-avoid-c-arrays)
#pragma GCC unroll 4
            for (std::size_t p = 0; p < NP; ++p) {
                const std::uint8_t* at = w + p * op.weight_stride + c * kChunkBytes;
                if constexpr (Int4) {
                    weight[p] = unpack_nibbles(at);
                } else {
                    weight[p] = _mm256_load_si256(reinterpret_cast<const __m256i*>(at));
                }
            }
#pragma GCC unroll 6
            for (std::size_t r = 0; r < MR; ++r) {
                const __m256i x =
                    broadcast_four(op.q + r * op.blocks * kQuantBlock + b * kQuantBlock + 4 * c);
                if constexpr (Int4) {
#pragma GCC unroll 4
                    for (std::size_t p = 0; p < NP; ++p) {
                        acc[r][p] = dot_bytes(acc[r][p], weight[p], x);
                    }
                } else {
                    // |x| * (w with the sign of x) equals x * w.
                    const __m256i magnitude = _mm256_abs_epi8(x);
#pragma GCC unroll 4
                    for (std::size_t p = 0; p < NP; ++p) {
                        acc[r][p] = dot_bytes(acc[r][p], magnitude, _mm256_sign_epi8(weight[p], x));
                    }
                }
            }
        }
#pragma GCC unroll 6
        for (std::size_t r = 0; r < MR; ++r) {
            const __m256 x_scale = _mm256_set1_ps(op.x_scales[r * op.blocks + b]);
#pragma GCC unroll 4
            for (std::size_t p = 0; p < NP; ++p) {
                __m256i sum = acc[r][p];
                if constexpr (Int4) {
                    // The stored weights are offset by 8: take 8 * sum(x) back out.
                    sum =
                        _mm256_sub_epi32(sum, _mm256_set1_epi32(8 * op.x_sums[r * op.blocks + b]));
                }
                const __m128i halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    op.w_scales + p * op.scale_stride + b * kOutputs));
                const __m256 scale = _mm256_mul_ps(_mm256_cvtph_ps(halves), x_scale);
                total[r][p] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), scale, total[r][p]);
            }
        }
    }
#pragma GCC unroll 6
    for (std::size_t r = 0; r < MR; ++r) {
#pragma GCC unroll 4
        for (std::size_t p = 0; p < NP; ++p) {
            const std::size_t offset = p * kOutputs;
            if (offset < op.valid) {
                _mm256_maskstore_ps(op.y + r * op.y_stride + offset, first_lanes(op.valid - offset),
                                    total[r][p]);
            }
        }
    }
}

template <bool Int4, std::size_t MR, std::size_t NP = max_panels(MR)>
MINISERVE_QK_TARGET void run_kernel(std::size_t panels, const Operands& op) {
    if constexpr (NP > 1) {
        if (panels < NP) {
            run_kernel<Int4, MR, NP - 1>(panels, op);
            return;
        }
    }
    micro_kernel<Int4, MR, NP>(op);
}

template <bool Int4>
MINISERVE_QK_TARGET void run_rows(std::size_t rows, std::size_t panels, const Operands& op) {
    switch (rows) {
        case 1:
            run_kernel<Int4, 1>(panels, op);
            break;
        case 2:
            run_kernel<Int4, 2>(panels, op);
            break;
        case 3:
            run_kernel<Int4, 3>(panels, op);
            break;
        case 4:
            run_kernel<Int4, 4>(panels, op);
            break;
        case 5:
            run_kernel<Int4, 5>(panels, op);
            break;
        default:
            run_kernel<Int4, kMaxRows>(panels, op);
            break;
    }
}
