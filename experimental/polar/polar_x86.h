/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#ifndef SEMQ_POLAR_X86_H
#define SEMQ_POLAR_X86_H

#include <immintrin.h>

/* Dimensions are multiples of 16. Check the whole input before writing
 * any output, including when a signalling NaN occurs in the last lane. */
static inline int polar_finite(const float* x, uint32_t d) {
    const __m256i exponent = _mm256_set1_epi32(0x7f800000);
    __m256i bad = _mm256_setzero_si256();
    for (uint32_t i = 0; i < d; i += 8u) {
        const __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(x + i));
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(bits, exponent), exponent));
    }
    return _mm256_testz_si256(bad, bad);
}

static inline void polar_load4(const float* src, __m256d* x, __m256d* y) {
    const __m128 lo = _mm_loadu_ps(src), hi = _mm_loadu_ps(src + 4);
    *x = _mm256_cvtps_pd(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0)));
    *y = _mm256_cvtps_pd(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1)));
}

static inline uint64_t polar_pack8(__m128i lo, __m128i hi) {
    return (uint64_t)_mm_cvtsi128_si64(_mm_packus_epi16(_mm_packus_epi32(lo, hi), _mm_setzero_si128()));
}

/* Match semq_phase_atan2_ref, including strict sign comparisons for -0.
 * Only the Horner steps fuse. Use 0/1 for the zero pair. */
static inline __m128i polar_sectors4(const float* src) {
    __m256d x, y;
    polar_load4(src, &x, &y);
    const __m256d zero = _mm256_setzero_pd(), sign = _mm256_set1_pd(-0.0);
    const __m256d ax = _mm256_andnot_pd(sign, x), ay = _mm256_andnot_pd(sign, y);
    const __m256d hi = _mm256_max_pd(ax, ay);
    const __m256d denom = _mm256_blendv_pd(hi, _mm256_set1_pd(1.0), _mm256_cmp_pd(hi, zero, _CMP_EQ_OQ));
    const __m256d t = _mm256_div_pd(_mm256_min_pd(ax, ay), denom);
    const __m256d t2 = _mm256_mul_pd(t, t);
    __m256d p = _mm256_fmadd_pd(_mm256_set1_pd(SEMQ_PHASE_C5), t2, _mm256_set1_pd(SEMQ_PHASE_C3));
    p = _mm256_fmadd_pd(p, t2, _mm256_set1_pd(SEMQ_PHASE_C1));
    __m256d a = _mm256_mul_pd(p, t);
    const __m256d pi = _mm256_set1_pd(SEMQ_PI);
    const __m256d complement = _mm256_sub_pd(_mm256_set1_pd(SEMQ_PI_HALF), a);
    a = _mm256_blendv_pd(a, complement, _mm256_cmp_pd(ay, ax, _CMP_GT_OQ));
    a = _mm256_blendv_pd(a, _mm256_sub_pd(pi, a), _mm256_cmp_pd(x, zero, _CMP_LT_OQ));
    a = _mm256_xor_pd(a, _mm256_and_pd(sign, _mm256_cmp_pd(y, zero, _CMP_LT_OQ)));
    const __m256d scaled = _mm256_mul_pd(_mm256_add_pd(a, pi), _mm256_set1_pd(64.0 / (2.0 * SEMQ_PI)));
    return _mm_min_epi32(_mm256_cvttpd_epi32(scaled), _mm_set1_epi32(63));
}

static inline uint64_t polar_sectors8(const float* x) {
    return polar_pack8(polar_sectors4(x), polar_sectors4(x + 8));
}

static inline __m128i polar_bins4(const float* src, double scale, double* radii) {
    __m256d x, y;
    polar_load4(src, &x, &y);
    const __m256d r2 = _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y));
    const __m256d r = _mm256_mul_pd(_mm256_sqrt_pd(r2), _mm256_set1_pd(scale));
    _mm256_storeu_pd(radii, r);
    __m256i bin = _mm256_setzero_si256();
    for (unsigned k = 0; k < 7u; ++k) {
        const __m256d mask = _mm256_cmp_pd(r, _mm256_set1_pd(polar_cuts[k]), _CMP_GE_OQ);
        bin = _mm256_sub_epi64(bin, _mm256_castpd_si256(mask));
    }
    /* Each bin fits in the low 32 bits of its lane. */
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(bin, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0)));
}

static inline uint64_t polar_bins8(const float* x, double scale, double radii[8]) {
    return polar_pack8(polar_bins4(x, scale, radii), polar_bins4(x + 8, scale, radii + 4));
}

#endif
