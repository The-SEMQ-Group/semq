/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#ifndef SEMQ_POLAR_NEON_H
#define SEMQ_POLAR_NEON_H

#include <arm_neon.h>

/* Every legal dimension is a multiple of sixteen. Drop the sign bit
 * before the unsigned maximum so infinities and all NaNs compare high. */
static inline int polar_finite(const float* x, uint32_t d) {
    uint32x4_t largest = vdupq_n_u32(0);
    for (uint32_t i = 0; i < d; i += 4u) {
        uint32x4_t bits = vreinterpretq_u32_f32(vld1q_f32(x + i));
        largest = vmaxq_u32(largest, vshlq_n_u32(bits, 1));
    }
    return vmaxvq_u32(largest) < UINT32_C(0xff000000);
}

static inline uint8x8_t polar_pack8(uint64x2_t a, uint64x2_t b, uint64x2_t c, uint64x2_t d) {
    const uint32x4_t lo = vmovn_high_u64(vmovn_u64(a), b);
    const uint32x4_t hi = vmovn_high_u64(vmovn_u64(c), d);
    return vmovn_u16(vmovn_high_u32(vmovn_u32(lo), hi));
}

/* The only fused operations are the two Horner steps in semq_phase_atan2_ref.
 * The zero pair uses a denominator of one and therefore an angle of zero. */
static inline uint64x2_t polar_sectors2(float64x2_t x, float64x2_t y) {
    const float64x2_t ax = vabsq_f64(x), ay = vabsq_f64(y);
    const float64x2_t hi = vmaxq_f64(ax, ay);
    const float64x2_t denom = vbslq_f64(vceqzq_f64(hi), vdupq_n_f64(1.0), hi);
    const float64x2_t t = vdivq_f64(vminq_f64(ax, ay), denom);
    const float64x2_t t2 = vmulq_f64(t, t);
    float64x2_t p = vfmaq_f64(vdupq_n_f64(SEMQ_PHASE_C3), vdupq_n_f64(SEMQ_PHASE_C5), t2);
    p = vfmaq_f64(vdupq_n_f64(SEMQ_PHASE_C1), p, t2);
    float64x2_t a = vmulq_f64(p, t);
    const float64x2_t pi = vdupq_n_f64(SEMQ_PI);
    a = vbslq_f64(vcgtq_f64(ay, ax), vsubq_f64(vdupq_n_f64(SEMQ_PI_HALF), a), a);
    a = vbslq_f64(vcltzq_f64(x), vsubq_f64(pi, a), a);
    a = vbslq_f64(vcltzq_f64(y), vnegq_f64(a), a);
    return vcvtq_u64_f64(vmulq_n_f64(vaddq_f64(a, pi), 64.0 / (2.0 * SEMQ_PI)));
}

static inline uint64_t polar_sectors8(const float* x) {
    const float32x4x2_t lo = vld2q_f32(x), hi = vld2q_f32(x + 8);
    const uint8x8_t q = polar_pack8(
        polar_sectors2(vcvt_f64_f32(vget_low_f32(lo.val[0])), vcvt_f64_f32(vget_low_f32(lo.val[1]))),
        polar_sectors2(vcvt_high_f64_f32(lo.val[0]), vcvt_high_f64_f32(lo.val[1])),
        polar_sectors2(vcvt_f64_f32(vget_low_f32(hi.val[0])), vcvt_f64_f32(vget_low_f32(hi.val[1]))),
        polar_sectors2(vcvt_high_f64_f32(hi.val[0]), vcvt_high_f64_f32(hi.val[1])));
    return vget_lane_u64(vreinterpret_u64_u8(vmin_u8(q, vdup_n_u8(63))), 0);
}

static inline uint64x2_t polar_bins2(float64x2_t x, float64x2_t y, double scale, double* radii) {
    const float64x2_t r2 = vaddq_f64(vmulq_f64(x, x), vmulq_f64(y, y));
    const float64x2_t r = vmulq_n_f64(vsqrtq_f64(r2), scale);
    vst1q_f64(radii, r);
    /* Each satisfied cut contributes an all-ones mask, i.e. minus one. */
    uint64x2_t bin = vdupq_n_u64(0);
    for (unsigned k = 0; k < 7u; ++k)
        bin = vsubq_u64(bin, vcgeq_f64(r, vdupq_n_f64(polar_cuts[k])));
    return bin;
}

static inline uint64_t polar_bins8(const float* x, double scale, double radii[8]) {
    const float32x4x2_t lo = vld2q_f32(x), hi = vld2q_f32(x + 8);
    const uint8x8_t bins = polar_pack8(
        polar_bins2(vcvt_f64_f32(vget_low_f32(lo.val[0])), vcvt_f64_f32(vget_low_f32(lo.val[1])),
                  scale, radii),
        polar_bins2(vcvt_high_f64_f32(lo.val[0]), vcvt_high_f64_f32(lo.val[1]), scale, radii + 2),
        polar_bins2(vcvt_f64_f32(vget_low_f32(hi.val[0])), vcvt_f64_f32(vget_low_f32(hi.val[1])),
                  scale, radii + 4),
        polar_bins2(vcvt_high_f64_f32(hi.val[0]), vcvt_high_f64_f32(hi.val[1]), scale, radii + 6));
    return vget_lane_u64(vreinterpret_u64_u8(bins), 0);
}

/* Only one rank can be partly funded. Per bin, low bits identify the
 * always-selected refinements and the next three identify that rank. */
typedef struct {
    uint8x8_t flags;
    unsigned remaining;
} polar_tail;

static inline polar_tail polar_make_tail(const layout* plan, const uint32_t counts[8]) {
    uint8_t allow[8] = {0};
    unsigned partial = 0;
    for (unsigned k = 0; k < KINDS; ++k) {
        for (unsigned b = 0; b < 8u; ++b) {
            if (plan->quota[k][b] == counts[b]) {
                allow[b] |= (uint8_t)(1u << k);
            } else if (plan->quota[k][b]) {
                allow[b] |= (uint8_t)(8u << k);
                partial = plan->quota[k][b];
            }
        }
    }
    return (polar_tail){vld1_u8(allow), partial};
}

static inline uint64_t polar_enables8(polar_tail* tail, uint64_t bins) {
    const uint64_t ones = UINT64_C(0x0101010101010101);
    const uint8x8_t flags = vtbl1_u8(tail->flags, vcreate_u8(bins));
    const uint8x8_t partial = vshr_n_u8(flags, 3);
    /* Multiplying eight byte-sized bits by ones gives inclusive prefix
     * sums. Each sum fits in a byte (at most eight), with no carry. */
    const uint64_t matches = vget_lane_u64(vreinterpret_u64_u8(vtst_u8(partial, partial)), 0);
    const uint64_t used = (matches & ones) * ones;
    const unsigned count = (unsigned)(used >> 56);
    const unsigned take = tail->remaining < count ? tail->remaining : count;
    tail->remaining -= take;
    const uint8x8_t first = vcle_u8(vcreate_u8(used), vdup_n_u8((uint8_t)take));
    const uint8x8_t permit = vorr_u8(flags, vand_u8(partial, first));
    return vget_lane_u64(vreinterpret_u64_u8(permit), 0);
}

static inline void polar_write_tail(polar_tail* tail, layout* plan, uint8_t* row,
                                  uint64_t bins, uint64_t sectors, uint8_t fine) {
    const uint64_t ones = UINT64_C(0x0101010101010101);
    const uint64_t enables = polar_enables8(tail, bins);
    const uint64_t values[KINDS] = {sectors >> 1, sectors, spread(fine)};
    for (unsigned k = 0; k < KINDS; ++k) {
        const uint64_t mask = (enables >> k) & ones;
        const uint64_t prefix = mask * ones;
        /* Exclusive prefix sums place the selected bits in input order. */
        const uint8x8_t bits = vcreate_u8(mask & values[k]);
        const unsigned compact = vaddv_u8(vshl_u8(bits, vcreate_s8(prefix - mask)));
        const unsigned n = (unsigned)(prefix >> 56);
        const unsigned start = plan->cursor[k];
        const unsigned end = start + n;
        const unsigned shifted = compact << (start & 7u);
        /* At most two bytes. For n=0 OR zero into the preceding byte,
         * which is valid even if this cursor is at the end of the row. */
        row[(start - (n == 0u)) >> 3] |= (uint8_t)shifted;
        row[(end - 1u) >> 3] |= (uint8_t)(shifted >> 8);
        plan->cursor[k] = end;
    }
}

#endif
