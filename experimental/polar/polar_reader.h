/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#ifndef SEMQ_POLAR_READER_H
#define SEMQ_POLAR_READER_H

/* Consume eight consecutive pairs per call, in increasing block order.
 * An index packs a radial representative and a sector as (r << 7) | q. */
#ifdef POLAR_NEON_TAIL

typedef struct {
    polar_tail tail;
    uint32_t cursor[KINDS];
} polar_reader;

static inline polar_reader polar_reader_begin(const uint8_t* row, uint32_t stride) {
    const uint8_t* radial = row + 4u * stride;
    uint32_t counts[8] = {0};
    uint32_t j = 0;
    /* Intersect the three radial bit planes. At most 128 matches per
     * vector, so the byte reduction cannot overflow. */
    for (; j + 16u <= stride; j += 16u) {
        const uint8x16_t a = vld1q_u8(radial + j);
        const uint8x16_t b = vld1q_u8(radial + stride + j);
        const uint8x16_t c = vld1q_u8(radial + 2u * stride + j);
        const uint8x16_t bc[4] = {
            vmvnq_u8(vorrq_u8(b, c)), vbicq_u8(b, c), vbicq_u8(c, b), vandq_u8(b, c)
        };
        for (unsigned k = 0; k < 4u; ++k) {
            counts[2u * k] += vaddvq_u8(vcntq_u8(vbicq_u8(bc[k], a)));
            counts[2u * k + 1u] += vaddvq_u8(vcntq_u8(vandq_u8(bc[k], a)));
        }
    }
    for (; j < stride; ++j) {
        uint64_t bins = read_three_planes(radial + j, stride);
        for (unsigned i = 0; i < 8u; ++i) {
            ++counts[bins & 7u];
            bins >>= 8;
        }
    }
    const layout plan = allocate_bits(stride * 8u, counts);
    polar_reader reader;
    reader.tail = polar_make_tail(&plan, counts);
    memcpy(reader.cursor, plan.cursor, sizeof(reader.cursor));
    return reader;
}

/* Expand a bit plane into eight byte lanes. Every byte of this 2 KiB
 * table is a constant. Entry i has bit k of i in byte k. */
#define POLAR_EXP4(x) (x), ((x) | 1u), ((x) | 0x100u), ((x) | 0x101u)
#define POLAR_EXP16(x) POLAR_EXP4(x), POLAR_EXP4((x) | 0x10000u), \
                     POLAR_EXP4((x) | 0x1000000u), POLAR_EXP4((x) | 0x1010000u)
#define POLAR_EXP64(x) POLAR_EXP16(x), POLAR_EXP16((x) | UINT64_C(0x100000000)), \
                     POLAR_EXP16((x) | UINT64_C(0x10000000000)), POLAR_EXP16((x) | UINT64_C(0x10100000000))
static const uint64_t polar_expanded[256] = {
    POLAR_EXP64(0), POLAR_EXP64(UINT64_C(0x1000000000000)),
    POLAR_EXP64(UINT64_C(0x100000000000000)), POLAR_EXP64(UINT64_C(0x101000000000000))
};
#undef POLAR_EXP64
#undef POLAR_EXP16
#undef POLAR_EXP4

/* Invert the encoder's compaction. Every selected lane consumes the bit
 * at its exclusive prefix count. Clamp a little-endian two-byte
 * window to the row, including an empty block at its end. At that
 * boundary the shift is 16, so explicitly widen before shifting. */
static inline uint8x8_t polar_expand8(const uint8_t* row, uint32_t m, uint32_t* cursor, uint64_t mask) {
    const uint64_t prefix = mask * UINT64_C(0x0101010101010101);
    const unsigned n = (unsigned)(prefix >> 56);
    const unsigned start = *cursor;
    const unsigned end = start + n;
    *cursor = end;
    const unsigned offset = (start >> 3) < m - 1u ? start >> 3 : m - 2u;
    uint16_t word;
    memcpy(&word, row + offset, sizeof word);
    const uint8x8_t bits = vdup_n_u8((uint8_t)((unsigned)word >> (start - 8u * offset)));
    const uint8x8_t lanes = vcreate_u8(mask);
    const int8x8_t shift = vreinterpret_s8_u8(vsub_u8(lanes, vcreate_u8(prefix)));
    return vand_u8(vshl_u8(bits, shift), lanes);
}

static inline void polar_keys8(const uint8_t* row, uint32_t stride, uint32_t j,
                             polar_reader* reader, uint16_t keys[8]) {
    const uint64_t ones = UINT64_C(0x0101010101010101);
    const uint8_t* p = row + j;
    const uint64_t bins = polar_expanded[p[4u * stride]] | (polar_expanded[p[5u * stride]] << 1) |
                          (polar_expanded[p[6u * stride]] << 2);
    const uint64_t angles = polar_expanded[p[0]] | (polar_expanded[p[stride]] << 1) |
                            (polar_expanded[p[2u * stride]] << 2) | (polar_expanded[p[3u * stride]] << 3);
    const uint64_t permit = polar_enables8(&reader->tail, bins);
    uint8x8_t q = vcreate_u8(angles | (ones << 4));
    for (unsigned k = A5; k <= A6; ++k) {
        const uint64_t mask = (permit >> k) & ones;
        const uint8x8_t bits = polar_expand8(row, stride * 8u, &reader->cursor[k], mask);
        q = vorr_u8(vshl_u8(q, vcreate_s8(mask)), bits);
    }
    q = vsub_u8(q, vdup_n_u8(16));
    const uint64_t mask = (permit >> R4) & ones;
    const uint8x8_t bits = polar_expand8(row, stride * 8u, &reader->cursor[R4], mask);
    const uint8x8_t r = vadd_u8(vcreate_u8(3u * bins + mask), bits);
    vst1q_u16(keys, vsliq_n_u16(vmovl_u8(q), vmovl_u8(r), 7));
}

#else

typedef struct {
    layout plan;
    uint32_t seen[8];
} polar_reader;

static inline polar_reader polar_reader_begin(const uint8_t* row, uint32_t stride) {
    return (polar_reader){read_layout(row, stride), {0}};
}

static inline void polar_keys8(const uint8_t* row, uint32_t stride, uint32_t j,
                             polar_reader* reader, uint16_t keys[8]) {
    layout* plan = &reader->plan;
    uint64_t bins = read_three_planes(row + 4u * stride + j, stride);
    uint64_t angles = read_three_planes(row + j, stride) | (spread(row[3u * stride + j]) << 3);
    for (unsigned i = 0; i < 8u; ++i) {
        const unsigned b = (unsigned)bins & 7u;
        const unsigned ordinal = reader->seen[b]++;
        const unsigned a5 = ordinal < plan->quota[A5][b];
        const unsigned a6 = ordinal < plan->quota[A6][b];
        const unsigned r4 = ordinal < plan->quota[R4][b];
        unsigned q = 16u + ((unsigned)angles & 15u);
        q = (q << a5) | read_bit(row, &plan->cursor[A5], a5);
        q = (q << a6) | read_bit(row, &plan->cursor[A6], a6);
        const unsigned r = 3u * b + r4 + read_bit(row, &plan->cursor[R4], r4);
        keys[i] = (uint16_t)((r << 7) | (q - 16u));
        bins >>= 8;
        angles >>= 8;
    }
}

#endif
#endif
