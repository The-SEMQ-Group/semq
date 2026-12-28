/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#include "polar.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <string.h>

#include "semq_phase_atan2.h"
#include "tables.h"

#if defined(__FAST_MATH__) || defined(_M_FP_FAST) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error POLAR requires strict floating-point semantics
#endif
_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 && sizeof(float) == 4,
               "POLAR requires binary32");
_Static_assert(DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && sizeof(double) == 8 && FLT_EVAL_METHOD == 0,
               "POLAR requires binary64 without excess precision");

static int valid_dim(uint32_t d) {
    return d >= 16u && d <= 65536u && d % 16u == 0u;
}

int polar_write_profile(uint32_t d, uint8_t* descriptor, size_t n) {
    if (!valid_dim(d) || descriptor == NULL || n != POLAR_PROFILE_BYTES)
        return POLAR_INVALID;
    memcpy(descriptor, "POL1", 4);
    for (unsigned k = 0; k < 4u; ++k)
        descriptor[4u + k] = (uint8_t)(d >> (8u * k));
    return POLAR_OK;
}

int polar_read_profile(const uint8_t* descriptor, size_t n, uint32_t* d) {
    if (descriptor == NULL || d == NULL || n != POLAR_PROFILE_BYTES || memcmp(descriptor, "POL1", 4))
        return POLAR_INVALID;
    uint32_t dim = 0;
    for (unsigned k = 0; k < 4u; ++k)
        dim |= (uint32_t)descriptor[4u + k] << (8u * k);
    if (!valid_dim(dim))
        return POLAR_INVALID;
    *d = dim;
    return POLAR_OK;
}

static int validate(uint32_t d, const uint8_t* row, size_t n, const void* vector) {
    if (!valid_dim(d) || row == NULL || vector == NULL || n != d / 2u)
        return POLAR_INVALID;
    /* Widening every binary32, including the least subnormal, must be exact. */
    const volatile float tiny = FLT_TRUE_MIN;
    if (fegetround() != FE_TONEAREST || (double)tiny != 0x1p-149)
        return POLAR_FP_ENV;
    return POLAR_OK;
}

enum { A5, A6, R4, KINDS };

typedef struct {
    uint32_t quota[KINDS][8];
    uint32_t cursor[KINDS];
} layout;

/* The 24 ranks are distinct across (kind, bin). A stable top-m selection
 * reduces to counting bins, then taking the first quota[kind][bin] planes.
 * Cursor order is independent of rank order. */
static layout allocate_bits(uint32_t m, const uint32_t counts[8]) {
    uint32_t by_rank[24];
    for (unsigned k = 0; k < KINDS; ++k)
        for (unsigned b = 0; b < 8u; ++b)
            by_rank[polar_priority[k][b]] = counts[b];

    uint32_t left = m;
    for (unsigned rank = 0; rank < 24u; ++rank) {
        if (by_rank[rank] > left)
            by_rank[rank] = left;
        left -= by_rank[rank];
    }

    layout plan;
    uint32_t next = 7u * m;
    for (unsigned k = 0; k < KINDS; ++k) {
        plan.cursor[k] = next;
        for (unsigned b = 0; b < 8u; ++b) {
            plan.quota[k][b] = by_rank[polar_priority[k][b]];
            next += plan.quota[k][b];
        }
    }
    return plan;
}

/* Each byte of a bit plane describes eight consecutive pairs. Extract
 * one bit per byte by multiplying by the sum of 2^(7*j), j=0..6.
 * Handle the eighth bit separately so adjacent terms cannot carry. */
static inline uint64_t spread(uint8_t byte) {
    uint64_t lo = (byte & 127u) * UINT64_C(0x0000040810204081);
    return (lo & UINT64_C(0x0001010101010101)) | ((uint64_t)(byte >> 7) << 56);
}

/* Inverse transpose. Bit 8*i contributes to bit 56+i of the product. */
static inline uint8_t gather(uint64_t lanes) {
    lanes &= UINT64_C(0x0101010101010101);
    return (uint8_t)((lanes * UINT64_C(0x0102040810204080)) >> 56);
}

static inline uint64_t read_three_planes(const uint8_t* p, uint32_t stride) {
    return spread(p[0]) | (spread(p[stride]) << 1) | (spread(p[2u * stride]) << 2);
}

/* The SIMD and scalar kernels pack eight pairs into a word. Pair i
 * occupies bits [8*i, 8*i+7]. Allocation and wire layout are shared. */
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__) && !defined(POLAR_FORCE_SCALAR)
#define POLAR_NEON_TAIL 1
#include "polar_neon.h"
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && defined(__FMA__) && \
    !defined(POLAR_FORCE_SCALAR) && !defined(__wasm__)
#include "polar_x86.h"
#else
static inline int polar_finite(const float* x, uint32_t d) {
    for (uint32_t i = 0; i < d; ++i)
        if (!isfinite(x[i]))
            return 0;
    return 1;
}

static inline double local_radius(const float* pair, double scale) {
    const double x = pair[0], y = pair[1];
    return sqrt(x * x + y * y) * scale;
}

/* A fixed-depth search also assigns exact ties to the upper bin. */
static inline unsigned classify(double r) {
    unsigned b = r >= polar_cuts[3] ? 4u : 0u;
    b += r >= polar_cuts[b + 1u] ? 2u : 0u;
    return b + (r >= polar_cuts[b]);
}

static inline uint64_t polar_bins8(const float* x, double scale, double radii[8]) {
    uint64_t bins = 0;
    for (unsigned i = 0; i < 8u; ++i) {
        radii[i] = local_radius(x + 2u * i, scale);
        bins |= (uint64_t)classify(radii[i]) << (8u * i);
    }
    return bins;
}

static inline uint64_t polar_sectors8(const float* x) {
    uint64_t sectors = 0;
    for (unsigned i = 0; i < 8u; ++i)
        sectors |= (uint64_t)semq_phase_sector(x[2u * i + 1u], x[2u * i], 64u) << (8u * i);
    return sectors;
}
#endif

#ifndef POLAR_NEON_TAIL
/* If take is zero, access the preceding (always valid) bit with a zero
 * mask. In particular, never access a byte past a full tail. */
static inline unsigned read_bit(const uint8_t* row, uint32_t* cursor, unsigned take) {
    *cursor += take;
    const uint32_t p = *cursor - 1u;
    return ((unsigned)row[p >> 3] >> (p & 7u)) & take;
}

static inline void append_bit(uint8_t* row, uint32_t* cursor, unsigned take, unsigned bit) {
    *cursor += take;
    const uint32_t p = *cursor - 1u;
    row[p >> 3] |= (uint8_t)((bit & take) << (p & 7u));
}
#endif

int polar_encode(uint32_t d, const float* x, uint8_t* row, size_t n) {
    const int status = validate(d, row, n, x);
    if (status != POLAR_OK)
        return status;
    if (!polar_finite(x, d))
        return POLAR_INVALID;

    const uint32_t m = d / 2u, stride = m / 8u;
    const double scale = sqrt((double)m);
    uint32_t counts[8] = {0};
    for (uint32_t j = 0; j < stride; ++j) {
        double radii[8];
        const uint64_t lanes = polar_bins8(x + 16u * j, scale, radii);
        /* Borrow the first angle plane until its sectors are available.
         * This avoids recomputing radii for the optional refinement. */
        unsigned fine = 0;
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned b = (unsigned)(lanes >> (8u * i)) & 7u;
            ++counts[b];
            fine |= (unsigned)(radii[i] >= polar_subcuts[b]) << i;
        }
        row[j] = (uint8_t)fine;
        for (unsigned k = 0; k < 3u; ++k)
            row[(4u + k) * stride + j] = gather(lanes >> k);
    }
    memset(row + 7u * stride, 0, stride);
    layout plan = allocate_bits(m, counts);
    /* A pair wins a refinement iff its occurrence is within the bin quota. */
#ifdef POLAR_NEON_TAIL
    polar_tail tail = polar_make_tail(&plan, counts);
#else
    uint32_t seen[8] = {0};
#endif
    for (uint32_t j = 0; j < stride; ++j) {
        uint64_t bins = read_three_planes(row + 4u * stride + j, stride);
        const uint64_t sectors = polar_sectors8(x + 16u * j);
#ifdef POLAR_NEON_TAIL
        polar_write_tail(&tail, &plan, row, bins, sectors, row[j]);
#else
        const unsigned fine = row[j];
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned q = (unsigned)(sectors >> (8u * i));
            const unsigned b = (unsigned)bins & 7u;
            bins >>= 8;
            const unsigned ordinal = seen[b]++;
            append_bit(row, &plan.cursor[A5], ordinal < plan.quota[A5][b], q >> 1);
            append_bit(row, &plan.cursor[A6], ordinal < plan.quota[A6][b], q);
            append_bit(row, &plan.cursor[R4], ordinal < plan.quota[R4][b], fine >> i);
        }
#endif
        for (unsigned k = 0; k < 4u; ++k)
            row[k * stride + j] = gather(sectors >> (k + 2u));
    }
    return POLAR_OK;
}

#ifndef POLAR_NEON_TAIL
static layout read_layout(const uint8_t* row, uint32_t stride) {
    uint32_t counts[8] = {0};
    for (uint32_t j = 0; j < stride; ++j) {
        uint64_t bins = read_three_planes(row + 4u * stride + j, stride);
        for (unsigned i = 0; i < 8u; ++i) {
            ++counts[bins & 7u];
            bins >>= 8;
        }
    }
    return allocate_bits(stride * 8u, counts);
}
#endif

#include "polar_reader.h"

static void scaled_radii(uint32_t m, double radii[24]) {
    const double scale = sqrt((double)m);
    /* Preserve division before multiplication, including on exact cuts. */
    for (unsigned b = 0; b < 8u; ++b) {
        radii[3u * b] = polar_radii[b] / scale;
        radii[3u * b + 1u] = polar_subradii[b][0] / scale;
        radii[3u * b + 2u] = polar_subradii[b][1] / scale;
    }
}

/* Emit raw coordinates, record keys for normalized decoding, or compute
 * only the query norm when neither output is requested. */
static double read_pairs(const uint8_t* row, uint32_t m, const double radii[24],
                         double* raw, float* unit) {
    const uint32_t stride = m / 8u;
    polar_reader reader = polar_reader_begin(row, stride);
    double sum = 0.0;
    for (uint32_t j = 0; j < stride; ++j) {
        uint16_t keys[8];
        polar_keys8(row, stride, j, &reader, keys);
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned q = keys[i] & 127u;
            const unsigned r = keys[i] >> 7;
            const double x = polar_unit[q][0] * radii[r];
            const double y = polar_unit[q][1] * radii[r];
            const uint32_t off = 16u * j + 2u * i;
            if (raw) {
                raw[off] = x;
                raw[off + 1u] = y;
            } else {
                sum += x * x;
                sum += y * y;
                if (unit)
                    memcpy(unit + off, &keys[i], sizeof(keys[i]));
            }
        }
    }
    if (unit) {
        const double norm = sqrt(sum);
        for (uint32_t i = 0; i < m; ++i) {
            uint16_t key;
            memcpy(&key, unit + 2u * i, sizeof(key));
            const double* u = polar_unit[key & 127u];
            const double amplitude = radii[key >> 7];
            unit[2u * i] = (float)((amplitude * u[0]) / norm);
            unit[2u * i + 1u] = (float)((amplitude * u[1]) / norm);
        }
    }
    return sum;
}

int polar_decode(uint32_t d, const uint8_t* row, size_t n, double* out) {
    const int status = validate(d, row, n, out);
    if (status == POLAR_OK) {
        double radii[24];
        scaled_radii(d / 2u, radii);
        read_pairs(row, d / 2u, radii, out, NULL);
    }
    return status;
}

int polar_decode_unit(uint32_t d, const uint8_t* row, size_t n, float* out) {
    const int status = validate(d, row, n, out);
    if (status == POLAR_OK) {
        double radii[24];
        scaled_radii(d / 2u, radii);
        read_pairs(row, d / 2u, radii, NULL, out);
    }
    return status;
}

typedef struct {
    float x, y;
} polar_pair;

/* A document is rounded before multiplication. The query instead rounds
 * after normalization, so these representatives are for documents only. */
static inline polar_pair document_pair(unsigned key, const double radii[24]) {
    const double* u = polar_unit[key & 127u];
    const double r = radii[key >> 7];
    return (polar_pair){(float)(u[0] * r), (float)(u[1] * r)};
}

/* Each document pair costs one byte on the wire. Below the setup cost,
 * compute only the representatives actually requested. */
static const polar_pair* prepare_pairs(polar_pair table[24u * 128u], const double radii[24],
                                       size_t rows_bytes) {
    if (rows_bytes < 24u * 112u)
        return NULL;
    for (unsigned r = 0; r < 24u; ++r)
        for (unsigned q = 0; q < 112u; ++q) {
            const unsigned key = 128u * r + q;
            table[key] = document_pair(key, radii);
        }
    return table;
}

/* Prepare just eight pairs of the query. The division must precede the
 * binary32 rounding to match polar_decode_unit. */
static void query_block(const uint16_t keys[8], const double radii[24], double norm,
                        polar_pair block[8]) {
    for (unsigned i = 0; i < 8u; ++i) {
        const double* u = polar_unit[keys[i] & 127u];
        const double r = radii[keys[i] >> 7];
        block[i].x = (float)((u[0] * r) / norm);
        block[i].y = (float)((u[1] * r) / norm);
    }
}

#ifdef POLAR_NEON_TAIL
static inline float64x2_t polar_load_pair(const polar_pair* pair) {
    _Static_assert(sizeof(polar_pair) == sizeof(float32x2_t), "two packed binary32 components required");
    float32x2_t f;
    memcpy(&f, pair, sizeof f);
    return vcvt_f64_f32(f);
}
#endif

static inline void score_block(const uint16_t keys[8], const polar_pair block[8],
                               const polar_pair* table, const double* radii,
                               double* dot, double* square) {
#ifdef POLAR_NEON_TAIL
    if (table) {
        /* Lanes accumulate dot and squared norm in x,y order. Both factors
         * are widened binary32, so their product is exact in binary64
         * (at most 48 significant bits). Explicit FMA gives the same round. */
        float64x2_t sums = {*dot, *square};
        for (unsigned i = 0; i < 8u; ++i) {
            const float64x2_t q = polar_load_pair(&block[i]);
            const float64x2_t v = polar_load_pair(&table[keys[i]]);
            sums = vfmaq_laneq_f64(sums, vzip1q_f64(q, v), v, 0);
            sums = vfmaq_laneq_f64(sums, vzip2q_f64(q, v), v, 1);
        }
        *dot = vgetq_lane_f64(sums, 0);
        *square = vgetq_lane_f64(sums, 1);
        return;
    }
#endif
    double a = *dot, b = *square;
    for (unsigned i = 0; i < 8u; ++i) {
        const polar_pair pair = table ? table[keys[i]] : document_pair(keys[i], radii);
        const double x = pair.x, y = pair.y;
        a += x * block[i].x;
        b += x * x;
        a += y * block[i].y;
        b += y * y;
    }
    *dot = a;
    *square = b;
}

int polar_score_rows(uint32_t d, const uint8_t* query, size_t query_bytes,
                     const uint8_t* rows, size_t rows_bytes, double* scores, size_t count) {
    const int status = validate(d, query, query_bytes, count ? (const void*)scores : query);
    if (status != POLAR_OK)
        return status;
    if (count > SIZE_MAX / query_bytes || rows_bytes != count * query_bytes ||
        (count && !rows))
        return POLAR_INVALID;
    if (!count)
        return POLAR_OK;

    const uint32_t m = d / 2u, stride = m / 8u;
    double radii[24];
    scaled_radii(m, radii);
    const double norm = sqrt(read_pairs(query, m, radii, NULL, NULL));

    polar_pair storage[24u * 128u];
    const polar_pair* table = prepare_pairs(storage, radii, rows_bytes);
    /* A tile shares a block of query pairs. Each row keeps independent
     * cursors and reductions in increasing coordinate order. */
    enum { TILE = 64 };
    while (count) {
        const unsigned n = count < TILE ? (unsigned)count : TILE;
        polar_reader readers[TILE];
        double dot[TILE] = {0}, square[TILE] = {0};
        for (unsigned t = 0; t < n; ++t)
            readers[t] = polar_reader_begin(rows + t * m, stride);
        polar_reader source = polar_reader_begin(query, stride);
        for (uint32_t j = 0; j < stride; ++j) {
            uint16_t keys[8];
            polar_pair block[8];
            polar_keys8(query, stride, j, &source, keys);
            query_block(keys, radii, norm, block);
            for (unsigned t = 0; t < n; ++t) {
                polar_keys8(rows + t * m, stride, j, &readers[t], keys);
                if (table)
                    score_block(keys, block, table, NULL, &dot[t], &square[t]);
                else
                    score_block(keys, block, NULL, radii, &dot[t], &square[t]);
            }
        }
        for (unsigned t = 0; t < n; ++t)
            scores[t] = dot[t] / sqrt(square[t]);
        scores += n;
        rows += n * m;
        count -= n;
    }
    return POLAR_OK;
}

/* The scalar reader holds the full quota matrix. Use a smaller document
 * tile there to bound the combined storage for readers and accumulators. */
enum {
    POLAR_QUERY_TILE = 32,
#ifdef POLAR_NEON_TAIL
    POLAR_ROW_TILE = 64,
#else
    POLAR_ROW_TILE = 32,
#endif
    POLAR_QUERY_STEP = 8,
    POLAR_ROW_STEP = 4
};
_Static_assert(POLAR_QUERY_TILE % POLAR_QUERY_STEP == 0 && POLAR_ROW_TILE % POLAR_ROW_STEP == 0,
               "internal tiles must contain whole SIMD groups");

/* One block of eight pairs per input. Queries are transposed so that
 * adjacent lanes reduce the same coordinate for independent queries. */
typedef struct {
    double x[8][POLAR_QUERY_TILE], y[8][POLAR_QUERY_TILE];
} polar_queries;

typedef struct {
    double xy[16];
} polar_document;

#ifdef POLAR_NEON_TAIL
/* Accumulate four documents against 2, 4 or 8 queries. Both operands
 * are widened binary32 values, hence each product fits exactly in
 * binary64. Each lane processes x then y in increasing pair order. */
static inline void polar_batch_dots(const polar_queries* query, unsigned first,
                                    const polar_document* doc, double dot[][POLAR_QUERY_TILE],
                                    unsigned width) {
    float64x2_t sums[POLAR_ROW_STEP][POLAR_QUERY_STEP / 2];
    for (unsigned t = 0; t < POLAR_ROW_STEP; ++t)
        for (unsigned k = 0; k < width / 2u; ++k)
            sums[t][k] = vld1q_f64(dot[t] + first + 2u * k);

    for (unsigned i = 0; i < 8u; ++i) {
        for (unsigned t = 0; t < POLAR_ROW_STEP; ++t) {
            const float64x2_t xy = vld1q_f64(doc[t].xy + 2u * i);
            for (unsigned k = 0; k < width / 2u; ++k) {
                const float64x2_t x = vld1q_f64(query->x[i] + first + 2u * k);
                const float64x2_t y = vld1q_f64(query->y[i] + first + 2u * k);
                sums[t][k] = vfmaq_laneq_f64(sums[t][k], x, xy, 0);
                sums[t][k] = vfmaq_laneq_f64(sums[t][k], y, xy, 1);
            }
        }
    }
    for (unsigned t = 0; t < POLAR_ROW_STEP; ++t)
        for (unsigned k = 0; k < width / 2u; ++k)
            vst1q_f64(dot[t] + first + 2u * k, sums[t][k]);
}
#endif

static void polar_batch_tile(uint32_t m, const uint8_t* queries, unsigned nq,
                             const uint8_t* rows, unsigned nr, double* scores, size_t pitch,
                             const double radii[24], const double* norm, const polar_pair* table) {
    const uint32_t stride = m / 8u;
    polar_reader qr[POLAR_QUERY_TILE], dr[POLAR_ROW_TILE];
    double dot[POLAR_ROW_TILE][POLAR_QUERY_TILE] = {{0}}, square[POLAR_ROW_TILE] = {0};
    for (unsigned k = 0; k < nq; ++k)
        qr[k] = polar_reader_begin(queries + k * m, stride);
    for (unsigned t = 0; t < nr; ++t)
        dr[t] = polar_reader_begin(rows + t * m, stride);

    /* Zero padding is local to these blocks. Neither input nor the output
     * requires extra space for an incomplete SIMD group. */
    polar_queries query = {0};
    polar_document docs[POLAR_ROW_TILE] = {0};
    for (uint32_t j = 0; j < stride; ++j) {
        uint16_t keys[8];
        for (unsigned k = 0; k < nq; ++k) {
            polar_pair block[8];
            polar_keys8(queries + k * m, stride, j, &qr[k], keys);
            query_block(keys, radii, norm[k], block);
            for (unsigned i = 0; i < 8u; ++i) {
                query.x[i][k] = block[i].x;
                query.y[i][k] = block[i].y;
            }
        }
        for (unsigned t = 0; t < nr; ++t) {
            polar_keys8(rows + t * m, stride, j, &dr[t], keys);
            double b = square[t];
            for (unsigned i = 0; i < 8u; ++i) {
                const polar_pair pair = table ? table[keys[i]] : document_pair(keys[i], radii);
                const double x = pair.x, y = pair.y;
                docs[t].xy[2u * i] = x;
                docs[t].xy[2u * i + 1u] = y;
                b += x * x;
                b += y * y;
            }
            square[t] = b;
        }
#ifdef POLAR_NEON_TAIL
        for (unsigned t = 0; t < nr; t += POLAR_ROW_STEP) {
            if (nq <= 2u)
                polar_batch_dots(&query, 0, docs + t, dot + t, 2);
            else if (nq <= 4u)
                polar_batch_dots(&query, 0, docs + t, dot + t, 4);
            else
                for (unsigned k = 0; k < nq; k += POLAR_QUERY_STEP)
                    polar_batch_dots(&query, k, docs + t, dot + t, POLAR_QUERY_STEP);
        }
#else
        for (unsigned t = 0; t < nr; ++t) {
            for (unsigned i = 0; i < 8u; ++i) {
                for (unsigned k = 0; k < nq; ++k) {
                    dot[t][k] += docs[t].xy[2u * i] * query.x[i][k];
                    dot[t][k] += docs[t].xy[2u * i + 1u] * query.y[i][k];
                }
            }
        }
#endif
    }

    for (unsigned t = 0; t < nr; ++t) {
        const double scale = sqrt(square[t]);
        for (unsigned k = 0; k < nq; ++k)
            scores[k * pitch + t] = dot[t][k] / scale;
    }
}

static void polar_score_many(uint32_t m, const uint8_t* queries, size_t query_count,
                             const uint8_t* rows, size_t row_count, double* scores) {
    double radii[24];
    scaled_radii(m, radii);
    polar_pair storage[24u * 128u];
    const polar_pair* table = prepare_pairs(storage, radii, row_count * m);
    while (query_count) {
        const unsigned nq = query_count < POLAR_QUERY_TILE ? (unsigned)query_count : POLAR_QUERY_TILE;
        double norm[POLAR_QUERY_TILE];
        for (unsigned k = 0; k < nq; ++k)
            norm[k] = sqrt(read_pairs(queries + k * m, m, radii, NULL, NULL));
        for (size_t off = 0; off < row_count; ) {
            const size_t left = row_count - off;
            const unsigned nr = left < POLAR_ROW_TILE ? (unsigned)left : POLAR_ROW_TILE;
            polar_batch_tile(m, queries, nq, rows + off * m, nr, scores + off, row_count,
                             radii, norm, table);
            off += nr;
        }
        queries += nq * m;
        scores += nq * row_count;
        query_count -= nq;
    }
}

int polar_score_batch(uint32_t d, const uint8_t* queries, size_t queries_bytes, size_t query_count,
                      const uint8_t* rows, size_t rows_bytes, size_t row_count, double* scores) {
    const uint32_t m = d / 2u;
    if (!valid_dim(d) || query_count > SIZE_MAX / m || row_count > SIZE_MAX / m ||
        queries_bytes != query_count * m || rows_bytes != row_count * m ||
        (query_count && !queries) || (row_count && !rows) ||
        (query_count && row_count > SIZE_MAX / sizeof(*scores) / query_count) ||
        (query_count && row_count && !scores))
        return POLAR_INVALID;
    if (!query_count || !row_count)
        return POLAR_OK;
    if (query_count == 1)
        return polar_score_rows(d, queries, queries_bytes, rows, rows_bytes, scores, row_count);
    const int status = validate(d, queries, m, queries);
    if (status == POLAR_OK)
        polar_score_many(m, queries, query_count, rows, row_count, scores);
    return status;
}
