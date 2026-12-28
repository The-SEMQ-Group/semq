/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#include "polar.h"

#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "semq_phase_atan2.h"
#include "semq_sha256.h"
#include "tables.h"

#define CHECK(expr) do {                                                     \
    if (!(expr)) {                                                           \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);           \
        exit(EXIT_FAILURE);                                                  \
    }                                                                        \
} while (0)

static void known_hash(semq_sha256_ctx_t* ctx, const char* hex) {
    static const char digits[] = "0123456789abcdef";
    uint8_t value[32];
    char actual[65];
    semq_sha256_final(ctx, value);
    for (size_t i = 0; i < sizeof(value); ++i) {
        actual[2 * i] = digits[value[i] >> 4];
        actual[2 * i + 1] = digits[value[i] & 15];
    }
    actual[64] = '\0';
    CHECK(strcmp(actual, hex) == 0);
}

static void constants(void) {
    CHECK(SEMQ_PI == 0x1.921fb54442d18p+1);
    CHECK(SEMQ_PI_HALF == 0x1.921fb54442d18p+0);
    CHECK(SEMQ_PHASE_C1 == 0x1.fd51f9ab0ca38p-1);
    CHECK(SEMQ_PHASE_C3 == -0x1.2448dcfa446afp-2);
    CHECK(SEMQ_PHASE_C5 == 0x1.379150b2c31bcp-4);
    semq_sha256_ctx_t ctx;
    semq_sha256_init(&ctx);
    semq_sha256_update(&ctx, (const uint8_t*)polar_cuts, sizeof(polar_cuts));
    semq_sha256_update(&ctx, (const uint8_t*)polar_subcuts, sizeof(polar_subcuts));
    semq_sha256_update(&ctx, (const uint8_t*)polar_radii, sizeof(polar_radii));
    semq_sha256_update(&ctx, (const uint8_t*)polar_subradii, sizeof(polar_subradii));
    semq_sha256_update(&ctx, (const uint8_t*)polar_unit, sizeof(polar_unit));
    semq_sha256_update(&ctx, (const uint8_t*)polar_priority, sizeof(polar_priority));
    known_hash(&ctx, "8caf06b8ba29abb59605e4297e5059a194c34af506b279d51b1433290d86367b");
}

static void descriptor(void) {
    const uint8_t expected[] = {0x50, 0x4f, 0x4c, 0x31, 0x00, 0x0c, 0x00, 0x00};
    uint8_t buf[8];
    uint32_t d = 0;
    CHECK(polar_write_profile(3072, buf, sizeof(buf)) == POLAR_OK);
    CHECK(memcmp(buf, expected, sizeof(buf)) == 0);
    CHECK(polar_read_profile(buf, sizeof(buf), &d) == POLAR_OK && d == 3072);
    CHECK(polar_write_profile(0, buf, 8) == POLAR_INVALID);
    CHECK(polar_write_profile(24, buf, 8) == POLAR_INVALID);
    CHECK(polar_write_profile(65552, buf, 8) == POLAR_INVALID);
    CHECK(polar_write_profile(16, buf, 7) == POLAR_INVALID);
    CHECK(memcmp(buf, expected, sizeof(buf)) == 0);
    CHECK(polar_read_profile(buf, 9, &d) == POLAR_INVALID);
    buf[0] ^= 1u;
    CHECK(polar_read_profile(buf, 8, &d) == POLAR_INVALID && d == 3072);
    buf[0] ^= 1u;
    buf[3] = '2';
    CHECK(polar_read_profile(buf, 8, &d) == POLAR_INVALID);
    buf[3] = '1';
    buf[4] = 1;
    CHECK(polar_read_profile(buf, 8, &d) == POLAR_INVALID && d == 3072);
}

/* Produced by the independent exhaustive-sort prototype. The second row
 * has a tie for the two remaining radius bits, resolved by plane index. */
static void known_answers(void) {
    float mixed[] = {-2,-6, -6,-5, 6,-5, 3,6, 2,6, -3,-2, -5,5, 18,-18};
    /* Only the first two of six tied candidates have their R4 bit set. */
    const float tied[] = {0,0, 1,-1, 0,0, 1,1, -0.75f,-0.0f, -0.75f,0, -0.5f,0.5f, 0.5f,-0.5f};
    const uint8_t first[] = {0x33,0xdd,0xc4,0x58,0x91,0xce,0x80,0x45};
    const uint8_t second[] = {0x30,0xfa,0xf2,0x7d,0xfa,0xfa,0xfa,0xcc};
    for (unsigned i = 0; i < 16u; ++i)
        mixed[i] /= 32.0f;
    uint8_t row[8];
    double raw[16];
    float unit[16];
    CHECK(polar_encode(16, mixed, row, 8) == POLAR_OK && memcmp(row, first, 8) == 0);
    CHECK(polar_decode(16, first, 8, raw) == POLAR_OK);
    CHECK(polar_decode_unit(16, first, 8, unit) == POLAR_OK);
    semq_sha256_ctx_t ctx;
    semq_sha256_init(&ctx);
    semq_sha256_update(&ctx, (const uint8_t*)raw, sizeof(raw));
    semq_sha256_update(&ctx, (const uint8_t*)unit, sizeof(unit));
    known_hash(&ctx, "e813a36ba3f1bc133331b8c56b7d1513df6ff57aebe87a448cd3be10cbfcc520");
    CHECK(polar_encode(16, tied, row, 8) == POLAR_OK && memcmp(row, second, 8) == 0);
    CHECK(polar_decode(16, second, 8, raw) == POLAR_OK);
    CHECK(polar_decode_unit(16, second, 8, unit) == POLAR_OK);
    semq_sha256_init(&ctx);
    semq_sha256_update(&ctx, (const uint8_t*)raw, sizeof(raw));
    semq_sha256_update(&ctx, (const uint8_t*)unit, sizeof(unit));
    known_hash(&ctx, "6239e72d05d9dc98a1f2ee33f74c4b087668dc751a94f2f4fb4c54de264f98d4");
    /* Query normalization and document rounding occur in a different order. */
    double score;
    CHECK(polar_score_rows(16, first, 8, second, 8, &score, 1) == POLAR_OK);
    CHECK(score == 0x1.12bb16e0fd686p-1);
    CHECK(polar_score_rows(16, second, 8, first, 8, &score, 1) == POLAR_OK);
    CHECK(score == 0x1.12bb16eed4e03p-1);
}

/* Binary32 pairs whose computed radii bracket and hit each binary64 cut.
 * Seven coarse cuts, then eight fine cuts. Bin 1 background permits every
 * reachable R4 choice to win. */
static void boundaries(void) {
    static const struct { uint32_t d, x, below, equal, above; } cases[] = {
        {816u, 0x3c8f239fu, 0x3626f6ebu, 0x3626f6ecu, 0x3626f6edu},
        {112u, 0x3d9fa96eu, 0x361a569fu, 0x361a56a0u, 0x361a56a3u},
        {240u, 0x3d960ee5u, 0x366ccd4au, 0x366ccd4bu, 0x366ccd4cu},
        {80u,  0x3e265d75u, 0x37732e68u, 0x37732e69u, 0x37732e6au},
        {48u,  0x3e850541u, 0x38283e3au, 0x38283e3bu, 0x38283e3cu},
        {80u,  0x3e7cce55u, 0x385b192bu, 0x385b192cu, 0x385b192du},
        {208u, 0x3e43efb2u, 0x3793f0b2u, 0x3793f0b3u, 0x3793f0b4u},
        {144u, 0x3cd0f6eau, 0x36d3b25du, 0x36d3b25eu, 0x36d3b25fu},
        {544u, 0x3ce9e9dbu, 0x36760caau, 0x36760cabu, 0x36760cacu},
        {144u, 0x3da74c9du, 0x360cd1cbu, 0x360cd1ccu, 0x360cd1cfu},
        {800u, 0x3d3b178fu, 0x37703c72u, 0x37703c73u, 0x37703c74u},
        {160u, 0x3e03443fu, 0x379a9db0u, 0x379a9db1u, 0x379a9db2u},
        {352u, 0x3dd99e8au, 0x374853a2u, 0x374853a3u, 0x374853a4u},
        {464u, 0x3de9a260u, 0x374f6d48u, 0x374f6d49u, 0x374f6d4au},
        {80u,  0x3eb92267u, 0x38a75596u, 0x38a75597u, 0x38a75598u},
    };
    for (size_t j = 0; j < sizeof(cases) / sizeof(cases[0]); ++j) {
        const uint32_t d = cases[j].d, m = d / 2u;
        const double scale = sqrt((double)m);
        float x[816] = {0};
        uint8_t low[408], hit[408], high[408];
        for (uint32_t i = 2; i < d; i += 2u)
            x[i] = (float)(0.5 / scale);
        memcpy(x, &cases[j].x, 4);
        memcpy(x + 1, &cases[j].below, 4);
        CHECK(polar_encode(d, x, low, m) == POLAR_OK);
        memcpy(x + 1, &cases[j].equal, 4);
        CHECK(sqrt((double)x[0] * x[0] + (double)x[1] * x[1]) * scale ==
              (j < 7u ? polar_cuts[j] : polar_subcuts[j - 7u]));
        CHECK(polar_encode(d, x, hit, m) == POLAR_OK);
        memcpy(x + 1, &cases[j].above, 4);
        CHECK(polar_encode(d, x, high, m) == POLAR_OK);
        CHECK(memcmp(hit, high, m) == 0);
        CHECK((memcmp(low, hit, m) == 0) == (j == 9u || j == 10u));
    }
}

/* Each 16-dimensional row has exactly one byte per plane. Exercise
 * every byte pattern at each offset, including the first/last tail bit. */
static void all_plane_bytes(void) {
    uint8_t row[8], encoded[8];
    double raw[16];
    float x[16];
    for (unsigned plane = 0; plane < 8u; ++plane) {
        for (unsigned byte = 0; byte <= 255u; ++byte) {
            memset(row, 0xa5, sizeof(row));
            row[plane] = (uint8_t)byte;
            CHECK(polar_decode(16, row, 8, raw) == POLAR_OK);
            for (unsigned i = 0; i < 16u; ++i)
                x[i] = (float)raw[i];
            memset(encoded, 0xff, sizeof(encoded));
            CHECK(polar_encode(16, x, encoded, 8) == POLAR_OK);
            CHECK(memcmp(row, encoded, 8) == 0);
        }
    }
}

static void round_trips(void) {
    const uint32_t dims[] = {16, 48, 384, 1024, 1536, 3072, 65536};
    static float x[65536];
    static double y[65536];
    static uint8_t row[32768], actual[32768];
    uint32_t state = 7919;
    for (size_t j = 0; j < sizeof(dims) / sizeof(dims[0]); ++j) {
        const uint32_t d = dims[j], m = d / 2u;
        for (unsigned test = 0; test < 8u; ++test) {
            for (uint32_t i = 0; i < m; ++i) {
                state = state * 1664525u + 1013904223u;
                row[i] = (uint8_t)(test < 2u ? test * 255u : state >> 24);
            }
            CHECK(polar_decode(d, row, m, y) == POLAR_OK);
            for (uint32_t i = 0; i < d; ++i)
                x[i] = (float)y[i];
            CHECK(polar_encode(d, x, actual, m) == POLAR_OK);
            CHECK(memcmp(row, actual, m) == 0);
        }
    }
}

/* Pinned by the pre-SIMD encoder. Use a float-aligned input and byte
 * output displaced from a 16-byte boundary, with a multi-byte tail. */
static void lane_order(void) {
    static const uint8_t expected[32] = {
        0xac, 0xe2, 0x12, 0x56, 0xa9, 0x4a, 0xad, 0x54,
        0x03, 0xe0, 0xff, 0x01, 0x55, 0xb5, 0xaa, 0xaa,
        0xd2, 0x52, 0x55, 0x69, 0xf8, 0x07, 0x00, 0xfc,
        0x05, 0xa8, 0xaa, 0x02, 0xad, 0x34, 0xad, 0x00
    };
    static const float axes[16] = {
        0, -0.0f, -1, -0.0f, 1, -0.0f, -0.0f, -1, -0.0f, 1, -1, 0, 1, 1, 1, -1
    };
    static const uint8_t axis_row[8] = {0x22, 0xe2, 0xba, 0x77, 0xfe, 0xfe, 0xfe, 0x91};
    float src[65];
    uint8_t dst[34];
    memset(dst, 0xab, sizeof(dst));
    for (int i = 0; i < 64; ++i)
        src[i + 1] = (float)((17 * i) % 23 - 11) / 64.0f;
    CHECK(polar_encode(64, src + 1, dst + 1, 32) == POLAR_OK);
    CHECK(memcmp(dst + 1, expected, 32) == 0);
    CHECK(dst[0] == 0xab && dst[33] == 0xab);
    CHECK(polar_encode(16, axes, dst, 8) == POLAR_OK);
    CHECK(memcmp(dst, axis_row, 8) == 0);
}

/* Cross both the 64-row tile and the switch to the lookup table at
 * 2688 pairs. The last query is itself one of the documents. */
static void score_rows(void) {
    enum { D = 256, N = 129, M = D / 2 };
    uint8_t rows[N * M];
    uint32_t state = 1543;
    for (unsigned i = 0; i < sizeof(rows); ++i) {
        state = state * 1664525u + 1013904223u;
        rows[i] = (uint8_t)(state >> 24);
    }
    const uint8_t* query = rows + (N - 1) * M;
    float unit[D];
    double scores[N + 1], expected[N];
    CHECK(polar_decode_unit(D, query, M, unit) == POLAR_OK);
    for (unsigned i = 0; i < N; ++i) {
        double raw[D], dot = 0.0, square = 0.0;
        CHECK(polar_decode(D, rows + i * M, M, raw) == POLAR_OK);
        for (unsigned k = 0; k < D; ++k) {
            const double x = (float)raw[k];
            dot += x * unit[k];
            square += x * x;
        }
        expected[i] = dot / sqrt(square);
    }
    const size_t sizes[] = {1, 20, 21, 22, 63, 64, 65, 128, N};
    for (unsigned j = 0; j < sizeof(sizes) / sizeof(sizes[0]); ++j) {
        const size_t n = sizes[j];
        scores[n] = 42.0;
        CHECK(polar_score_rows(D, query, M, rows, n * M, scores, n) == POLAR_OK);
        CHECK(memcmp(scores, expected, n * sizeof(double)) == 0);
        CHECK(scores[n] == 42.0);
    }

    /* Moving one sector by 56 pairs changes the prescribed reduction
     * by two ulps. Check both sides of the table cutoff and a duplicate
     * in another tile, independently of the compiler-built oracle. */
    memset(rows, 0, sizeof(rows));
    rows[0] = rows[64 * M] = 1;
    rows[M + 7] = 1;
    const size_t near_sizes[] = {20, 21, N};
    for (unsigned j = 0; j < sizeof(near_sizes) / sizeof(near_sizes[0]); ++j) {
        const size_t n = near_sizes[j];
        CHECK(polar_score_rows(D, query, M, rows, n * M, scores, n) == POLAR_OK);
        CHECK(scores[0] == 0x1.ffb20ec02e51ap-1);
        CHECK(scores[1] == 0x1.ffb20ec02e51cp-1);
    }
    CHECK(scores[0] == scores[64]);
}

/* Input matrices overlap. The last query repeats the first in a later
 * tile. Exercise partial groups, a partial row tile and the lookup cutoff. */
static void score_batch(void) {
    enum { D = 256, M = D / 2, N = 65, Q = 33 };
    uint8_t rows[N * M];
    uint32_t state = 7141;
    for (size_t i = 0; i < sizeof(rows); ++i) {
        state = state * 1664525u + 1013904223u;
        rows[i] = (uint8_t)(state >> 24);
    }
    memcpy(rows + (Q - 1) * M, rows, M);
    const unsigned sizes[][2] = {{1, 1}, {2, 20}, {3, 21}, {5, 63}, {8, 2}, {9, 33}, {32, 64}, {Q, N}};
    double scores[Q * N + 1], reference[N];
    for (size_t j = 0; j < sizeof(sizes) / sizeof(sizes[0]); ++j) {
        const unsigned nq = sizes[j][0], nr = sizes[j][1];
        scores[nq * nr] = 42.0;
        CHECK(polar_score_batch(D, rows, nq * M, nq, rows, nr * M, nr, scores) == POLAR_OK);
        for (unsigned k = 0; k < nq; ++k) {
            CHECK(polar_score_rows(D, rows + k * M, M, rows, nr * M, reference, nr) == POLAR_OK);
            CHECK(memcmp(scores + k * nr, reference, nr * sizeof(double)) == 0);
        }
        CHECK(scores[nq * nr] == 42.0);
    }
}

static void batch_errors(void) {
    const uint8_t rows[16] = {0};
    double scores[4] = {42, 43, 44, 45};
    const double expected[4] = {42, 43, 44, 45};
    CHECK(polar_score_batch(16, NULL, 0, 0, rows, 16, 2, NULL) == POLAR_OK);
    CHECK(polar_score_batch(16, rows, 16, 2, NULL, 0, 0, NULL) == POLAR_OK);
    CHECK(polar_score_batch(0, NULL, 0, 0, NULL, 0, 0, NULL) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, 15, 2, rows, 16, 2, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, 16, 2, rows, 17, 2, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, NULL, 16, 2, rows, 16, 2, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, 16, 2, NULL, 16, 2, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, 16, 2, rows, 16, 2, NULL) == POLAR_INVALID);
    const size_t limit = SIZE_MAX / 8u;
    CHECK(polar_score_batch(16, rows, 0, limit + 1, rows, 8, 1, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, 8, 1, rows, 0, limit + 1, scores) == POLAR_INVALID);
    CHECK(polar_score_batch(16, rows, limit * 8, limit, rows, 16, 2, scores) == POLAR_INVALID);
#ifdef FE_DOWNWARD
    CHECK(fesetround(FE_DOWNWARD) == 0);
    CHECK(polar_score_batch(16, rows, 16, 2, rows, 16, 2, scores) == POLAR_FP_ENV);
    CHECK(fesetround(FE_TONEAREST) == 0);
#endif
    CHECK(memcmp(scores, expected, sizeof(scores)) == 0);
}

static void errors(void) {
    float input[16] = {0};
    uint8_t row[8] = {42};
    double output[16] = {83};
    CHECK(polar_score_rows(16, row, 8, NULL, 0, NULL, 0) == POLAR_OK);
    CHECK(polar_score_rows(16, NULL, 8, row, 8, output, 1) == POLAR_INVALID);
    CHECK(polar_score_rows(16, row, 7, row, 8, output, 1) == POLAR_INVALID);
    CHECK(polar_score_rows(16, row, 8, NULL, 8, output, 1) == POLAR_INVALID);
    CHECK(polar_score_rows(16, row, 8, row, 8, NULL, 1) == POLAR_INVALID);
    CHECK(polar_score_rows(16, row, 8, row, 7, output, 1) == POLAR_INVALID);
    CHECK(polar_score_rows(16, row, 8, row, 0, output, SIZE_MAX / 8u + 1u) == POLAR_INVALID);
    CHECK(polar_encode(16, input, row, 7) == POLAR_INVALID);
    CHECK(polar_decode(16, row, 9, output) == POLAR_INVALID);
    CHECK(polar_decode_unit(16, NULL, 8, input) == POLAR_INVALID);
    const float invalid[] = {NAN, INFINITY, -INFINITY};
    const uint8_t untouched[8] = {42};
    for (unsigned j = 0; j < 16u; ++j) {
        for (unsigned k = 0; k < sizeof(invalid) / sizeof(invalid[0]); ++k) {
            input[j] = invalid[k];
            CHECK(polar_encode(16, input, row, 8) == POLAR_INVALID);
            CHECK(memcmp(row, untouched, 8) == 0);
        }
        input[j] = 0.0f;
    }
#ifdef FE_DOWNWARD
    CHECK(fesetround(FE_DOWNWARD) == 0);
    CHECK(polar_score_rows(16, row, 8, row, 8, output, 1) == POLAR_FP_ENV);
    CHECK(polar_encode(16, input, row, 8) == POLAR_FP_ENV);
    CHECK(polar_decode(16, row, 8, output) == POLAR_FP_ENV);
    CHECK(fesetround(FE_TONEAREST) == 0);
#endif
    CHECK(row[0] == 42 && output[0] == 83);
}

int main(void) {
    constants();
    descriptor();
    known_answers();
    boundaries();
    all_plane_bytes();
    round_trips();
    lane_order();
    score_rows();
    score_batch();
    batch_errors();
    errors();
    puts("POLAR conformance passed");
    return 0;
}
