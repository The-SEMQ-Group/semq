/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#ifndef SEMQ_EXPERIMENTAL_POLAR_H
#define SEMQ_EXPERIMENTAL_POLAR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Experimental POLAR operator, binary profile POL1, outside the installed C ABI.
 * All functions return POLAR_OK on success and leave outputs untouched on error.
 * Pass disjoint buffers and the exact byte length of the encoded buffer.
 * d counts real coordinates, 16 to 65536 inclusive, divisible by 16. */
enum { POLAR_OK = 0, POLAR_INVALID = 1, POLAR_FP_ENV = 2 };
enum { POLAR_PROFILE_BYTES = 8 };

int polar_write_profile(uint32_t d, uint8_t* descriptor, size_t n);
int polar_read_profile(const uint8_t* descriptor, size_t n, uint32_t* d);

/* n = d / 2. x has d finite components. Supply unit vectors for cosine search.
 * Encoding consumes the supplied binary32 values without rescaling them. */
int polar_encode(uint32_t d, const float* x, uint8_t* row, size_t n);

/* out has space for d components. Only the second function normalizes. */
int polar_decode(uint32_t d, const uint8_t* row, size_t n, double* out);
int polar_decode_unit(uint32_t d, const uint8_t* row, size_t n, float* out);

/* Search scores in input order for a coded query and contiguous coded rows.
 * Matches the FP32 normalized query and FP32 raw documents used in search,
 * with FP64 dot products and document norms. The score is directional at
 * rounding precision. No per-row side data or full embedding is needed.
 * query_bytes must equal d/2 and rows_bytes must equal count * (d/2).
 * The query may be one of the rows. Keep scores disjoint from both inputs.
 * For count == 0, rows and scores may be NULL. The query is still required. */
int polar_score_rows(uint32_t d, const uint8_t* query, size_t query_bytes,
                     const uint8_t* rows, size_t rows_bytes, double* scores, size_t count);

/* Score every query against every document, in the same order and with
 * the same rounding as repeated polar_score_rows calls. Inputs are packed
 * arrays of d/2-byte rows. The two input arrays may overlap. The caller
 * supplies query_count * row_count doubles disjoint from both inputs.
 * scores[q * row_count + t] compares query q with document t. A pointer
 * may be NULL only if its corresponding buffer is empty. */
int polar_score_batch(uint32_t d, const uint8_t* queries, size_t queries_bytes, size_t query_count,
                      const uint8_t* rows, size_t rows_bytes, size_t row_count, double* scores);

#ifdef __cplusplus
}
#endif
#endif
