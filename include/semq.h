/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md.
 */

/**
 * @file semq.h
 * @brief SEMQ core: the public C ABI every language binding wraps.
 *
 * The core owns every rule that determines bytes or verdicts: the operator
 * mappings, the canonical forms, the file format, the digests, the diff and
 * the floor arithmetic. A binding validates its own representation, maps
 * errors and does I/O; it never re-implements a rule declared here.
 *
 * Every function that can fail returns a ::semq_status_t and, when the
 * caller passes a non-NULL ::semq_error_t, fills it with the status, the
 * failing row and field where they apply, and a NUL-terminated message.
 * No function keeps thread-local error state.
 *
 * Handles (::semq_codec_t, ::semq_encoding_t, ::semq_diff_t) are immutable
 * after construction and safe to share between threads. Every accessor
 * that returns a pointer into a handle returns memory owned by that handle,
 * valid until the handle is freed.
 * A call borrows its arguments for its duration; the caller keeps them alive
 * and does not mutate inputs or free a borrowed handle concurrently. Each
 * returned owning handle is released exactly once with its matching free;
 * free(NULL) is a no-op. Diff retains its two inputs independently.
 *
 * Pointer preconditions (unless an individual function says otherwise):
 * - Required handles, config/ids PODs and output pointers are non-NULL.
 * - err may be NULL. Successful status calls clear a supplied error report.
 * - Arrays cover their declared element count; typed pointers have their C
 *   type's alignment. File images and byte buffers need no extra alignment.
 * - Zero-length arrays may be NULL. With ids.n == 0 all ID payload pointers,
 *   rows/vectors and decode/unpack outputs may be NULL; unused ID-kind
 *   pointers are ignored. A zero-length manifest value may be NULL.
 * - Mutable outputs (including err and handle out-pointers) do not overlap
 *   each other, inputs, or memory borrowed from a handle.
 * - Handle constructors set *out = NULL before fallible work and transfer ownership
 *   only on success. Other outputs are unspecified on failure unless stated.
 *   A config getter borrows its POD; it is never passed to a free function.
 * C cannot establish the physical capacity of a caller's arbitrary pointer.
 * Counts and capacities supplied by bindings must describe actual buffers.
 *
 * All multi-byte integers in canonical forms and files are little-endian.
 * The core targets little-endian hosts only.
 */

#ifndef SEMQ_H
#define SEMQ_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
  #define SEMQ_API __declspec(dllexport)
#else
  #define SEMQ_API __attribute__((visibility("default")))
#endif

/* -------------------------------------------------------------------------- */
/*  Limits and constants                                                      */
/* -------------------------------------------------------------------------- */

/** File format version written and accepted by this core. */
#define SEMQ_FILE_VERSION 2u
/** Operator rule revision written into every config (`p2`). */
#define SEMQ_RULE_REVISION 0u
/** Size of the canonical config form in bytes. */
#define SEMQ_CONFIG_BYTES 13u
/** Size of each identity (`content_digest`, `state_id`) in bytes. */
#define SEMQ_DIGEST_BYTES 32u
/** Largest accepted vector dimension. */
#define SEMQ_MAX_DIM 65536u
/** Largest `utf8` id, in bytes. Ids are at least one byte. */
#define SEMQ_ID_MAX_BYTES 4096u
/** Manifest limits. */
#define SEMQ_MANIFEST_MAX_PAIRS 4096u
#define SEMQ_MANIFEST_KEY_MAX 256u
#define SEMQ_MANIFEST_VALUE_MAX 65536u
#define SEMQ_MANIFEST_SECTION_MAX (16u * 1024u * 1024u)
/** Sentinel for "no row" / "no field" in ::semq_error_t and index lookups. */
#define SEMQ_NONE UINT64_MAX

/** Operators. Values are pinned: they appear in the canonical config form. */
typedef enum {
    SEMQ_ORBIT = 0,
    SEMQ_PHASE = 1,
    SEMQ_QUANT = 2
} semq_operator_t;

/** Identifier kinds. Values are pinned: they appear in files. */
typedef enum {
    SEMQ_ID_U64  = 0,
    SEMQ_ID_UTF8 = 1
} semq_id_kind_t;

/** Status codes. Each maps to exactly one host error type. */
typedef enum {
    SEMQ_OK                = 0,
    SEMQ_ERR_INVALID_INPUT = 1,  /**< an argument violates its contract */
    SEMQ_ERR_INCOMPATIBLE  = 2,  /**< two states differ in config or id kind */
    SEMQ_ERR_FORMAT        = 3,  /**< a file image is not a valid v2 image */
    SEMQ_ERR_INTEGRITY     = 4,  /**< a file image's digest does not match */
    SEMQ_ERR_UNSUPPORTED   = 5,  /**< the operation or FP environment is not supported */
    SEMQ_ERR_NOMEM         = 6,  /**< an allocation failed */
    SEMQ_ERR_INTERNAL      = 7   /**< a defect in the core; report it */
} semq_status_t;

/** Which integrity check failed on load. */
typedef enum {
    SEMQ_WHICH_NONE    = 0,
    SEMQ_WHICH_CONTENT = 1,
    SEMQ_WHICH_STATE   = 2
} semq_which_t;

/** File sections named by `field` in ::SEMQ_ERR_FORMAT errors. */
typedef enum {
    SEMQ_SECTION_FRAMING  = 0,
    SEMQ_SECTION_CONFIG   = 1,
    SEMQ_SECTION_SIZES    = 2,
    SEMQ_SECTION_IDS      = 3,
    SEMQ_SECTION_MANIFEST = 4,
    SEMQ_SECTION_FOOTER   = 5,
    SEMQ_SECTION_ROWS     = 6
} semq_section_t;

/** Config fields named by `field` in ::SEMQ_ERR_INVALID_INPUT errors raised
 *  by the config constructors. */
typedef enum {
    SEMQ_FIELD_OPERATOR = 0,
    SEMQ_FIELD_DIM      = 1,
    SEMQ_FIELD_P1       = 2,  /**< scale, sectors or bins */
    SEMQ_FIELD_P2       = 3
} semq_config_field_t;

/**
 * Error report. `status` is the returned status; `which` is set only for
 * ::SEMQ_ERR_INTEGRITY; `row` and `field` are ::SEMQ_NONE when they do not
 * apply. `field` is a unit or column index for input errors, a config
 * field for config errors, and a ::semq_section_t for format errors.
 * `message` is always NUL-terminated and never contains input data.
 */
typedef struct {
    uint32_t status;
    uint32_t which;
    uint64_t row;
    uint64_t field;
    char     message[128];
} semq_error_t;

/* -------------------------------------------------------------------------- */
/*  CodecConfig                                                               */
/* -------------------------------------------------------------------------- */

/**
 * A codec configuration. `op` is a ::semq_operator_t; `p1` is `scale`
 * (orbit), `sectors` (phase) or `bins` (quant); `p2` is the rule revision.
 * Build one with the constructors below; a struct filled by hand must pass
 * ::semq_config_validate before use. Two configs are equal iff their 13
 * canonical bytes are equal.
 */
typedef struct {
    uint32_t op;
    uint32_t dim;
    uint32_t p1;
    uint32_t p2;
} semq_config_t;

SEMQ_API semq_status_t semq_config_orbit(uint32_t dim, uint32_t scale,
                                         semq_config_t* out, semq_error_t* err);
SEMQ_API semq_status_t semq_config_phase(uint32_t dim, uint32_t sectors,
                                         semq_config_t* out, semq_error_t* err);
SEMQ_API semq_status_t semq_config_quant(uint32_t dim, uint32_t bins,
                                         semq_config_t* out, semq_error_t* err);
SEMQ_API semq_status_t semq_config_validate(const semq_config_t* cfg, semq_error_t* err);

/** Write the 13-byte canonical form. `cfg` must be valid. */
SEMQ_API void semq_config_to_bytes(const semq_config_t* cfg, uint8_t out[13]);
/** Parse a 13-byte canonical form; ::SEMQ_ERR_INVALID_INPUT when invalid. */
SEMQ_API semq_status_t semq_config_from_bytes(const uint8_t in[13], semq_config_t* out,
                                              semq_error_t* err);
/** Derived quantities. `cfg` must be valid. */
SEMQ_API uint32_t semq_config_bytes_per_vector(const semq_config_t* cfg);
SEMQ_API uint32_t semq_config_units_per_row(const semq_config_t* cfg);
/** quant only: `(float)(2.0 / sqrt((double)dim))`; 0 for other operators.
 *  The caller must be in FE_TONEAREST, as for codec construction. */
SEMQ_API float semq_config_max_magnitude(const semq_config_t* cfg);
/** 1 when the two configs have the same canonical bytes. */
SEMQ_API int semq_config_equal(const semq_config_t* a, const semq_config_t* b);

/* -------------------------------------------------------------------------- */
/*  Codec                                                                     */
/* -------------------------------------------------------------------------- */

typedef struct semq_codec    semq_codec_t;
typedef struct semq_encoding semq_encoding_t;
typedef struct semq_diff     semq_diff_t;

/** One manifest pair. Keys and values are UTF-8 bytes, not NUL-terminated. */
typedef struct {
    const uint8_t* key;
    uint32_t       key_len;
    const uint8_t* value;
    uint32_t       value_len;
} semq_pair_t;

/**
 * Identifiers of `n` rows, in input order (any order; the core sorts).
 * For ::SEMQ_ID_U64 pass `u64` (n entries). For ::SEMQ_ID_UTF8 pass
 * `utf8_offsets` (n + 1 entries, `offsets[0] = 0`, non-decreasing) and
 * `utf8_bytes` (`offsets[n]` bytes): id `i` is `bytes[offsets[i] .. offsets[i+1])`.
 */
typedef struct {
    uint32_t        kind;
    uint64_t        n;
    const uint64_t* u64;
    const uint64_t* utf8_offsets;
    const uint8_t*  utf8_bytes;
} semq_ids_t;

/** Create a codec under FE_TONEAREST; otherwise Unsupported. Cached derived
 *  values are computed only after admitting the FP environment. */
SEMQ_API semq_status_t semq_codec_create(const semq_config_t* cfg, semq_codec_t** out,
                                         semq_error_t* err);
SEMQ_API void semq_codec_free(semq_codec_t* codec);
SEMQ_API const semq_config_t* semq_codec_config(const semq_codec_t* codec);
/** Name of the kernel this codec runs ("scalar", "neon", "avx2", ...). */
SEMQ_API const char* semq_codec_backend(const semq_codec_t* codec);

/**
 * Encode `ids.n` rows of `cfg.dim` float32 values (contiguous, row-major).
 * Applies the input contract to every row: subnormal canonicalization,
 * finiteness, the unit-norm check, and the round-to-nearest requirement.
 * Row errors carry the input row index in `err->row` and the coordinate in
 * `err->field`. The result holds sorted ids, canonical rows, the manifest
 * and both digests.
 */
SEMQ_API semq_status_t semq_codec_encode(const semq_codec_t* codec, const semq_ids_t* ids,
                                         const float* vectors, const semq_pair_t* manifest,
                                         uint32_t n_pairs, semq_encoding_t** out,
                                         semq_error_t* err);

/**
 * Encode with a QUANT codec after subtracting a fixed mean and normalizing
 * each residual to unit length. Vectors have the same layout as in
 * ::semq_codec_encode and may have any norm. `mean` must hold `cfg.dim`
 * finite float32 coordinates. Inputs canonicalize subnormals and signed
 * zeros to +0 before subtraction. Residuals with zero norm are rejected.
 * The manifest gains the reserved key `semq.quant.centre.v1` with the
 * lowercase SHA-256 of the canonical little-endian float32 mean bytes.
 * A diff whose two states differ in that key (changed, added or removed)
 * is never within a floor and is not a valid null for ::semq_floor_measure.
 * Decode returns representatives in centred space. Keep the mean separately
 * if needed for future encodes or reconstruction.
 */
SEMQ_API semq_status_t semq_codec_encode_centred(const semq_codec_t* codec, const semq_ids_t* ids,
                                                 const float* vectors, const float* mean,
                                                 const semq_pair_t* manifest, uint32_t n_pairs,
                                                 semq_encoding_t** out, semq_error_t* err);

/** Representatives, `n × dim` float32, row `i` for `ids[i]`. Not normalized. */
SEMQ_API semq_status_t semq_codec_decode(const semq_codec_t* codec, const semq_encoding_t* enc,
                                         float* out, semq_error_t* err);
/** Symbols, `n × units_per_row` writable bytes, one per unit. */
SEMQ_API semq_status_t semq_codec_unpack(const semq_codec_t* codec, const semq_encoding_t* enc,
                                         uint8_t* out, semq_error_t* err);

/* -------------------------------------------------------------------------- */
/*  Encoding                                                                  */
/* -------------------------------------------------------------------------- */

/**
 * Build an Encoding from rows the caller already holds: `ids.n` rows of
 * `bytes_per_vector` bytes in input order, aligned with `ids`. Rows are
 * checked for canonicity (symbols in the alphabet, padding zero) and
 * copied once. `err->row` names the failing input row.
 */
SEMQ_API semq_status_t semq_encoding_create(const semq_config_t* cfg, const semq_ids_t* ids,
                                            const uint8_t* rows, const semq_pair_t* manifest,
                                            uint32_t n_pairs, semq_encoding_t** out,
                                            semq_error_t* err);
SEMQ_API void semq_encoding_free(semq_encoding_t* enc);

SEMQ_API const semq_config_t* semq_encoding_config(const semq_encoding_t* enc);
SEMQ_API uint32_t semq_encoding_id_kind(const semq_encoding_t* enc);
SEMQ_API uint64_t semq_encoding_len(const semq_encoding_t* enc);
/** Rows in id order, `n × bytes_per_vector` bytes. */
SEMQ_API const uint8_t* semq_encoding_rows(const semq_encoding_t* enc, uint64_t* len);
/** Sorted ids. `u64` kinds: `n` values. `utf8` kinds: `n + 1` offsets plus bytes. */
SEMQ_API const uint64_t* semq_encoding_ids_u64(const semq_encoding_t* enc);
SEMQ_API const uint64_t* semq_encoding_ids_utf8_offsets(const semq_encoding_t* enc);
SEMQ_API const uint8_t* semq_encoding_ids_utf8_bytes(const semq_encoding_t* enc, uint64_t* len);
/** Manifest pairs in canonical (bytewise key) order. */
SEMQ_API uint32_t semq_encoding_manifest_len(const semq_encoding_t* enc);
SEMQ_API semq_status_t semq_encoding_manifest_pair(const semq_encoding_t* enc, uint32_t i,
                                                   semq_pair_t* out, semq_error_t* err);
SEMQ_API void semq_encoding_content_digest(const semq_encoding_t* enc, uint8_t out[32]);
SEMQ_API void semq_encoding_state_id(const semq_encoding_t* enc, uint8_t out[32]);
/**
 * Row index of an id, or ::SEMQ_NONE when absent. ::SEMQ_ERR_INVALID_INPUT
 * when the id kind does not match the Encoding.
 */
SEMQ_API semq_status_t semq_encoding_find_u64(const semq_encoding_t* enc, uint64_t id,
                                              uint64_t* index, semq_error_t* err);
SEMQ_API semq_status_t semq_encoding_find_utf8(const semq_encoding_t* enc, const uint8_t* id,
                                               uint64_t len, uint64_t* index, semq_error_t* err);

/** One borrowed part of the file image. */
typedef struct {
    const uint8_t* ptr;
    uint64_t       len;
} semq_part_t;

/** Total size of the file image. */
SEMQ_API uint64_t semq_encoding_file_size(const semq_encoding_t* enc);
/** The file image as 5 ordered parts (header, ids, rows, manifest, footer)
 *  owned by the handle. `parts` has five writable entries; returned bytes
 *  remain borrowed until the Encoding's owner is released. Returns 5. */
SEMQ_API uint32_t semq_encoding_save_parts(const semq_encoding_t* enc, semq_part_t parts[5]);
/** Write the whole file image into `out` (`cap` ≥ file size). */
SEMQ_API semq_status_t semq_encoding_save(const semq_encoding_t* enc, uint8_t* out, uint64_t cap,
                                          semq_error_t* err);
/**
 * Parse a complete file image. Validates framing, config, sizes and limits,
 * ids, manifest, both digests and row canonicity, in that order, before
 * allocating anything proportional to a declared size. The bytes are copied.
 */
SEMQ_API semq_status_t semq_encoding_load(const uint8_t* buf, uint64_t len, semq_encoding_t** out,
                                          semq_error_t* err);
/**
 * Merge `k` Encodings with the same config, id kind and manifest and
 * pairwise-disjoint ids. ::SEMQ_ERR_INCOMPATIBLE on config or kind mismatch;
 * ::SEMQ_ERR_INVALID_INPUT on manifest mismatch (`field` = part index) or a
 * repeated id (`field` = part index, `row` = row within that part).
 */
SEMQ_API semq_status_t semq_encoding_concat(const semq_encoding_t* const* parts, uint32_t k,
                                            semq_encoding_t** out, semq_error_t* err);
/** `reference.diff(candidate)`. ::SEMQ_ERR_INCOMPATIBLE on config or kind mismatch. */
SEMQ_API semq_status_t semq_encoding_diff(const semq_encoding_t* reference,
                                          const semq_encoding_t* candidate, semq_diff_t** out,
                                          semq_error_t* err);

/* -------------------------------------------------------------------------- */
/*  Diff                                                                      */
/* -------------------------------------------------------------------------- */

/** Which id list of a Diff an accessor refers to. */
typedef enum {
    SEMQ_LIST_ADDED   = 0,
    SEMQ_LIST_REMOVED = 1,
    SEMQ_LIST_CHANGED = 2
} semq_list_t;

/** A change to one manifest key. `has_before`/`has_after` are 0 when the
 *  key is absent on that side; the pointers are then NULL. */
typedef struct {
    const uint8_t* key;
    uint32_t       key_len;
    int            has_before;
    const uint8_t* before;
    uint32_t       before_len;
    int            has_after;
    const uint8_t* after;
    uint32_t       after_len;
} semq_manifest_change_t;

/** The Diff keeps both Encodings alive until it is freed. */
SEMQ_API void semq_diff_free(semq_diff_t* diff);
SEMQ_API const semq_config_t* semq_diff_config(const semq_diff_t* diff);
SEMQ_API uint32_t semq_diff_id_kind(const semq_diff_t* diff);
SEMQ_API void semq_diff_reference_id(const semq_diff_t* diff, uint8_t out[32]);
SEMQ_API void semq_diff_candidate_id(const semq_diff_t* diff, uint8_t out[32]);
SEMQ_API uint64_t semq_diff_count(const semq_diff_t* diff, uint32_t list);
SEMQ_API uint64_t semq_diff_n_unchanged(const semq_diff_t* diff);
/** Id `i` of a list, in canonical order. For `u64` kinds `*u64` is set;
 *  for `utf8` kinds `*bytes`/`*len` are set. */
SEMQ_API semq_status_t semq_diff_id(const semq_diff_t* diff, uint32_t list, uint64_t i,
                                    uint64_t* u64, const uint8_t** bytes, uint64_t* len,
                                    semq_error_t* err);
/** Hamming distance of changed id `i` (units whose symbol differs). */
SEMQ_API semq_status_t semq_diff_hamming(const semq_diff_t* diff, uint64_t i, uint64_t* out,
                                         semq_error_t* err);
SEMQ_API uint32_t semq_diff_manifest_changes(const semq_diff_t* diff);
SEMQ_API semq_status_t semq_diff_manifest_change(const semq_diff_t* diff, uint32_t i,
                                                 semq_manifest_change_t* out, semq_error_t* err);
/**
 * Differing units of an id present on both sides. Writes up to `cap`
 * entries into `units`, `ref_symbols` and `cand_symbols` and the total count
 * into `*count` (0 for an identical row). ::SEMQ_ERR_INVALID_INPUT when the
 * id is absent from either side or its kind does not match. Pass `cap = 0`
 * to query the count. Each non-NULL output array covers `cap` elements;
 * any of the three arrays may be NULL to omit that output. count is required.
 */
SEMQ_API semq_status_t semq_diff_units_u64(const semq_diff_t* diff, uint64_t id, uint32_t* units,
                                           uint8_t* ref_symbols, uint8_t* cand_symbols,
                                           uint64_t cap, uint64_t* count, semq_error_t* err);
SEMQ_API semq_status_t semq_diff_units_utf8(const semq_diff_t* diff, const uint8_t* id,
                                            uint64_t len, uint32_t* units, uint8_t* ref_symbols,
                                            uint8_t* cand_symbols, uint64_t cap, uint64_t* count,
                                            semq_error_t* err);

/* -------------------------------------------------------------------------- */
/*  Floor                                                                     */
/* -------------------------------------------------------------------------- */

/** An envelope of observed variation, bound to the context it was measured
 *  in: the config, the id kind and the state_id of the reference every null
 *  diff was taken against. Immutable; may be shared between threads. */
typedef struct semq_floor semq_floor_t;

/** Checks beyond those of ::semq_diff_within: flags combined with `|`, for
 *  ::semq_floor_measure_for and ::semq_diff_evaluate. Values are pinned; a
 *  bit not defined here is `InvalidInput`. */
typedef enum {
    SEMQ_CHECK_PER_ROW = 1  /**< every changed row against the floor's `max_hamming` */
} semq_check_t;

/** Create a floor from its fields. `config` MUST validate, `id_kind` MUST be
 *  0 or 1, `reference_id` is 32 bytes, `nulls ≥ 1`, `total_rows ≥ 1`,
 *  `changed_rows ≤ total_rows`, `hamming ≤ units_per_row(config)`;
 *  otherwise `InvalidInput` naming the field (a config field index, or
 *  SEMQ_NONE for the others). */
SEMQ_API semq_status_t semq_floor_create(const semq_config_t* config, uint32_t id_kind,
                                         const uint8_t reference_id[32], uint64_t nulls,
                                         uint64_t changed_rows, uint64_t total_rows,
                                         uint64_t hamming, semq_floor_t** out,
                                         semq_error_t* err);
SEMQ_API void semq_floor_free(semq_floor_t* floor);
/** Envelope of `k ≥ 1` null diffs; every input diff is within the result.
 *  All nulls MUST share config, id kind and reference state_id
 *  (`Incompatible` otherwise, `field` = the offending index) and each MUST
 *  be a valid null: rows in common, nothing added or removed, no change to
 *  `encoder`, `encoder_revision` or the centring fingerprint
 *  `semq.quant.centre.v1` (`InvalidInput`, `field` = index). The
 *  result records `nulls = k` and no per-row data, so its JSON form is the
 *  one SEMQ 1.0 reads. */
SEMQ_API semq_status_t semq_floor_measure(const semq_diff_t* const* nulls, uint32_t k,
                                          semq_floor_t** out, semq_error_t* err);
/** ::semq_floor_measure that also records what the checks in `checks`
 *  (::semq_check_t flags) need. With ::SEMQ_CHECK_PER_ROW the floor records
 *  `max_hamming`, the largest hamming of any changed row of any null, and
 *  `distinct_nulls`, the number of distinct `content_digest` values among
 *  the nulls' candidates. `checks == 0` is ::semq_floor_measure; an unknown
 *  bit is `InvalidInput`. */
SEMQ_API semq_status_t semq_floor_measure_for(const semq_diff_t* const* nulls, uint32_t k,
                                              uint32_t checks, semq_floor_t** out,
                                              semq_error_t* err);
SEMQ_API const semq_config_t* semq_floor_config(const semq_floor_t* floor);
SEMQ_API uint32_t semq_floor_id_kind(const semq_floor_t* floor);
SEMQ_API void semq_floor_reference_id(const semq_floor_t* floor, uint8_t out[32]);
SEMQ_API uint64_t semq_floor_nulls(const semq_floor_t* floor);
SEMQ_API uint64_t semq_floor_changed_rows(const semq_floor_t* floor);
SEMQ_API uint64_t semq_floor_total_rows(const semq_floor_t* floor);
SEMQ_API uint64_t semq_floor_hamming(const semq_floor_t* floor);
/** Largest hamming of any changed row across the nulls, or ::SEMQ_NONE for
 *  a floor without per-row data (from ::semq_floor_create,
 *  ::semq_floor_measure, or JSON without the key). */
SEMQ_API uint64_t semq_floor_max_hamming(const semq_floor_t* floor);
/** Number of distinct null states among the nulls (`1 ≤ distinct_nulls ≤
 *  nulls`): two nulls are the same when their candidates have the same
 *  `content_digest`. ::SEMQ_NONE for a floor that does not record it. */
SEMQ_API uint64_t semq_floor_distinct_nulls(const semq_floor_t* floor);
/** Length in bytes of the floor's JSON form (::semq_floor_save). */
SEMQ_API uint64_t semq_floor_json_size(const semq_floor_t* floor);
/** Write the floor's JSON form into `out` (`cap` ≥ ::semq_floor_json_size):
 *  one object, keys in the order of the floor schema, no whitespace, UTF-8
 *  without a trailing newline. `max_hamming` and `distinct_nulls` are
 *  written only when the floor records them, so a floor without per-row
 *  data has the JSON form of SEMQ 1.0. */
SEMQ_API semq_status_t semq_floor_save(const semq_floor_t* floor, uint8_t* out, uint64_t cap,
                                       semq_error_t* err);
/** Read a floor from its JSON form. Strict on the keys of the floor schema
 *  (each at most once, the version "semq-floor/1", counts as JSON integers
 *  without sign, fraction or exponent, `max_hamming` and `distinct_nulls`
 *  optional) and on JSON and UTF-8 validity; other keys are ignored, to a
 *  nesting depth of 64. The construction rules of ::semq_floor_create apply,
 *  and `hamming ≤ max_hamming ≤ units_per_row(config)` and `1 ≤
 *  distinct_nulls ≤ nulls` when present; ::SEMQ_NONE is reserved in both.
 *  Any violation is `InvalidInput`. The bytes are not retained. */
SEMQ_API semq_status_t semq_floor_load(const uint8_t* buf, uint64_t len, semq_floor_t** out,
                                       semq_error_t* err);
/** `*out = 1` iff the diff is within the floor (exact integer arithmetic):
 *  rows in common, nothing removed, changed ratio and p99 hamming at most
 *  the floor's, and no change to `encoder`, `encoder_revision` or the
 *  centring fingerprint `semq.quant.centre.v1` (changed, added or removed).
 *  The floor MUST match the diff's config, id kind and reference state_id
 *  (`Incompatible` otherwise). */
SEMQ_API semq_status_t semq_diff_within(const semq_diff_t* diff, const semq_floor_t* floor,
                                        int* out, semq_error_t* err);

/* -------------------------------------------------------------------------- */
/*  Gate evaluation                                                           */
/* -------------------------------------------------------------------------- */

/** Why a verdict failed: flags combined with `|`. Values are pinned. */
typedef enum {
    SEMQ_REASON_NO_COMMON_ROWS = 1,   /**< no row in common with the reference */
    SEMQ_REASON_REMOVED_ROWS   = 2,   /**< the candidate removed rows */
    SEMQ_REASON_CHANGED_RATIO  = 4,   /**< more of the shared rows changed than the floor's ratio */
    SEMQ_REASON_HAMMING        = 8,   /**< the p99 hamming is above the floor's */
    SEMQ_REASON_ENCODER        = 16,  /**< `encoder`, `encoder_revision` or the centring fingerprint changed */
    SEMQ_REASON_ROW_ABOVE_MAX  = 32   /**< per-row check: a row changed more than any null row */
} semq_reason_t;

/** The result of an evaluation. Immutable; may be shared between threads. */
typedef struct semq_verdict semq_verdict_t;
/** Evaluate a diff against a floor with the checks of ::semq_diff_within
 *  and those in `checks` (::semq_check_t flags; an unknown bit is
 *  `InvalidInput`). With `checks == 0`, `passed` equals ::semq_diff_within;
 *  a new check is a new flag, so existing callers keep their verdicts. The
 *  floor MUST match the diff's config, id kind and reference state_id
 *  (`Incompatible` otherwise), and ::SEMQ_CHECK_PER_ROW needs a floor with
 *  `max_hamming` (`Incompatible` otherwise). */
SEMQ_API semq_status_t semq_diff_evaluate(const semq_diff_t* diff, const semq_floor_t* floor,
                                          uint32_t checks, semq_verdict_t** out,
                                          semq_error_t* err);
SEMQ_API void semq_verdict_free(semq_verdict_t* verdict);
/** 1 iff no check failed (`reasons == 0`). */
SEMQ_API int semq_verdict_passed(const semq_verdict_t* verdict);
/** The failed checks, as ::semq_reason_t flags; 0 when the verdict passed. */
SEMQ_API uint32_t semq_verdict_reasons(const semq_verdict_t* verdict);
/** Rows the per-row check flagged (0 when it is off). */
SEMQ_API uint64_t semq_verdict_row_count(const semq_verdict_t* verdict);
/** Index in the diff's ::SEMQ_LIST_CHANGED list of flagged row `i`, in
 *  canonical id order; ::SEMQ_NONE when `i` is out of range. */
SEMQ_API uint64_t semq_verdict_row(const semq_verdict_t* verdict, uint64_t i);

/* -------------------------------------------------------------------------- */
/*  Build information and utilities                                           */
/* -------------------------------------------------------------------------- */

/** Core version string, from the repository `VERSION` file. */
SEMQ_API const char* semq_core_version(void);
/** Compile-time build recipe identifier. Not a provenance proof. */
SEMQ_API const char* semq_build_id(void);
/** Effective kernel for an operator on this host ("scalar", "neon", ...). */
SEMQ_API const char* semq_backend_name(uint32_t op);
/** Static name of a status code ("ok", "invalid_input", ...). */
SEMQ_API const char* semq_status_name(uint32_t status);
/** SHA-256 (FIPS 180-4) of `len` bytes. Pinned by conformance vector 0. */
SEMQ_API void semq_sha256(const uint8_t* data, uint64_t len, uint8_t out[32]);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* SEMQ_H */
