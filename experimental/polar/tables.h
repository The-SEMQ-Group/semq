/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 *
 * Canonical POLAR constants for the POL1 profile, derived on macOS ARM64.
 * The hexadecimal literals fix binary64 values. Never refit at runtime.
 * SHA-256 of the arrays in declaration order, row-major, little-endian
 * binary64 followed by unsigned bytes:
 * 8caf06b8ba29abb59605e4297e5059a194c34af506b279d51b1433290d86367b
 */

#ifndef SEMQ_POLAR_TABLES_H
#define SEMQ_POLAR_TABLES_H

#include <stdint.h>

/* A radius equal to a cut belongs to the higher interval. */
static const double polar_cuts[7] = {
    0x1.69689be6900b8p-2,
    0x1.2ab32f620b43dp-1,
    0x1.9af385821ee93p-1,
    0x1.070bd833450b8p+0,
    0x1.45d518de8e204p+0,
    0x1.8fb8ab8a979a8p+0,
    0x1.f38aa2157c238p+0,
};

static const double polar_subcuts[8] = {
    0x1.bb47da5ad9304p-3,
    0x1.e2399bccea2a4p-2,
    0x1.62e5356b64a1cp-1,
    0x1.d3bae70198509p-1,
    0x1.2585611eb815ep+0,
    0x1.68e17a61a8a5cp+0,
    0x1.bcd38fe01452cp+0,
    0x1.24b921b703c51p+1,
};

static const double polar_radii[8] = {
    0x1.dbdbce4eb74eep-3,
    0x1.e4e350a5c46fap-2,
    0x1.62f4b671344fdp-1,
    0x1.d2f2549309829p-1,
    0x1.249e861d0555cp+0,
    0x1.670baba016eacp+0,
    0x1.b865ab75184a3p+0,
    0x1.1757cc5aeffe6p+1,
};

/* Each base bin has a lower and an upper centroid. */
static const double polar_subradii[8][2] = {
    {0x1.26226d378d311p-3, 0x1.2836a3bf1297cp-2},
    {0x1.a7b9bfc35f4eep-2, 0x1.0e5cbbeb3a82dp-1},
    {0x1.46f29ce351806p-1, 0x1.7ed7cdf377c31p-1},
    {0x1.b70d76911f177p-1, 0x1.f06857721189bp-1},
    {0x1.15e7c205b6b4ep+0, 0x1.35230037b976fp+0},
    {0x1.56959a767da4fp+0, 0x1.7b2d5a4cd3a6cp+0},
    {0x1.a480743c8d68ep+0, 0x1.d526ab839b3c9p+0},
    {0x1.0adff455f576ap+1, 0x1.3e924f1812138p+1},
};

/* (cos, sin) in increasing sector order at offsets 0, 16 and 48. */
static const double polar_unit[112][2] = {
    /* 16 sectors */
    {-0x1.f6297cff75cb0p-1, -0x1.8f8b83c69a617p-3},
    {-0x1.a9b66290ea1a4p-1, -0x1.1c73b39ae68c8p-1},
    {-0x1.1c73b39ae68c6p-1, -0x1.a9b66290ea1a4p-1},
    {-0x1.8f8b83c69a608p-3, -0x1.f6297cff75cb0p-1},
    {0x1.8f8b83c69a60dp-3, -0x1.f6297cff75cb0p-1},
    {0x1.1c73b39ae68c7p-1, -0x1.a9b66290ea1a4p-1},
    {0x1.a9b66290ea1a4p-1, -0x1.1c73b39ae68c7p-1},
    {0x1.f6297cff75cb0p-1, -0x1.8f8b83c69a612p-3},
    {0x1.f6297cff75cb0p-1, 0x1.8f8b83c69a612p-3},
    {0x1.a9b66290ea1a4p-1, 0x1.1c73b39ae68c7p-1},
    {0x1.1c73b39ae68c7p-1, 0x1.a9b66290ea1a4p-1},
    {0x1.8f8b83c69a614p-3, 0x1.f6297cff75cb0p-1},
    {-0x1.8f8b83c69a610p-3, 0x1.f6297cff75cb0p-1},
    {-0x1.1c73b39ae68c6p-1, 0x1.a9b66290ea1a4p-1},
    {-0x1.a9b66290ea1a4p-1, 0x1.1c73b39ae68c8p-1},
    {-0x1.f6297cff75cb0p-1, 0x1.8f8b83c69a617p-3},
    /* 32 sectors */
    {-0x1.fd88da3d12525p-1, -0x1.917a6bc29b43cp-4},
    {-0x1.e9f4156c62ddap-1, -0x1.294062ed59f06p-2},
    {-0x1.c38b2f180bdb0p-1, -0x1.e2b5d3806f63fp-2},
    {-0x1.8bc806b151741p-1, -0x1.44cf325091dd6p-1},
    {-0x1.44cf325091dd5p-1, -0x1.8bc806b151742p-1},
    {-0x1.e2b5d3806f63cp-2, -0x1.c38b2f180bdb1p-1},
    {-0x1.294062ed59f02p-2, -0x1.e9f4156c62ddbp-1},
    {-0x1.917a6bc29b42fp-4, -0x1.fd88da3d12526p-1},
    {0x1.917a6bc29b438p-4, -0x1.fd88da3d12525p-1},
    {0x1.294062ed59f05p-2, -0x1.e9f4156c62ddap-1},
    {0x1.e2b5d3806f63ep-2, -0x1.c38b2f180bdb0p-1},
    {0x1.44cf325091dd6p-1, -0x1.8bc806b151741p-1},
    {0x1.8bc806b151741p-1, -0x1.44cf325091dd5p-1},
    {0x1.c38b2f180bdb0p-1, -0x1.e2b5d3806f63dp-2},
    {0x1.e9f4156c62ddbp-1, -0x1.294062ed59f04p-2},
    {0x1.fd88da3d12526p-1, -0x1.917a6bc29b434p-4},
    {0x1.fd88da3d12526p-1, 0x1.917a6bc29b434p-4},
    {0x1.e9f4156c62ddbp-1, 0x1.294062ed59f04p-2},
    {0x1.c38b2f180bdb0p-1, 0x1.e2b5d3806f63dp-2},
    {0x1.8bc806b151741p-1, 0x1.44cf325091dd5p-1},
    {0x1.44cf325091dd9p-1, 0x1.8bc806b15173fp-1},
    {0x1.e2b5d3806f63ep-2, 0x1.c38b2f180bdb0p-1},
    {0x1.294062ed59f05p-2, 0x1.e9f4156c62ddap-1},
    {0x1.917a6bc29b418p-4, 0x1.fd88da3d12526p-1},
    {-0x1.917a6bc29b40fp-4, 0x1.fd88da3d12526p-1},
    {-0x1.294062ed59f02p-2, 0x1.e9f4156c62ddbp-1},
    {-0x1.e2b5d3806f63cp-2, 0x1.c38b2f180bdb1p-1},
    {-0x1.44cf325091dd8p-1, 0x1.8bc806b15173fp-1},
    {-0x1.8bc806b15173ep-1, 0x1.44cf325091dd9p-1},
    {-0x1.c38b2f180bdb0p-1, 0x1.e2b5d3806f63fp-2},
    {-0x1.e9f4156c62ddap-1, 0x1.294062ed59f06p-2},
    {-0x1.fd88da3d12526p-1, 0x1.917a6bc29b41dp-4},
    /* 64 sectors */
    {-0x1.ff621e3796d7ep-1, -0x1.91f65f10dd80dp-5},
    {-0x1.fa7557f08a517p-1, -0x1.2c8106e8e613cp-3},
    {-0x1.f0a7efb9230d7p-1, -0x1.f19f97b215f21p-3},
    {-0x1.e212104f686e4p-1, -0x1.58f9a75ab1fe2p-2},
    {-0x1.ced7af43cc773p-1, -0x1.b5d1009e15cbfp-2},
    {-0x1.b728345196e3dp-1, -0x1.073879922ffeep-1},
    {-0x1.9b3e047f38740p-1, -0x1.30ff7fce17036p-1},
    {-0x1.7b5df226aafadp-1, -0x1.57d69348ceca1p-1},
    {-0x1.57d69348ceca0p-1, -0x1.7b5df226aafafp-1},
    {-0x1.30ff7fce17035p-1, -0x1.9b3e047f38741p-1},
    {-0x1.073879922ffedp-1, -0x1.b728345196e3ep-1},
    {-0x1.b5d1009e15cc3p-2, -0x1.ced7af43cc772p-1},
    {-0x1.58f9a75ab1fdbp-2, -0x1.e212104f686e5p-1},
    {-0x1.f19f97b215f1ap-3, -0x1.f0a7efb9230d7p-1},
    {-0x1.2c8106e8e6136p-3, -0x1.fa7557f08a517p-1},
    {-0x1.91f65f10dd813p-5, -0x1.ff621e3796d7ep-1},
    {0x1.91f65f10dd824p-5, -0x1.ff621e3796d7ep-1},
    {0x1.2c8106e8e613ap-3, -0x1.fa7557f08a517p-1},
    {0x1.f19f97b215f1ep-3, -0x1.f0a7efb9230d7p-1},
    {0x1.58f9a75ab1fddp-2, -0x1.e212104f686e5p-1},
    {0x1.b5d1009e15cbep-2, -0x1.ced7af43cc773p-1},
    {0x1.073879922ffedp-1, -0x1.b728345196e3ep-1},
    {0x1.30ff7fce17036p-1, -0x1.9b3e047f38740p-1},
    {0x1.57d69348ceca1p-1, -0x1.7b5df226aafaep-1},
    {0x1.7b5df226aafaep-1, -0x1.57d69348ceca1p-1},
    {0x1.9b3e047f38741p-1, -0x1.30ff7fce17035p-1},
    {0x1.b728345196e3ep-1, -0x1.073879922ffedp-1},
    {0x1.ced7af43cc774p-1, -0x1.b5d1009e15cbdp-2},
    {0x1.e212104f686e4p-1, -0x1.58f9a75ab1fe0p-2},
    {0x1.f0a7efb9230d7p-1, -0x1.f19f97b215f1cp-3},
    {0x1.fa7557f08a517p-1, -0x1.2c8106e8e6138p-3},
    {0x1.ff621e3796d7ep-1, -0x1.91f65f10dd7fcp-5},
    {0x1.ff621e3796d7ep-1, 0x1.91f65f10dd7fcp-5},
    {0x1.fa7557f08a517p-1, 0x1.2c8106e8e6138p-3},
    {0x1.f0a7efb9230d7p-1, 0x1.f19f97b215f1cp-3},
    {0x1.e212104f686e4p-1, 0x1.58f9a75ab1fe0p-2},
    {0x1.ced7af43cc774p-1, 0x1.b5d1009e15cbdp-2},
    {0x1.b728345196e3ep-1, 0x1.073879922ffedp-1},
    {0x1.9b3e047f38741p-1, 0x1.30ff7fce17035p-1},
    {0x1.7b5df226aafaep-1, 0x1.57d69348ceca1p-1},
    {0x1.57d69348ceca1p-1, 0x1.7b5df226aafaep-1},
    {0x1.30ff7fce17032p-1, 0x1.9b3e047f38743p-1},
    {0x1.073879922ffedp-1, 0x1.b728345196e3ep-1},
    {0x1.b5d1009e15cc5p-2, 0x1.ced7af43cc772p-1},
    {0x1.58f9a75ab1fd9p-2, 0x1.e212104f686e5p-1},
    {0x1.f19f97b215f1ep-3, 0x1.f0a7efb9230d7p-1},
    {0x1.2c8106e8e614ap-3, 0x1.fa7557f08a516p-1},
    {0x1.91f65f10dd804p-5, 0x1.ff621e3796d7ep-1},
    {-0x1.91f65f10dd7f3p-5, 0x1.ff621e3796d7ep-1},
    {-0x1.2c8106e8e6146p-3, 0x1.fa7557f08a516p-1},
    {-0x1.f19f97b215f1ap-3, 0x1.f0a7efb9230d7p-1},
    {-0x1.58f9a75ab1fd7p-2, 0x1.e212104f686e6p-1},
    {-0x1.b5d1009e15cc3p-2, 0x1.ced7af43cc772p-1},
    {-0x1.073879922ffedp-1, 0x1.b728345196e3ep-1},
    {-0x1.30ff7fce17032p-1, 0x1.9b3e047f38743p-1},
    {-0x1.57d69348ceca0p-1, 0x1.7b5df226aafafp-1},
    {-0x1.7b5df226aafadp-1, 0x1.57d69348ceca1p-1},
    {-0x1.9b3e047f38742p-1, 0x1.30ff7fce17033p-1},
    {-0x1.b728345196e3dp-1, 0x1.073879922ffeep-1},
    {-0x1.ced7af43cc771p-1, 0x1.b5d1009e15cc6p-2},
    {-0x1.e212104f686e5p-1, 0x1.58f9a75ab1fdap-2},
    {-0x1.f0a7efb9230d7p-1, 0x1.f19f97b215f21p-3},
    {-0x1.fa7557f08a516p-1, 0x1.2c8106e8e614cp-3},
    {-0x1.ff621e3796d7ep-1, 0x1.91f65f10dd80dp-5},
};

/* Rows: fifth angle bit, sixth angle bit, fourth radius bit. Rank 0 wins. */
static const uint8_t polar_priority[3][8] = {
    {22u, 18u, 12u, 7u, 4u, 3u, 2u, 0u},
    {23u, 21u, 20u, 19u, 15u, 11u, 8u, 5u},
    {10u, 14u, 17u, 16u, 13u, 9u, 6u, 1u},
};

#endif /* SEMQ_POLAR_TABLES_H */
