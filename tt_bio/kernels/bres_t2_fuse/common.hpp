// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 NoC scatter -> in-place retile -> t2pk (tt_bio/bres_t2_fuse.py).
// Shared CB layout, spatial-tile owner mapping (exact match to bres_t2_fuse.x_owner_map), and
// two-phase barrier helpers for Wormhole 8x9 (72 cores).
#pragma once

#include <cstdint>

namespace bres_t2 {

constexpr uint32_t TILE = 32;
constexpr uint32_t BFP8_TILE_BYTES = 1088;
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;

// Fixed CB layout matching Plan Phase 1 budget (1,063,936 B <= 1,186,110 B):
//   cb_xbuf (c_31): resident spatial tiles for b[c] -> x[b] (max 2 tiles * Kt_c * 32 * 1088 = 557,056 B)
//   Phase 1 (`bmm_res`):
//     c_0  cb_p1_a (bfp8/bf16), c_1 cb_p1_b (bfp8), c_2 cb_p1_a_raw (bfp8, TA=1), c_16 cb_p1_out (bfp8)
//   Retile (aliases inside Phase 2's 506,880 B budget before Wp/g/z are loaded):
//     c_28 cb_rm (32 bf16 = 65,536 B), c_29 cb_tz (32 bf16 = 65,536 B),
//     retiled_x staging (256 bfp8 = 278,528 B; total 409,600 B <= 506,880 B)
//   Phase 2 (`t2pk`, Mb=2, no_gb=1, psig=2, ln_batch=1, ln_fused=1, mr_alias=1, drop_var=1, xc_p_alias=1):
//     c_1  cb_w (Wp, Kt_c * Nt_z * 2048)
//     c_2  cb_out (2 * Mb * Nt_z * 1088)
//     c_3  cb_ln (Mb * Kt_c * 2048)
//     c_4  cb_p (2 * Mb * Nt_z * 2048, aliases c_16 xc and c_26 sg)
//     c_5  cb_g (2 * Mb * Nt_z * 1088)
//     c_7  cb_z (2 * Mb * Nt_z * 1088)
//     c_8  cb_gamma (1 * 2048, unused scalar slot when no_gb=1)
//     c_10 cb_scaler (1 * 4096), c_11 cb_eps (1 * 4096), c_12 cb_mean (Mb * 4096, aliases rstd),
//     c_17 cb_tmp (Mb * 4096)
constexpr uint32_t CB_P1_A = 0;
constexpr uint32_t CB_P1_B = 1;
constexpr uint32_t CB_P1_A_RAW = 2;
constexpr uint32_t CB_P1_OUT = 16;

constexpr uint32_t CB_W = 1;
constexpr uint32_t CB_OUT = 2;
constexpr uint32_t CB_LN = 3;
constexpr uint32_t CB_P = 4;
constexpr uint32_t CB_G = 5;
constexpr uint32_t CB_Z = 7;
constexpr uint32_t CB_SCALER = 10;
constexpr uint32_t CB_EPS = 11;
constexpr uint32_t CB_MEAN = 12;
constexpr uint32_t CB_TMP = 17;
constexpr uint32_t CB_RM = 28;
constexpr uint32_t CB_TZ = 29;
constexpr uint32_t CB_XBUF = 31;

// Exact match to tt_bio/bres_t2_fuse.py:x_owner_map(mt, nt, ncores).
inline void x_owner(uint32_t i, uint32_t j, uint32_t nt, uint32_t ncores,
                    uint32_t& out_core, uint32_t& out_slot) {
    const uint32_t idx = i * nt + j;
    out_core = idx % ncores;
    out_slot = idx / ncores;
}

// Physical coordinate lookup for linear core id [0..ncores-1] packed row-major in (gx, gy).
inline void core_xy(uint32_t core_id, uint32_t gx, uint32_t& x, uint32_t& y) {
    x = core_id % gx;
    y = core_id / gx;
}

}  // namespace bres_t2
