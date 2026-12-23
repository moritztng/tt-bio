// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 NoC scatter -> in-place retile -> t2pk (tt_bio/bres_t2_fuse.py).
// Shared CB layout, exact byte-budget pool offsets, spatial-tile owner mapping (exact match to
// bres_t2_fuse.x_owner_map), and same-core CB sync IDs for Wormhole 8x9 (72 cores).
#pragma once

#include <cstdint>

namespace bres_t2 {

constexpr uint32_t TILE = 32;
constexpr uint32_t BFP8_TILE_BYTES = 1088;
constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;

// Fixed CB indices:
//   cb_xbuf (c_31): resident spatial tiles for b[c] -> x[b] (max 2 tiles * KT_C * 32 * 1088 = 557,056 B)
//   cb_pool (c_0):  shared 484,352 B scratch pool reused sequentially across:
//     - Phase 1 (`bmm_res`, <= 333,696 B): CB_P1_B, CB_P1_A, CB_P1_A_RAW (TA=1), CB_P1_OUT
//     - Retile (409,600 B): CB_RM (32 bf16), CB_TZ (32 bf16), CB_RETILE_X (KT_C*32 bfp8)
//     - Phase 2 (`t2pk`, 484,352 B): CB_W, CB_P (aliases CB_XC fp32), CB_OUT, CB_G, CB_Z, CB_LN
//   Small fixed CBs (22,528 B + 64 B sync = 22,592 B):
//     c_10 cb_scaler (1 bf16 = 2,048 B)
//     c_11 cb_eps (1 fp32 = 4,096 B)
//     c_12 cb_mean (MB fp32 = 8,192 B, aliases rstd)
//     c_17 cb_tmp (MB fp32 = 8,192 B)
//     c_24 cb_sync_p1 (32 B, BRISC -> TRISC after Phase 1 scatter barrier)
//     c_25 cb_sync_rt (32 B, TRISC -> BRISC after retile copies back into CB_XBUF)
//   Total allocated L1 per core = 557,056 + 484,352 + 22,592 = 1,064,000 B <= 1,186,110 B.
constexpr uint32_t CB_POOL = 0;
constexpr uint32_t CB_P1_B = 1;
constexpr uint32_t CB_P1_A = 2;
constexpr uint32_t CB_P1_A_RAW = 3;
constexpr uint32_t CB_P1_OUT = 4;

constexpr uint32_t CB_W = 5;
constexpr uint32_t CB_OUT = 6;
constexpr uint32_t CB_LN = 7;
constexpr uint32_t CB_P = 8;
constexpr uint32_t CB_G = 9;
constexpr uint32_t CB_Z = 13;
constexpr uint32_t CB_BIAS = 14;  // optional folded p_bias inside CB_POOL (Phase 2)
constexpr uint32_t CB_XC = 16;  // aliases CB_P during Phase 2 LayerNorm (MB * KT_C fp32)

constexpr uint32_t CB_SCALER = 10;
constexpr uint32_t CB_EPS = 11;
constexpr uint32_t CB_MEAN = 12;
constexpr uint32_t CB_TMP = 17;
constexpr uint32_t CB_SYNC_P1 = 24;
constexpr uint32_t CB_SYNC_RT = 25;
constexpr uint32_t CB_SYNC_WR = 26;

constexpr uint32_t CB_RM = 28;
constexpr uint32_t CB_TZ = 29;
constexpr uint32_t CB_RETILE_X = 30;
constexpr uint32_t CB_XBUF = 31;

constexpr uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + a - 1) & ~(a - 1);
}

// Rebind a local CB descriptor inside CB_POOL without allocating extra L1.
// On TRISC (UNPACK/PACK), LocalCBInterface fields are in 16-byte words.
// On BRISC/NCRISC (dataflow_api.h), LocalCBInterface fields are in bytes (see get_read_ptr/get_write_ptr).
inline void rebind_cb(uint32_t cb_id, uint32_t base_addr_bytes, uint32_t size_bytes, uint32_t page_size_bytes) {
    auto& intf = get_local_cb_interface(cb_id);
    const uint32_t base_16 = base_addr_bytes >> 4;
    const uint32_t size_16 = size_bytes >> 4;
    intf.fifo_rd_ptr = base_16;
    intf.fifo_wr_ptr = base_16;
    intf.fifo_size = size_16;
    intf.fifo_limit = base_16 + size_16;
    intf.fifo_page_size = page_size_bytes >> 4;
    intf.fifo_num_pages = size_bytes / page_size_bytes;
}

inline void rebind_cb_df(uint32_t cb_id, uint32_t base_addr_bytes, uint32_t size_bytes, uint32_t page_size_bytes) {
    auto& intf = get_local_cb_interface(cb_id);
    intf.fifo_rd_ptr = base_addr_bytes;
    intf.fifo_wr_ptr = base_addr_bytes;
    intf.fifo_size = size_bytes;
    intf.fifo_limit = base_addr_bytes + size_bytes;
    intf.fifo_page_size = page_size_bytes;
    intf.fifo_num_pages = size_bytes / page_size_bytes;
}

// Exact byte offsets inside CB_POOL for Phase 1, Retile, and Phase 2.
template <uint32_t ST, uint32_t KT_C, uint32_t NT_Z, uint32_t MB, bool TA, bool PERSIST_W = false,
          uint32_t P1_B_DEPTH = 2, bool HAS_BIAS = false, bool Z_BF16 = false>
struct PoolLayout {
    static constexpr uint32_t SP = ST * ST;
    static constexpr uint32_t BLK = MB * NT_Z;
    static constexpr uint32_t Z_TILE_BYTES = Z_BF16 ? BF16_TILE_BYTES : BFP8_TILE_BYTES;

    // Phase 1 offsets
    static constexpr uint32_t p1_b_sz = P1_B_DEPTH * SP * BFP8_TILE_BYTES;
    static constexpr uint32_t p1_a_sz = 2 * ST * (TA ? BF16_TILE_BYTES : BFP8_TILE_BYTES);
    static constexpr uint32_t p1_araw_sz = TA ? (2 * ST * BFP8_TILE_BYTES) : 0;
    static constexpr uint32_t p1_out_sz = 2 * ST * BFP8_TILE_BYTES;
    static constexpr uint32_t p1_b_off = 0;
    static constexpr uint32_t p1_a_off = align_up(p1_b_off + p1_b_sz, 32);
    static constexpr uint32_t p1_araw_off = align_up(p1_a_off + p1_a_sz, 32);
    static constexpr uint32_t p1_out_off = align_up(p1_araw_off + p1_araw_sz, 32);
    static constexpr uint32_t p1_total = align_up(p1_out_off + p1_out_sz, 32);

    // Retile offsets
    static constexpr uint32_t rt_rm_sz = TILE * BF16_TILE_BYTES;
    static constexpr uint32_t rt_tz_sz = TILE * BF16_TILE_BYTES;
    static constexpr uint32_t rt_x_sz = KT_C * TILE * BFP8_TILE_BYTES;
    static constexpr uint32_t rt_rm_off = 0;
    static constexpr uint32_t rt_tz_off = align_up(rt_rm_off + rt_rm_sz, 32);
    static constexpr uint32_t rt_x_off = align_up(rt_tz_off + rt_tz_sz, 32);
    static constexpr uint32_t rt_total = align_up(rt_x_off + rt_x_sz, 32);

    // Phase 2 offsets
    static constexpr uint32_t p2_w_sz = PERSIST_W ? 0 : (KT_C * NT_Z * BF16_TILE_BYTES);
    static constexpr uint32_t p2_p_sz = 2 * BLK * BF16_TILE_BYTES;  // aliases CB_XC (MB*KT_C*4096)
    static constexpr uint32_t p2_out_sz = 2 * BLK * Z_TILE_BYTES;
    static constexpr uint32_t p2_g_sz = 2 * BLK * BFP8_TILE_BYTES;
    static constexpr uint32_t p2_z_sz = 2 * BLK * Z_TILE_BYTES;
    static constexpr uint32_t p2_ln_sz = MB * KT_C * BF16_TILE_BYTES;
    static constexpr uint32_t p2_w_off = 0;
    static constexpr uint32_t p2_p_off = PERSIST_W ? 0 : align_up(p2_w_off + p2_w_sz, 32);
    static constexpr uint32_t p2_out_off = align_up(p2_p_off + p2_p_sz, 32);
    static constexpr uint32_t p2_g_off = align_up(p2_out_off + p2_out_sz, 32);
    static constexpr uint32_t p2_z_off = align_up(p2_g_off + p2_g_sz, 32);
    static constexpr uint32_t p2_ln_off = align_up(p2_z_off + p2_z_sz, 32);
    static constexpr uint32_t p2_bias_sz = HAS_BIAS ? (NT_Z * BF16_TILE_BYTES) : 0;
    static constexpr uint32_t p2_bias_off = align_up(p2_ln_off + p2_ln_sz, 32);
    static constexpr uint32_t p2_total = align_up(p2_bias_off + p2_bias_sz, 32);

    static constexpr uint32_t pool_raw =
        (p1_total > rt_total ? (p1_total > p2_total ? p1_total : p2_total)
                             : (rt_total > p2_total ? rt_total : p2_total));
    static constexpr uint32_t pool_size = ((pool_raw + 69632u - 1u) / 69632u) * 69632u;  // lcm(1088, 2048, 4096)
};

// Exact match to tt_bio/bres_t2_fuse.py:x_owner_map(mt, nt, ncores, b_chunk).
inline void x_owner(uint32_t db, uint32_t i, uint32_t j, uint32_t st, uint32_t ncores,
                    uint32_t& out_core, uint32_t& out_slot) {
    const uint32_t idx = (db * st + i) * st + j;
    out_core = idx % ncores;
    out_slot = idx / ncores;
}

// Physical coordinate lookup packed as (noc_x << 8) | noc_y in common runtime args.
inline void unpack_xy(uint32_t packed, uint32_t& x, uint32_t& y) {
    x = (packed >> 8) & 0xffu;
    y = packed & 0xffu;
}

}  // namespace bres_t2
