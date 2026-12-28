// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 scatter -> in-place retile -> t2pk compute (TRISC).
//
// Per batch b in [0, B):
//   1. Phase 1 (`bmm_res` compute): identical fp32 DEST accumulation order over k=0..ST-1 against
//      resident b[b, c] in CB_P1_B, packing ST bfp8 tiles per row tile into CB_P1_OUT.
//   2. Waits for CB_SYNC_P1 from reader (all remote NCRISC scatters into CB_XBUF complete).
//   3. Retile (owned slots): transforms each owned spatial tile in CB_XBUF[slot] from channel-major
//      [ct][c] (i x j) to row-major [i][ct] (j x c) using CB_RM (64 KB) + CB_TZ (64 KB) +
//      CB_RETILE_X (278.5 KB) = 409,600 B <= 484,352 B CB_POOL, then copies CB_RETILE_X back into
//      CB_XBUF[slot] tile-by-tile and pushes CB_SYNC_RT so reader may safely load Wp.
//   4. Phase 2 (`t2pk` compute): centered fp32 LayerNorm (no_gb, CB_XC aliases CB_P) + linear_z
//      (Wp) + sigmoid(g) + resid_add(z) reading x directly from CB_XBUF[slot].
//
// Compile-time args:
//   0: B, 1: ST, 2: KT_C, 3: NT_Z, 4: MB, 5: TA, 6: TB, 7: SBW
#include <cstdint>

#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "../trimul_gin_moved/sigmoid_lut2.hpp"
#include "../common/mm_fid.hpp"
#include "common.hpp"

#ifdef BRES_T2_P1_FID
constexpr auto P1_FID = static_cast<MathFidelity>(BRES_T2_P1_FID);
#elif defined(TRISC_MATH)
constexpr auto P1_FID = static_cast<MathFidelity>(MATH_FIDELITY);
#else
constexpr auto P1_FID = MathFidelity::HiFi4;
#endif

#ifdef BRES_T2_P2_FID
constexpr auto P2_FID = static_cast<MathFidelity>(BRES_T2_P2_FID);
#elif defined(TRISC_MATH)
constexpr auto P2_FID = static_cast<MathFidelity>(MATH_FIDELITY);
#else
constexpr auto P2_FID = MathFidelity::HiFi4;
#endif

#ifndef BRES_T2_Z8_FP32
#define BRES_T2_Z8_FP32 1
#endif

template <MathFidelity FID, bool TB>
ALWI void p1_block_math(uint32_t in0, uint32_t in1, uint32_t idst, uint32_t ct, uint32_t rt) {
#ifdef TRISC_MATH
#ifdef ARCH_BLACKHOLE
    volatile uint32_t en = *(throttle_ptr) % 2;
    if (en) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<FID, MM_THROTTLE_MAX>(in0, in1, TB, ct, rt);
            throttled_mop_status = 1;
        }
        llk_math_matmul<FID, MM_THROTTLE_MAX>(idst, ct, rt);
    } else {
        if (throttled_mop_status != 0) {
            llk_math_matmul_init<FID, MM_THROTTLE>(in0, in1, TB, ct, rt);
            throttled_mop_status = 0;
        }
        llk_math_matmul<FID, MM_THROTTLE>(idst, ct, rt);
    }
#else
    llk_math_matmul<FID, MM_THROTTLE>(idst, ct, rt);
#endif
#endif
}

namespace {

template <uint32_t KT_C, bool COMPACT_TZ = false>
ALWI void retile_slot_in_place(uint32_t slot) {
    using namespace bres_t2;
    constexpr uint32_t RT = 4;
    constexpr uint32_t CH_COUNT = KT_C * TILE;
    const uint32_t slot_off = slot * CH_COUNT;

    cb_reserve_back(CB_RETILE_X, CH_COUNT);
    for (uint32_t ct = 0; ct < KT_C; ++ct) {
        const uint32_t in_off = slot_off + ct * TILE;

        // 1. Unpack 32 channel-major bfp8 tiles [c=0..31](i x j) -> untilize into CB_RM (bf16).
        reconfig_data_format_srca(CB_XBUF);
        copy_tile_to_dst_init_short(CB_XBUF);
        pack_reconfig_data_format(CB_RM);
        pack_untilize_dest_init<RT, TILE>(CB_RM);
        cb_reserve_back(CB_RM, TILE);
        for (uint32_t g = 0; g < TILE / RT; ++g) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < RT; ++k) copy_tile(CB_XBUF, in_off + g * RT + k, k);
            tile_regs_commit();
            tile_regs_wait();
            pack_untilize_dest<RT, TILE>(CB_RM, 1, g);
            tile_regs_release();
        }
        pack_untilize_uninit(CB_RM);
        cb_push_back(CB_RM, TILE);

        if constexpr (COMPACT_TZ) {
            // 2+3. Fuse tilize (2 tiles) + transpose into CB_RETILE_X so CB_TZ shrinks 64 KB -> 4 KB.
            constexpr uint32_t RT_TZ = 2;
            cb_wait_front(CB_RM, TILE);
            for (uint32_t i0 = 0; i0 < TILE; i0 += RT_TZ) {
                reconfig_data_format_srca(CB_RM);
                pack_reconfig_data_format(CB_TZ);
                tilize_init(CB_RM, 1, CB_TZ);
                cb_reserve_back(CB_TZ, RT_TZ);
                tile_regs_acquire();
                for (uint32_t k = 0; k < RT_TZ; ++k) {
                    UNPACK((llk_unpack_tilize(CB_RM, (i0 + k) * TILE, 1)));
                    MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(k)));
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < RT_TZ; ++k) pack_tile<true>(k, CB_TZ, k);
                tile_regs_release();
                cb_push_back(CB_TZ, RT_TZ);
                tilize_uninit(CB_RM, CB_TZ);

                reconfig_data_format_srca(CB_TZ);
                pack_reconfig_data_format(CB_RETILE_X);
                transpose_wh_init_short(CB_TZ);
                cb_wait_front(CB_TZ, RT_TZ);
                tile_regs_acquire();
                for (uint32_t k = 0; k < RT_TZ; ++k) transpose_wh_tile(CB_TZ, k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < RT_TZ; ++k) pack_tile<true>(k, CB_RETILE_X, (i0 + k) * KT_C + ct);
                tile_regs_release();
                cb_pop_front(CB_TZ, RT_TZ);
            }
            cb_pop_front(CB_RM, TILE);
        } else {
            // 2. Tilize each row-major page [c x j] -> CB_TZ (bf16).
            reconfig_data_format_srca(CB_RM);
            pack_reconfig_data_format(CB_TZ);
            tilize_init(CB_RM, 1, CB_TZ);
            cb_wait_front(CB_RM, TILE);
            cb_reserve_back(CB_TZ, TILE);
            for (uint32_t i0 = 0; i0 < TILE; i0 += RT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < RT; ++k) {
                    UNPACK((llk_unpack_tilize(CB_RM, (i0 + k) * TILE, 1)));
                    MATH((llk_math_eltwise_unary_datacopy<A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(k)));
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < RT; ++k) pack_tile<true>(k, CB_TZ, i0 + k);
                tile_regs_release();
            }
            cb_push_back(CB_TZ, TILE);
            cb_pop_front(CB_RM, TILE);
            tilize_uninit(CB_RM, CB_TZ);

            // 3. Transpose [c x j] -> [j x c] and pack into CB_RETILE_X at [i * KT_C + ct].
            reconfig_data_format_srca(CB_TZ);
            pack_reconfig_data_format(CB_RETILE_X);
            transpose_wh_init_short(CB_TZ);
            cb_wait_front(CB_TZ, TILE);
            for (uint32_t i0 = 0; i0 < TILE; i0 += RT) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < RT; ++k) transpose_wh_tile(CB_TZ, i0 + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < RT; ++k) pack_tile<true>(k, CB_RETILE_X, (i0 + k) * KT_C + ct);
                tile_regs_release();
            }
            cb_pop_front(CB_TZ, TILE);
        }
    }
    cb_push_back(CB_RETILE_X, CH_COUNT);

    // 4. Copy retiled bfp8 tiles back into CB_XBUF[slot].
    cb_wait_front(CB_RETILE_X, CH_COUNT);
    reconfig_data_format_srca(CB_RETILE_X);
    copy_tile_to_dst_init_short(CB_RETILE_X);
    pack_reconfig_data_format(CB_XBUF);
    for (uint32_t t0 = 0; t0 < CH_COUNT; t0 += RT) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < RT; ++k) copy_tile(CB_RETILE_X, t0 + k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < RT; ++k) pack_tile<true>(k, CB_XBUF, slot_off + t0 + k);
        tile_regs_release();
    }
    cb_pop_front(CB_RETILE_X, CH_COUNT);
}

}  // namespace

void kernel_main() {
    using namespace bres_t2;

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t KT_C = get_compile_time_arg_val(2);
    constexpr uint32_t NT_Z = get_compile_time_arg_val(3);
    constexpr uint32_t MB = get_compile_time_arg_val(4);
    constexpr bool TA = get_compile_time_arg_val(5);
    constexpr bool TB = get_compile_time_arg_val(6);
    constexpr uint32_t SBW = get_compile_time_arg_val(7);
    constexpr uint32_t B_CHUNK = get_compile_time_arg_val(8);
    constexpr uint32_t NCORES = get_compile_time_arg_val(9);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(10);
    constexpr bool PERSIST_W = get_compile_time_arg_val(11);
    constexpr bool P2_STEAL = get_compile_time_arg_val(12);

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t count_ch = get_arg_val<uint32_t>(2);
    const uint32_t num_p2_blocks = get_arg_val<uint32_t>(4);

    using PL = PoolLayout<ST, KT_C, NT_Z, MB, TA, PERSIST_W>;
#ifdef BRES_T2_OG4
    constexpr uint32_t OG = ST >= 4 ? 4 : ST;
    constexpr uint32_t OG_REM = ST >= 4 ? (ST % 4) : 0;
    constexpr uint32_t N_MAIN = ST - OG_REM;
#else
    constexpr uint32_t OG = ST % 4 == 0 ? 4 : (ST % 2 == 0 ? 2 : 1);
    constexpr uint32_t OG_REM = 0;
    constexpr uint32_t N_MAIN = ST;
#endif
    constexpr uint32_t SP_TILES = ST * ST;
    constexpr uint32_t BLK = MB * NT_Z;
    constexpr uint32_t RT = 4;
    constexpr uint32_t G = BRES_T2_Z8_FP32 ? 2 : 4;
    static_assert(BLK % G == 0, "epilogue block must divide by G");

    uint32_t pool_base = 0;
    UNPACK((pool_base = get_local_cb_interface(CB_POOL).fifo_rd_ptr << 4));
    PACK((pool_base = get_local_cb_interface(CB_POOL).fifo_wr_ptr << 4));
    auto rebind_u = [&](uint32_t id, uint32_t off, uint32_t sz, uint32_t pg) {
        UNPACK((rebind_cb(id, pool_base + off, sz, pg)));
    };
    auto rebind_p = [&](uint32_t id, uint32_t off, uint32_t sz, uint32_t pg) {
        PACK((rebind_cb(id, pool_base + off, sz, pg)));
    };
    auto rebind_up = [&](uint32_t id, uint32_t off, uint32_t sz, uint32_t pg) {
        UNPACK((rebind_cb(id, pool_base + off, sz, pg)));
        PACK((rebind_cb(id, pool_base + off, sz, pg)));
    };
    cb_wait_front(CB_SCALER, 1);
    cb_wait_front(CB_EPS, 1);
    if constexpr (PERSIST_W) {
        cb_wait_front(CB_W, KT_C * NT_Z);
    }

    for (uint32_t c0 = 0; c0 < B; c0 += B_CHUNK) {
        const uint32_t cur_b = (B - c0 < B_CHUNK) ? (B - c0) : B_CHUNK;
        const uint32_t total_sp = cur_b * SP_TILES;
        const uint32_t cur_owned = (core_id < total_sp) ? ((total_sp - 1 - core_id) / NCORES + 1) : 0;

        // Phase 1: bmm_res channel-parallel matmul.
        if (count_ch > 0) {
            rebind_u(CB_P1_B, PL::p1_b_off, PL::p1_b_sz, BFP8_TILE_BYTES);
            rebind_up(CB_P1_A, PL::p1_a_off, PL::p1_a_sz,
                      TA ? BF16_TILE_BYTES : BFP8_TILE_BYTES);
            if constexpr (TA) {
                rebind_u(CB_P1_A_RAW, PL::p1_araw_off, PL::p1_araw_sz, BFP8_TILE_BYTES);
            }
            rebind_p(CB_P1_OUT, PL::p1_out_off, PL::p1_out_sz, BFP8_TILE_BYTES);

            mm_block_init(CB_P1_A, CB_P1_B, CB_P1_OUT, TB, OG, 1, ST);
            MATH((llk_math_matmul_init<P1_FID, MM_THROTTLE>(CB_P1_A, CB_P1_B, TB, OG, 1)));
#ifdef ARCH_BLACKHOLE
            MATH((throttled_mop_status = 0));
#endif
            bool need_og_reinit = false;
            for (uint32_t db = 0; db < cur_b; ++db) {
                for (uint32_t ci = 0; ci < count_ch; ++ci) {
                    cb_wait_front(CB_P1_B, SP_TILES);
                    for (uint32_t r = 0; r < ST; ++r) {
                        if constexpr (TA) {
                            reconfig_data_format_srca(CB_P1_A_RAW);
                            transpose_wh_init_short(CB_P1_A_RAW);
                            pack_reconfig_data_format(CB_P1_A);
                            cb_wait_front(CB_P1_A_RAW, ST);
                            cb_reserve_back(CB_P1_A, ST);
                            for (uint32_t k0 = 0; k0 < ST; k0 += RT) {
                                const uint32_t nb = ST - k0 < RT ? ST - k0 : RT;
                                tile_regs_acquire();
                                for (uint32_t i = 0; i < nb; ++i) transpose_wh_tile(CB_P1_A_RAW, k0 + i, i);
                                tile_regs_commit();
                                tile_regs_wait();
                                for (uint32_t i = 0; i < nb; ++i) pack_tile(i, CB_P1_A);
                                tile_regs_release();
                            }
                            cb_pop_front(CB_P1_A_RAW, ST);
                            cb_push_back(CB_P1_A, ST);
                            mm_block_init_short(CB_P1_A, CB_P1_B, TB, OG, 1, ST);
                            MATH((llk_math_matmul_init<P1_FID, MM_THROTTLE>(CB_P1_A, CB_P1_B, TB, OG, 1)));
#ifdef ARCH_BLACKHOLE
                            MATH((throttled_mop_status = 0));
#endif
                            need_og_reinit = false;
                            pack_reconfig_data_format(CB_P1_OUT);
                        } else if constexpr (OG_REM > 0) {
                            if (need_og_reinit) {
                                mm_block_init_short(CB_P1_A, CB_P1_B, TB, OG, 1, ST);
                                MATH((llk_math_matmul_init<P1_FID, MM_THROTTLE>(CB_P1_A, CB_P1_B, TB, OG, 1)));
#ifdef ARCH_BLACKHOLE
                                MATH((throttled_mop_status = 0));
#endif
                                need_og_reinit = false;
                            }
                        }
                        cb_wait_front(CB_P1_A, ST);
                        cb_reserve_back(CB_P1_OUT, ST);
                        for (uint32_t n0 = 0; n0 < N_MAIN; n0 += OG) {
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < ST; ++k) {
                                state_configure(CB_P1_B, CB_P1_A, __builtin_LINE());
                                UNPACK((llk_unpack_AB_matmul(CB_P1_A, CB_P1_B, k, k * ST + n0, OG, 1, ST)));
                                MATH((p1_block_math<P1_FID, TB>(CB_P1_A, CB_P1_B, 0, OG, 1)));
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < OG; ++i) pack_tile(i, CB_P1_OUT);
                            tile_regs_release();
                        }
                        if constexpr (OG_REM > 0) {
                            mm_block_init_short(CB_P1_A, CB_P1_B, TB, OG_REM, 1, ST);
                            MATH((llk_math_matmul_init<P1_FID, MM_THROTTLE>(CB_P1_A, CB_P1_B, TB, OG_REM, 1)));
#ifdef ARCH_BLACKHOLE
                            MATH((throttled_mop_status = 0));
#endif
                            tile_regs_acquire();
                            for (uint32_t k = 0; k < ST; ++k) {
                                state_configure(CB_P1_B, CB_P1_A, __builtin_LINE());
                                UNPACK((llk_unpack_AB_matmul(CB_P1_A, CB_P1_B, k, k * ST + N_MAIN, OG_REM, 1, ST)));
                                MATH((p1_block_math<P1_FID, TB>(CB_P1_A, CB_P1_B, 0, OG_REM, 1)));
                            }
                            tile_regs_commit();
                            tile_regs_wait();
                            for (uint32_t i = 0; i < OG_REM; ++i) pack_tile(i, CB_P1_OUT);
                            tile_regs_release();
                            need_og_reinit = true;
                        }
                        cb_pop_front(CB_P1_A, ST);
                        cb_push_back(CB_P1_OUT, ST);
                    }
                    cb_pop_front(CB_P1_B, SP_TILES);
                }
            }
        }

        // Wait for reader to confirm all remote scatters into CB_XBUF completed.
        cb_wait_front(CB_SYNC_P1, 1);
        cb_pop_front(CB_SYNC_P1, 1);

        // Retile owned slots in CB_XBUF using CB_POOL before Phase 2 Wp overwrites CB_POOL.
        if (cur_owned > 0) {
            rebind_up(CB_RM, PL::rt_rm_off, PL::rt_rm_sz, BF16_TILE_BYTES);
            rebind_up(CB_TZ, PL::rt_tz_off, PL::rt_tz_sz, BF16_TILE_BYTES);
            rebind_up(CB_RETILE_X, PL::rt_x_off, PL::rt_x_sz, BFP8_TILE_BYTES);
            for (uint32_t s = 0; s < cur_owned; ++s) {
                retile_slot_in_place<KT_C, PERSIST_W>(s);
            }
        }

        // Notify reader that CB_POOL is free for Phase 2 Wp/g/z.
        cb_reserve_back(CB_SYNC_RT, 1);
        cb_push_back(CB_SYNC_RT, 1);

        if constexpr (P2_STEAL) {
            // Wait for reader to finish all-core retile barrier and pull stolen Mb-row blocks into CB_XBUF[1].
            cb_wait_front(CB_SYNC_P1, 1);
            cb_pop_front(CB_SYNC_P1, 1);
        }

        // Rebind Phase 2 CBs inside CB_POOL (CB_XC aliases CB_P during LayerNorm).
        if constexpr (!PERSIST_W) {
            rebind_u(CB_W, PL::p2_w_off, PL::p2_w_sz, BF16_TILE_BYTES);
        }
        rebind_up(CB_P, PL::p2_p_off, PL::p2_p_sz, BF16_TILE_BYTES);
        rebind_up(CB_XC, PL::p2_p_off, MB * KT_C * FP32_TILE_BYTES, FP32_TILE_BYTES);
        rebind_p(CB_OUT, PL::p2_out_off, PL::p2_out_sz, BFP8_TILE_BYTES);
        rebind_u(CB_G, PL::p2_g_off, PL::p2_g_sz, BFP8_TILE_BYTES);
        rebind_u(CB_Z, PL::p2_z_off, PL::p2_z_sz, BFP8_TILE_BYTES);
        rebind_up(CB_LN, PL::p2_ln_off, PL::p2_ln_sz, BF16_TILE_BYTES);

        // Phase 2: t2pk (centered fp32 LN + linear_z + sigmoid(g) + resid_add).
        if constexpr (!PERSIST_W) {
            cb_wait_front(CB_W, KT_C * NT_Z);
        }
        for (uint32_t bi = 0; bi < num_p2_blocks; ++bi) {
            const uint32_t row0 = get_arg_val<uint32_t>(5 + bi * 4 + 2);
            const uint32_t raw_slot = get_arg_val<uint32_t>(5 + bi * 4 + 3);
            const uint32_t db = (raw_slot >> 8) & 0xffu;
            if (db >= cur_b) continue;
            const uint32_t slot = raw_slot & 0xffu;
            const uint32_t dst_row0_p1 = (raw_slot >> 16) & 0xffu;
            const uint32_t ln_row0 = dst_row0_p1 ? (dst_row0_p1 - 1u) : row0;
            const uint32_t x_tile_off = slot * (KT_C * TILE) + ln_row0 * KT_C;

            // LayerNorm (no_gb, centered fp32 in CB_XC) -> CB_LN (bf16), using FPU acc_to_dest
            // (matching trimul_tail_res/compute_ln.cpp T2_LN_FUSED & 1) batched across MB rows.
            // 1. mean[0..MB-1] -> CB_MEAN: FPU sum of KT_C tiles into MB tiles, then 1 reduce/row.
            if constexpr (KT_C >= 2 && (KT_C % 2 == 0)) {
                reconfig_data_format(CB_XBUF, CB_XBUF);
                pack_reconfig_data_format(CB_TMP);
                cb_reserve_back(CB_TMP, MB);
                for (uint32_t m0 = 0; m0 < MB; m0 += 4) {
                    const uint32_t nm = MB - m0 < 4 ? MB - m0 : 4;
                    tile_regs_acquire();
                    add_tiles_init(CB_XBUF, CB_XBUF, false);
                    for (uint32_t j = 0; j < nm; ++j) {
                        const uint32_t row_x = x_tile_off + (m0 + j) * KT_C;
                        add_tiles(CB_XBUF, CB_XBUF, row_x + 0, row_x + 1, j);
                    }
                    if constexpr (KT_C >= 4) {
                        add_tiles_init(CB_XBUF, CB_XBUF, true);
                        for (uint32_t j = 0; j < nm; ++j) {
                            const uint32_t row_x = x_tile_off + (m0 + j) * KT_C;
                            for (uint32_t k = 2; k < KT_C; k += 2) {
                                add_tiles(CB_XBUF, CB_XBUF, row_x + k, row_x + k + 1, j);
                            }
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < nm; ++j) pack_tile(j, CB_TMP);
                    tile_regs_release();
                }
                cb_push_back(CB_TMP, MB);

                cb_wait_front(CB_TMP, MB);
                reconfig_data_format(CB_TMP, CB_SCALER);
                pack_reconfig_data_format(CB_MEAN);
                cb_reserve_back(CB_MEAN, MB);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(CB_TMP, CB_SCALER, CB_MEAN);
                MATH((llk_math_reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, true>()));
                for (uint32_t m0 = 0; m0 < MB; m0 += 4) {
                    const uint32_t nm = MB - m0 < 4 ? MB - m0 : 4;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < nm; ++j) {
                        MATH((llk_math_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, false, true>(
                            CB_TMP, CB_SCALER, j)));
                        UNPACK((llk_unpack_AB_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_TMP, CB_SCALER, m0 + j, 0)));
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < nm; ++j) pack_tile(j, CB_MEAN);
                    tile_regs_release();
                }
                reduce_uninit<true>();
                cb_push_back(CB_MEAN, MB);
                cb_pop_front(CB_TMP, MB);
            } else {
                reconfig_data_format(CB_XBUF, CB_SCALER);
                pack_reconfig_data_format(CB_MEAN);
                cb_reserve_back(CB_MEAN, MB);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(CB_XBUF, CB_SCALER, CB_MEAN);
                MATH((llk_math_reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, true>()));
                for (uint32_t m0 = 0; m0 < MB; m0 += 4) {
                    const uint32_t nm = MB - m0 < 4 ? MB - m0 : 4;
                    tile_regs_acquire();
                    for (uint32_t j = 0; j < nm; ++j) {
                        const uint32_t row_x = x_tile_off + (m0 + j) * KT_C;
                        for (uint32_t k = 0; k < KT_C; ++k) {
                            MATH((llk_math_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, false, true>(
                                CB_XBUF, CB_SCALER, j)));
                            UNPACK((llk_unpack_AB_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_XBUF, CB_SCALER, row_x + k, 0)));
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t j = 0; j < nm; ++j) pack_tile(j, CB_MEAN);
                    tile_regs_release();
                }
                reduce_uninit<true>();
                cb_push_back(CB_MEAN, MB);
            }

            // 2. xc[mi, k] = x[mi, k] - mean[mi] -> CB_XC (fp32, aliased onto CB_P)
            cb_wait_front(CB_MEAN, MB);
            reconfig_data_format(CB_XBUF, CB_MEAN);
            pack_reconfig_data_format(CB_XC);
            cb_reserve_back(CB_XC, MB * KT_C);
            sub_bcast_cols_init_short(CB_XBUF, CB_MEAN);
            for (uint32_t mi = 0; mi < MB; ++mi) {
                const uint32_t row_x = x_tile_off + mi * KT_C;
                for (uint32_t k0 = 0; k0 < KT_C; k0 += RT) {
                    const uint32_t nb = KT_C - k0 < RT ? KT_C - k0 : RT;
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nb; ++i) {
                        sub_tiles_bcast_cols(CB_XBUF, CB_MEAN, row_x + k0 + i, mi, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < nb; ++i) pack_tile(i, CB_XC);
                    tile_regs_release();
                }
            }
            cb_pop_front(CB_MEAN, MB);
            cb_push_back(CB_XC, MB * KT_C);

            // 3+4. var + rstd: FPU acc_to_dest sum of xc^2 into MB tiles, then 1 reduce + eps + rsqrt.
            cb_wait_front(CB_XC, MB * KT_C);
            reconfig_data_format(CB_XC, CB_XC);
            pack_reconfig_data_format(CB_TMP);
            cb_reserve_back(CB_TMP, MB);
            for (uint32_t m0 = 0; m0 < MB; m0 += 4) {
                const uint32_t nm = MB - m0 < 4 ? MB - m0 : 4;
                tile_regs_acquire();
                mul_tiles_init(CB_XC, CB_XC);
                MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(CB_XC, CB_XC, false)));
                for (uint32_t j = 0; j < nm; ++j) {
                    const uint32_t idx = (m0 + j) * KT_C;
                    MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(
                        CB_XC, CB_XC, j, true)));
                    UNPACK((llk_unpack_AB<BroadcastType::NONE>(CB_XC, CB_XC, idx, idx)));
                }
                if constexpr (KT_C > 1) {
                    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, BroadcastType::NONE, MathFidelity::HiFi4>(CB_XC, CB_XC, true)));
                    for (uint32_t j = 0; j < nm; ++j) {
                        const uint32_t base = (m0 + j) * KT_C;
                        for (uint32_t i = 1; i < KT_C; ++i) {
                            MATH((llk_math_eltwise_binary<ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MathFidelity::HiFi4, EltwiseBinaryReuseDestType::NONE>(
                                CB_XC, CB_XC, j, true)));
                            UNPACK((llk_unpack_AB<BroadcastType::NONE>(CB_XC, CB_XC, base + i, base + i)));
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nm; ++j) pack_tile(j, CB_TMP);
                tile_regs_release();
            }
            cb_push_back(CB_TMP, MB);

            cb_wait_front(CB_TMP, MB);
            reconfig_data_format(CB_TMP, CB_SCALER);
            pack_reconfig_data_format(CB_MEAN);
            cb_reserve_back(CB_MEAN, MB);
            for (uint32_t m0 = 0; m0 < MB; m0 += 4) {
                const uint32_t nm = MB - m0 < 4 ? MB - m0 : 4;
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(CB_TMP, CB_SCALER, CB_MEAN);
                MATH((llk_math_reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, true>()));
                tile_regs_acquire();
                for (uint32_t j = 0; j < nm; ++j) {
                    MATH((llk_math_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, DST_ACCUM_MODE, MathFidelity::HiFi4, false, true>(
                        CB_TMP, CB_SCALER, j)));
                    UNPACK((llk_unpack_AB_reduce<PoolType::SUM, ReduceDim::REDUCE_ROW>(CB_TMP, CB_SCALER, m0 + j, 0)));
                }
                reduce_uninit<true>();
                binop_with_scalar_tile_init();
                for (uint32_t j = 0; j < nm; ++j) add_unary_tile(j, EPS_BITS);
                rsqrt_tile_init();
                for (uint32_t j = 0; j < nm; ++j) rsqrt_tile(j);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t j = 0; j < nm; ++j) pack_tile(j, CB_MEAN);
                tile_regs_release();
            }
            cb_push_back(CB_MEAN, MB);
            cb_pop_front(CB_TMP, MB);
            cb_wait_front(CB_MEAN, MB);

            // 5. LN(x)[mi, k] = xc[mi, k] * rstd[mi] -> CB_LN (bf16)
            cb_reserve_back(CB_LN, MB * KT_C);
            reconfig_data_format(CB_XC, CB_MEAN);
            pack_reconfig_data_format(CB_LN);
            mul_bcast_cols_init_short(CB_XC, CB_MEAN);
            for (uint32_t mi = 0; mi < MB; ++mi) {
                const uint32_t xc_row = mi * KT_C;
                for (uint32_t k0 = 0; k0 < KT_C; k0 += RT) {
                    const uint32_t nb = KT_C - k0 < RT ? KT_C - k0 : RT;
                    tile_regs_acquire();
                    for (uint32_t i = 0; i < nb; ++i) {
                        mul_tiles_bcast_cols(CB_XC, CB_MEAN, xc_row + k0 + i, mi, i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < nb; ++i) pack_tile(i, CB_LN);
                    tile_regs_release();
                }
            }
            cb_pop_front(CB_XC, MB * KT_C);
            cb_pop_front(CB_MEAN, MB);
            cb_push_back(CB_LN, MB * KT_C);

            // p = LN(x) @ Wp -> CB_P (bf16)
            // Full mm_block_init once per batch (bi == 0); _short thereafter.
            cb_wait_front(CB_LN, MB * KT_C);
            cb_reserve_back(CB_P, BLK);
            reconfig_data_format(CB_LN, CB_W);
            pack_reconfig_data_format(CB_P);
            if (bi == 0) {
                mm_block_init(CB_LN, CB_W, CB_P, false, SBW, 1, KT_C);
                MATH((llk_math_matmul_init<P2_FID, MM_THROTTLE>(CB_LN, CB_W, 0, SBW, 1)));
#ifdef ARCH_BLACKHOLE
                MATH((throttled_mop_status = 0));
#endif
            } else {
                mm_fid::block_init_short<P2_FID>(CB_LN, CB_W, SBW, 1, KT_C);
            }
            for (uint32_t mi = 0; mi < MB; ++mi) {
                for (uint32_t n0 = 0; n0 < NT_Z; n0 += SBW) {
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KT_C; ++k) {
                        mm_fid::block<P2_FID>(CB_LN, CB_W, mi * KT_C + k, k * NT_Z + n0, 0, SBW, 1, KT_C);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, CB_P, mi * NT_Z + n0 + i);
                    tile_regs_release();
                }
            }
            cb_pop_front(CB_LN, MB * KT_C);
            cb_push_back(CB_P, BLK);

            // out = z + p * sigmoid(g) -> CB_OUT (bfp8).
            // Use SFPLUTFP32 6-entry TABLE1 piecewise-linear sigmoid (~172 SFPU cycles/tile)
            // instead of llk_math_eltwise_unary_sfpu_sigmoid<false, false> (3.85 ms on 128x128).
            // Under BRES_T2_Z8_FP32=1 (default, matching trimul_tail_res 6cda89d95a), add z in fp32
            // SFPU (add_binary_tile, G=2) to eliminate the FPU DEST_TO_SRCA outward residual bias.
            cb_wait_front(CB_P, BLK);
            cb_wait_front(CB_G, BLK);
            cb_wait_front(CB_Z, BLK);
            cb_reserve_back(CB_OUT, BLK);
            pack_reconfig_data_format(CB_OUT);
#if !BRES_T2_Z8_FP32
            sigmoid_lut2_init();
#endif
            for (uint32_t t0 = 0; t0 < BLK; t0 += G) {
                tile_regs_acquire();
#if BRES_T2_Z8_FP32
                sigmoid_tile_init();  // add_binary_tile_init() below reprograms SFPU
                sigmoid_lut2_init();
#endif
                reconfig_data_format_srca(CB_G);
                copy_tile_to_dst_init_short(CB_G);
                for (uint32_t i = 0; i < G; ++i) copy_tile(CB_G, t0 + i, i);
                for (uint32_t i = 0; i < G; ++i) {
                    sigmoid_lut2_tile_noinit(i);
                }
                reconfig_data_format_srca(CB_P);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_P);
                for (uint32_t i = 0; i < G; ++i) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(CB_P, t0 + i, i);
                }
#if BRES_T2_Z8_FP32
                reconfig_data_format_srca(CB_Z);
                copy_tile_to_dst_init_short(CB_Z);
                for (uint32_t i = 0; i < G; ++i) copy_tile(CB_Z, t0 + i, G + i);
#if defined(ARCH_WORMHOLE)
                // tt-metal#36411: llk_unpack_A_init leaves RISCV_DEBUG_REG_DBG_FEATURE_DISABLE bit 11 set on TRISC0.
                UNPACK(tensix_sync());
                UNPACK(reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0));
#endif
                add_binary_tile_init();
                for (uint32_t i = 0; i < G; ++i) add_binary_tile(i, G + i, i);
#else
                reconfig_data_format_srcb(CB_Z);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_Z);
                for (uint32_t i = 0; i < G; ++i) {
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_Z, t0 + i, i);
                }
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < G; ++i) pack_tile(i, CB_OUT);
                tile_regs_release();
            }
            cb_pop_front(CB_P, BLK);
            cb_pop_front(CB_G, BLK);
            cb_pop_front(CB_Z, BLK);
            cb_push_back(CB_OUT, BLK);
        }
        if constexpr (!PERSIST_W) {
            cb_pop_front(CB_W, KT_C * NT_Z);
        }
        // Notify reader that Phase 2 is done so next chunk may safely reuse CB_POOL.
        cb_reserve_back(CB_SYNC_RT, 1);
        cb_push_back(CB_SYNC_RT, 1);
    }
}
