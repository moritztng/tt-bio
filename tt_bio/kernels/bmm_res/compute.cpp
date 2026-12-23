// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res compute (tt_bio/bmm_res.py): per channel, a[c] @ b[c] one 32-row tile at a time against the resident
// b[c] (c_1), pair_linear's loop: OG output tiles (one fp32 dest half) at a time, each the sum over the KT K tiles
// in dest, packed to c_16. The whole of K in one dest pass, so the accumulation order is the one in0_block_w = KT
// gives ttnn.matmul.
// TA: each row tile of a arrives untransposed in c_2 (a's format) and is transposed into c_0 (bf16, which holds a
// bf16 or bfp8 value exactly) through dest before its matmuls, ttnn's in0 transpose. srcA carries b for the matmul and
// a for the transpose, so its format is switched both ways. TB: the matmul unpacker transposes each b tile.
#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);
    // A split call's raw a arrives in fixed SLOT-tile slots (the reader's AG), the last one of a row part full: a
    // ring of A_DEPTH slots stays aligned only if every push and pop is a whole slot. 0 = unsplit (one push per row).
    constexpr uint32_t SLOT = get_compile_time_arg_val(5);
    constexpr uint32_t BG = get_compile_time_arg_val(6);  // B8: b arrives bf16 in c_3, BG tiles at a time
    constexpr bool SAME_AB = get_compile_time_arg_val(7);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
#ifdef BRES_OG_REM
    // Split widths like 5 (4+1), 6 (4+2), 9 (4+4+1), 10 (4+4+2), and 3 (3) avoid falling back to OG=1/2.
    // The trailing partial group is still reserved/pushed in OG-tile slots so cb_out never wraps mid-slot.
    constexpr uint32_t OG = NT >= 4 ? 4 : NT;
    constexpr uint32_t OG_REM = NT >= 4 ? (NT % 4) : 0;
    constexpr uint32_t N_MAIN = NT - OG_REM;
#else
    constexpr uint32_t OG = NT % 4 == 0 ? 4 : (NT % 2 == 0 ? 2 : 1);
    constexpr uint32_t OG_REM = 0;
    constexpr uint32_t N_MAIN = NT;
#endif
    constexpr uint32_t cb_a = 0, cb_b = 1, cb_a_raw = 2, cb_b_raw = 3, cb_out = 16;
    if (count == 0 && tail_rc == 0) {
        return;
    }
    mm_block_init(cb_a, cb_b, cb_out, TB, OG, 1, KT);
    bool need_og_reinit = false;
    auto run_unit = [&](uint32_t rc) {
        if constexpr (BG > 0) {
            // B8: repack b[c] into the resident c_1 as bfp8 through dest, in arrival order.
            reconfig_data_format_srca(cb_b, cb_b_raw);
            copy_tile_to_dst_init_short(cb_b_raw);
            PACK((pack_reconfig_data_format(cb_b)));
            cb_reserve_back(cb_b, KT * NT);
            for (uint32_t i = 0; i < KT * NT; i += BG) {
                cb_wait_front(cb_b_raw, BG);
                tile_regs_acquire();
                for (uint32_t j = 0; j < BG; ++j) {
                    copy_tile(cb_b_raw, j, j);
                }
                tile_regs_commit();
                cb_pop_front(cb_b_raw, BG);
                tile_regs_wait();
                for (uint32_t j = 0; j < BG; ++j) {
                    pack_tile(j, cb_b);
                }
                tile_regs_release();
            }
            cb_push_back(cb_b, KT * NT);
            reconfig_data_format_srca(cb_b_raw, cb_b);
            mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
            need_og_reinit = false;
            PACK((pack_reconfig_data_format(cb_out)));
        }
        cb_wait_front(cb_b, KT * NT);
#if defined(BRES_TA_RB) && (BRES_TA_RB > 1)
        if constexpr (TA) {
            for (uint32_t rb0 = 0; rb0 < rc; rb0 += BRES_TA_RB) {
                const uint32_t nr = rc - rb0 < BRES_TA_RB ? rc - rb0 : BRES_TA_RB;
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_b, cb_a_raw);
                }
                transpose_wh_init_short(cb_a_raw);
                PACK((pack_reconfig_data_format(cb_a)));
#ifdef BRES_TA_RINNER
                cb_wait_front(cb_a_raw, BRES_TA_RB * KT);
                for (uint32_t dr = 0; dr < nr; ++dr) {
                    for (uint32_t k = 0; k < KT; k += 4) {
                        const uint32_t nb = KT - k < 4 ? KT - k : 4;
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < nb; ++i) {
                            transpose_wh_tile(cb_a_raw, dr * KT + k + i, i);
                        }
                        tile_regs_commit();
                        cb_reserve_back(cb_a, nb);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < nb; ++i) {
                            pack_tile(i, cb_a);
                        }
                        tile_regs_release();
                        cb_push_back(cb_a, nb);
                    }
                }
                cb_pop_front(cb_a_raw, BRES_TA_RB * KT);
#else
                for (uint32_t dr = 0; dr < nr; ++dr) {
                    for (uint32_t k = 0; k < KT; k += 4) {
                        const uint32_t nb = KT - k < 4 ? KT - k : 4;
                        cb_wait_front(cb_a_raw, nb);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < nb; ++i) {
                            transpose_wh_tile(cb_a_raw, i, i);
                        }
                        tile_regs_commit();
                        cb_pop_front(cb_a_raw, SLOT ? SLOT : nb);
                        cb_reserve_back(cb_a, nb);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < nb; ++i) {
                            pack_tile(i, cb_a);
                        }
                        tile_regs_release();
                        cb_push_back(cb_a, nb);
                    }
                }
#endif
                if (nr < BRES_TA_RB) {
                    // Pad the trailing partial batch so cb_a resets rd_ptr/wr_ptr to 0 between channels;
                    // otherwise matmul_block's rd_ptr + dr*KT + k reads past cb_a into cb_b on channel >= 1.
                    const uint32_t pad = (BRES_TA_RB - nr) * KT;
                    cb_reserve_back(cb_a, pad);
                    cb_push_back(cb_a, pad);
                }
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_a_raw, cb_b);
                }
                mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
                need_og_reinit = false;
                PACK((pack_reconfig_data_format(cb_out)));
                cb_wait_front(cb_a, BRES_TA_RB * KT);
                for (uint32_t dr = 0; dr < nr; ++dr) {
                    if constexpr (OG_REM > 0) {
                        if (need_og_reinit) {
                            mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
                        }
                    }
                    for (uint32_t n = 0; n < N_MAIN; n += OG) {
                        tile_regs_acquire();
#ifndef BRES_NO_MM
                        for (uint32_t k = 0; k < KT; ++k) {
                            matmul_block(cb_a, cb_b, dr * KT + k, k * NT + n, 0, TB, OG, 1, KT);
                        }
#endif
                        tile_regs_commit();
                        cb_reserve_back(cb_out, OG);
                        tile_regs_wait();
                        pack_tile_block(0, cb_out, OG);
                        tile_regs_release();
                        cb_push_back(cb_out, OG);
                    }
                    if constexpr (OG_REM > 0) {
                        mm_block_init_short(cb_a, cb_b, TB, OG_REM, 1, KT);
                        tile_regs_acquire();
#ifndef BRES_NO_MM
                        for (uint32_t k = 0; k < KT; ++k) {
                            matmul_block(cb_a, cb_b, dr * KT + k, k * NT + N_MAIN, 0, TB, OG_REM, 1, KT);
                        }
#endif
                        tile_regs_commit();
                        cb_reserve_back(cb_out, OG);
                        tile_regs_wait();
                        pack_tile_block(0, cb_out, OG_REM);
                        tile_regs_release();
                        cb_push_back(cb_out, OG);
                        need_og_reinit = true;
                    }
                }
                cb_pop_front(cb_a, BRES_TA_RB * KT);
            }
        } else
#endif
        {
            for (uint32_t r = 0; r < rc; ++r) {
                if constexpr (TA) {
                    if constexpr (!SAME_AB) {
                        reconfig_data_format_srca(cb_b, cb_a_raw);
                    }
                    transpose_wh_init_short(cb_a_raw);
                    PACK((pack_reconfig_data_format(cb_a)));
                    for (uint32_t k = 0; k < KT; k += 4) {
                        const uint32_t nb = KT - k < 4 ? KT - k : 4;
                        cb_wait_front(cb_a_raw, nb);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < nb; ++i) {
                            transpose_wh_tile(cb_a_raw, i, i);
                        }
                        tile_regs_commit();
                        cb_pop_front(cb_a_raw, SLOT ? SLOT : nb);
                        cb_reserve_back(cb_a, nb);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < nb; ++i) {
                            pack_tile(i, cb_a);
                        }
                        tile_regs_release();
                        cb_push_back(cb_a, nb);
                    }
                    if constexpr (!SAME_AB) {
                        reconfig_data_format_srca(cb_a_raw, cb_b);
                    }
                    mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
                    need_og_reinit = false;
                    PACK((pack_reconfig_data_format(cb_out)));
                } else if constexpr (OG_REM > 0) {
                    if (need_og_reinit) {
                        mm_block_init_short(cb_a, cb_b, TB, OG, 1, KT);
                    }
                }
                cb_wait_front(cb_a, KT);
                for (uint32_t n = 0; n < N_MAIN; n += OG) {
                    tile_regs_acquire();
#ifndef BRES_NO_MM  // time attribution only (af2_trimul_bmm_sweep --abl)
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b, k, k * NT + n, 0, TB, OG, 1, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, OG);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, OG);
                    tile_regs_release();
                    cb_push_back(cb_out, OG);
                }
                if constexpr (OG_REM > 0) {
                    mm_block_init_short(cb_a, cb_b, TB, OG_REM, 1, KT);
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b, k, k * NT + N_MAIN, 0, TB, OG_REM, 1, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, OG);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, OG_REM);
                    tile_regs_release();
                    cb_push_back(cb_out, OG);
                    need_og_reinit = true;
                }
                cb_pop_front(cb_a, KT);
            }
        }
        cb_pop_front(cb_b, KT * NT);
    };
    for (uint32_t ch = 0; ch < count; ++ch) {
        run_unit(MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_rc);
    }
}
