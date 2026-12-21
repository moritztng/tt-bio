// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res balanced-NOC split-B compute: identical fp32 k=0..KT-1 accumulation order to compute.cpp,
// reading columns [0, NB0) from cb_b0 (c_1, loaded by reader/NOC 0) and [NB0, NT) from cb_b1 (c_3,
// loaded by writer/NOC 1).
// Optional defines (all off by default):
//   BRES_BS_TA_ROWS=<TR>  hoist TA transpose_wh across TR rows per init/reconfig (cb_a holds TR*KT tiles)
//   BRES_BS_M2N2          2x2 output subblock (ct_dim=2, rt_dim=2, same 4 fp32 dest regs, -20% L1->src unpacks)
//   BRES_BS_DEFER_BWAIT   wait for cb_b0/cb_b1 after the first TA transpose chunk so transpose overlaps b reads
#include <cstdint>

#include "api/compute/matmul.h"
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
    constexpr uint32_t NB0 = get_compile_time_arg_val(5);
    constexpr bool SAME_AB = get_compile_time_arg_val(6);
    constexpr uint32_t NB1 = NT - NB0;
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
#ifdef BRES_BS_M2N2
    constexpr uint32_t CT = 2, RT = 2;
#else
    constexpr uint32_t CT = 4, RT = 1;
#endif
#if defined(BRES_BS_TA_ROWS) && BRES_BS_TA_ROWS > 1
    constexpr uint32_t TR = BRES_BS_TA_ROWS;
#elif defined(BRES_BS_M2N2)
    constexpr uint32_t TR = 2;
#else
    constexpr uint32_t TR = 1;
#endif
    constexpr uint32_t cb_a = 0, cb_b0 = 1, cb_a_raw = 2, cb_b1 = 3, cb_out = 16;
    if (count == 0 && tail_rc == 0) {
        return;
    }
    constexpr uint32_t cb_init_b = NB0 > 0 ? cb_b0 : cb_b1;
    mm_block_init(cb_a, cb_init_b, cb_out, TB, CT, RT, KT);
#ifdef BRES_BS_TAIL_MN
    uint32_t cur_ct = CT, cur_rt = RT;
#endif
    auto wait_b = [&]() {
        if constexpr (NB0 > 0) {
            cb_wait_front(cb_b0, KT * NB0);
        }
        if constexpr (NB1 > 0) {
            cb_wait_front(cb_b1, KT * NB1);
        }
    };
    auto run_unit = [&](uint32_t rc) {
#ifndef BRES_BS_DEFER_BWAIT
        wait_b();
#else
        bool waited_b = false;
#endif
        for (uint32_t r0 = 0; r0 < rc; r0 += TR) {
            const uint32_t tr = (rc - r0 < TR) ? (rc - r0) : TR;
            if constexpr (TA) {
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_init_b, cb_a_raw);
                }
                transpose_wh_init_short(cb_a_raw);
                PACK((pack_reconfig_data_format(cb_a)));
                for (uint32_t ri = 0; ri < tr; ++ri) {
                    for (uint32_t k = 0; k < KT; k += 4) {
                        const uint32_t nb = KT - k < 4 ? KT - k : 4;
                        cb_wait_front(cb_a_raw, nb);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < nb; ++i) {
                            transpose_wh_tile(cb_a_raw, i, i);
                        }
                        tile_regs_commit();
                        cb_pop_front(cb_a_raw, nb);
                        cb_reserve_back(cb_a, nb);
                        tile_regs_wait();
                        for (uint32_t i = 0; i < nb; ++i) {
                            pack_tile(i, cb_a);
                        }
                        tile_regs_release();
                        cb_push_back(cb_a, nb);
                    }
                }
                if constexpr (!SAME_AB) {
                    reconfig_data_format_srca(cb_a_raw, cb_init_b);
                }
                mm_block_init_short(cb_a, cb_init_b, TB, CT, RT, KT);
#ifdef BRES_BS_TAIL_MN
                cur_ct = CT;
                cur_rt = RT;
#endif
                PACK((pack_reconfig_data_format(cb_out)));
            }
#ifdef BRES_BS_DEFER_BWAIT
            if (!waited_b) {
                wait_b();
                waited_b = true;
            }
#endif
            cb_wait_front(cb_a, tr * KT);
            for (uint32_t dr = 0; dr < tr; dr += RT) {
                const uint32_t a_off = dr * KT;
#ifdef BRES_BS_TAIL_MN
                const uint32_t rt = (tr - dr < RT) ? (tr - dr) : RT;
                for (uint32_t n = 0; n < NB0; n += CT) {
                    const uint32_t ct = (NB0 - n < CT) ? (NB0 - n) : CT;
                    if (cur_ct != ct || cur_rt != rt) {
                        mm_block_init_short(cb_a, cb_init_b, TB, ct, rt, KT);
                        cur_ct = ct;
                        cur_rt = rt;
                    }
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b0, a_off + k, k * NB0 + n, 0, TB, ct, rt, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, ct * rt);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, ct * rt);
                    tile_regs_release();
                    cb_push_back(cb_out, ct * rt);
                }
                for (uint32_t lo = 0; lo < NB1; lo += CT) {
                    const uint32_t ct = (NB1 - lo < CT) ? (NB1 - lo) : CT;
                    if (cur_ct != ct || cur_rt != rt) {
                        mm_block_init_short(cb_a, cb_init_b, TB, ct, rt, KT);
                        cur_ct = ct;
                        cur_rt = rt;
                    }
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b1, a_off + k, k * NB1 + lo, 0, TB, ct, rt, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, ct * rt);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, ct * rt);
                    tile_regs_release();
                    cb_push_back(cb_out, ct * rt);
                }
#else
                for (uint32_t n = 0; n < NB0; n += CT) {
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b0, a_off + k, k * NB0 + n, 0, TB, CT, RT, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, CT * RT);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, CT * RT);
                    tile_regs_release();
                    cb_push_back(cb_out, CT * RT);
                }
                for (uint32_t lo = 0; lo < NB1; lo += CT) {
                    tile_regs_acquire();
#ifndef BRES_NO_MM
                    for (uint32_t k = 0; k < KT; ++k) {
                        matmul_block(cb_a, cb_b1, a_off + k, k * NB1 + lo, 0, TB, CT, RT, KT);
                    }
#endif
                    tile_regs_commit();
                    cb_reserve_back(cb_out, CT * RT);
                    tile_regs_wait();
                    pack_tile_block(0, cb_out, CT * RT);
                    tile_regs_release();
                    cb_push_back(cb_out, CT * RT);
                }
#endif
            }
            cb_pop_front(cb_a, tr * KT);
            if constexpr (TA && TR > 1) {
                if (tr < TR) {
                    const uint32_t pad = (TR - tr) * KT;
                    cb_reserve_back(cb_a, pad);
                    cb_push_back(cb_a, pad);
                    cb_wait_front(cb_a, pad);
                    cb_pop_front(cb_a, pad);
                }
            }
        }
#if defined(BRES_BS_TR_PAD)
        if constexpr (!TA && TR > 1) {
            const uint32_t rem_r = rc % TR;
            if (rem_r != 0) {
                const uint32_t pad = (TR - rem_r) * KT;
                cb_wait_front(cb_a, pad);
                cb_pop_front(cb_a, pad);
            }
        }
#endif
        if constexpr (NB0 > 0) {
            cb_pop_front(cb_b0, KT * NB0);
        }
        if constexpr (NB1 > 0) {
            cb_pop_front(cb_b1, KT * NB1);
        }
    };
    for (uint32_t ch = 0; ch < count; ++ch) {
        run_unit(MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_rc);
    }
}
