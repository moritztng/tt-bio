// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_fused_chunked compute (tt_bio/opm_fused.py):
//   Stage 1: Chunked-S matmul with FP32 L1 accumulation (`pack_reconfig_l1_acc`) into cb_O_acc (IB * 32 FP32 tiles).
//   Stage 2: Convert cb_O_acc (FP32) -> cb_O (BF16, 32 tiles per token); Writer+Reader relayout cb_O -> cb_Y.
//   Stage 3: Chunked-K (or resident-W when KT <= KB) output projection Y @ W_o + bias (+ z_in) -> cb_out.
#include <cstdint>

#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr bool HAS_RESID = get_compile_time_arg_val(2);
    constexpr uint32_t SB = get_compile_time_arg_val(3);
    constexpr uint32_t KB = get_compile_time_arg_val(4);
    constexpr uint32_t IB = get_compile_time_arg_val(5);
    constexpr uint32_t I_TOK = get_compile_time_arg_val(6);
    constexpr uint32_t GY = get_compile_time_arg_val(7);
    constexpr uint32_t N_IGROUPS = get_compile_time_arg_val(8);
    constexpr bool W_RESIDENT = (KT <= KB);
    constexpr uint32_t SUB_KT = (W_RESIDENT ? (KT < 4 ? KT : 4) : (KB < 4 ? KB : 4));

    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    const uint32_t cy = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_a = tt::CBIndex::c_3;
    constexpr uint32_t cb_z = tt::CBIndex::c_4;
    constexpr uint32_t cb_O_acc = tt::CBIndex::c_5;   // Float32, IB * 32 tiles
    constexpr uint32_t cb_O = tt::CBIndex::c_24;      // BFloat16, 32 tiles
    constexpr uint32_t cb_Y = tt::CBIndex::c_25;      // BFloat16, 32 tiles (W_RESIDENT) or IB * 32 tiles
    constexpr uint32_t cb_out = tt::CBIndex::c_16;    // BFloat16

    if (n_items == 0) {
        return;
    }

    cb_wait_front(cb_bias, KT);
    if constexpr (W_RESIDENT) {
        cb_wait_front(cb_w, 32 * KT);
    }

    mm_init(cb_a, cb_b, cb_O_acc, 1);

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t item = item0 + it;
        const uint32_t ig = item % N_IGROUPS;
        const uint32_t i_start = ig * (GY * IB) + cy * IB;
        const uint32_t ib_cnt = (i_start < I_TOK) ? ((I_TOK - i_start < IB) ? (I_TOK - i_start) : IB) : 0;

        // Stage 1: Chunked-S accumulation into FP32 cb_O_acc.
        constexpr uint32_t B_SLOT = 32 * SB;
        constexpr uint32_t A_SLOT = IB * SB;
        constexpr uint32_t O_ACC_SLOT = IB * 32;
        if (ib_cnt > 0) {
            cb_reserve_back(cb_O_acc, O_ACC_SLOT);
            reconfig_data_format(cb_a, cb_b);
            pack_reconfig_data_format(cb_O_acc);
            mm_init_short(cb_a, cb_b, 1);
        }
        for (uint32_t s0 = 0; s0 < ST; s0 += SB) {
            const uint32_t cs = (s0 + SB <= ST) ? SB : (ST - s0);
            cb_wait_front(cb_b, B_SLOT);
            if (ib_cnt > 0) {
                cb_wait_front(cb_a, A_SLOT);
                pack_reconfig_l1_acc(s0 > 0 ? 1 : 0);
                for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                    const uint32_t a_row = ib * cs;
                    const uint32_t o_row = ib * 32;
                    for (uint32_t j0 = 0; j0 < 32; j0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t ds = 0; ds < cs; ++ds) {
                            for (uint32_t d = 0; d < 4; ++d) {
                                matmul_tiles(cb_a, cb_b, a_row + ds, (j0 + d) * cs + ds, d);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t d = 0; d < 4; ++d) {
                            pack_tile<true>(d, cb_O_acc, o_row + j0 + d);
                        }
                        tile_regs_release();
                    }
                }
                cb_pop_front(cb_a, A_SLOT);
            }
            cb_pop_front(cb_b, B_SLOT);
        }
        if (ib_cnt > 0) {
            pack_reconfig_l1_acc(0);
            cb_push_back(cb_O_acc, O_ACC_SLOT);
        }

        // Stage 2 & Stage 3
        if constexpr (W_RESIDENT) {
            if (ib_cnt > 0) {
                cb_wait_front(cb_O_acc, O_ACC_SLOT);
                for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                    // Convert token ib from FP32 cb_O_acc -> BF16 cb_O.
                    cb_reserve_back(cb_O, 32);
                    copy_tile_to_dst_init_short_with_dt(cb_a, cb_O_acc);
                    pack_reconfig_data_format(cb_O);
                    const uint32_t o_row = ib * 32;
                    for (uint32_t j0 = 0; j0 < 32; j0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t d = 0; d < 4; ++d) {
                            copy_tile(cb_O_acc, o_row + j0 + d, d);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile_block(0, cb_O, 4);
                        tile_regs_release();
                    }
                    cb_push_back(cb_O, 32);

                    // Stage 3 for token ib.
                    cb_wait_front(cb_Y, 32);
                    if constexpr (HAS_RESID) {
                        cb_wait_front(cb_z, KT);
                    }
                    cb_reserve_back(cb_out, KT);
                    reconfig_data_format(cb_Y, cb_w);
                    pack_reconfig_data_format(cb_out);
                    for (uint32_t k0 = 0; k0 < KT; k0 += SUB_KT) {
                        const uint32_t ck = (k0 + SUB_KT <= KT) ? SUB_KT : (KT - k0);
                        tile_regs_acquire();
                        if constexpr (HAS_RESID) {
                            add_tiles_init(cb_z, cb_bias);
                            for (uint32_t c = 0; c < ck; ++c) {
                                add_tiles(cb_z, cb_bias, k0 + c, k0 + c, c);
                            }
                        } else {
                            copy_tile_to_dst_init_short(cb_bias);
                            for (uint32_t c = 0; c < ck; ++c) {
                                copy_tile(cb_bias, k0 + c, c);
                            }
                        }
                        mm_init_short(cb_Y, cb_w, 0);
                        for (uint32_t m = 0; m < 32; ++m) {
                            const uint32_t w_base = m * KT + k0;
                            for (uint32_t c = 0; c < ck; ++c) {
                                matmul_tiles(cb_Y, cb_w, m, w_base + c, c);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile_block(0, cb_out, ck);
                        tile_regs_release();
                    }
                    cb_pop_front(cb_Y, 32);
                    if constexpr (HAS_RESID) {
                        cb_pop_front(cb_z, KT);
                    }
                    cb_push_back(cb_out, KT);
                }
                cb_pop_front(cb_O_acc, O_ACC_SLOT);
            }
        } else {
            // Convert all ib_cnt tokens FP32 cb_O_acc -> BF16 cb_O -> (Writer+Reader) -> cb_Y.
            if (ib_cnt > 0) {
                cb_wait_front(cb_O_acc, O_ACC_SLOT);
                copy_tile_to_dst_init_short_with_dt(cb_a, cb_O_acc);
                pack_reconfig_data_format(cb_O);
                for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                    cb_reserve_back(cb_O, 32);
                    const uint32_t o_row = ib * 32;
                    for (uint32_t j0 = 0; j0 < 32; j0 += 4) {
                        tile_regs_acquire();
                        for (uint32_t d = 0; d < 4; ++d) {
                            copy_tile(cb_O_acc, o_row + j0 + d, d);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile_block(0, cb_O, 4);
                        tile_regs_release();
                    }
                    cb_push_back(cb_O, 32);
                }
                cb_pop_front(cb_O_acc, O_ACC_SLOT);
                cb_wait_front(cb_Y, ib_cnt * 32);
                reconfig_data_format(cb_Y, cb_w);
                pack_reconfig_data_format(cb_out);
            }

            // Stream W_o in KB-tile chunks; all cores pop cb_w even if ib_cnt == 0.
            constexpr uint32_t W_SLOT = 32 * KB;
            for (uint32_t k0 = 0; k0 < KT; k0 += KB) {
                const uint32_t ck = (k0 + KB <= KT) ? KB : (KT - k0);
                cb_wait_front(cb_w, W_SLOT);
                for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                    if constexpr (HAS_RESID) {
                        cb_wait_front(cb_z, ck);
                    }
                    cb_reserve_back(cb_out, ck);
                    for (uint32_t s_k = 0; s_k < ck; s_k += SUB_KT) {
                        const uint32_t sk = (s_k + SUB_KT <= ck) ? SUB_KT : (ck - s_k);
                        tile_regs_acquire();
                        if constexpr (HAS_RESID) {
                            add_tiles_init(cb_z, cb_bias);
                            for (uint32_t c = 0; c < sk; ++c) {
                                add_tiles(cb_z, cb_bias, s_k + c, k0 + s_k + c, c);
                            }
                        } else {
                            copy_tile_to_dst_init_short(cb_bias);
                            for (uint32_t c = 0; c < sk; ++c) {
                                copy_tile(cb_bias, k0 + s_k + c, c);
                            }
                        }
                        mm_init_short(cb_Y, cb_w, 0);
                        const uint32_t y_base = ib * 32;
                        for (uint32_t m = 0; m < 32; ++m) {
                            const uint32_t w_base = m * ck + s_k;
                            for (uint32_t c = 0; c < sk; ++c) {
                                matmul_tiles(cb_Y, cb_w, y_base + m, w_base + c, c);
                            }
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile_block(0, cb_out, sk);
                        tile_regs_release();
                    }
                    if constexpr (HAS_RESID) {
                        cb_pop_front(cb_z, ck);
                    }
                    cb_push_back(cb_out, ck);
                }
                cb_pop_front(cb_w, W_SLOT);
            }

            if (ib_cnt > 0) {
                cb_pop_front(cb_Y, ib_cnt * 32);
            }
        }
    }

    if constexpr (W_RESIDENT) {
        cb_pop_front(cb_w, 32 * KT);
    }
    cb_pop_front(cb_bias, KT);
}
