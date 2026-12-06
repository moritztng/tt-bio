// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Split-K 2D-multicast dW = A^T @ B compute kernel (exact fp32 accumulation + mixed b8/bf16).
// Private cb_interm (24) accumulates across K blocks via llk_pack_reconfig_l1_acc(1); cb_out (16)
// is pushed ONCE after the final K block and cross-split reduction so writer never races partials.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/transpose_wh.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t pm = get_compile_time_arg_val(0);
    constexpr uint32_t pn = get_compile_time_arg_val(1);
    constexpr uint32_t K_blk = get_compile_time_arg_val(2);
    constexpr uint32_t sub_h = get_compile_time_arg_val(3);
    constexpr uint32_t sub_w = get_compile_time_arg_val(4);
    constexpr uint32_t n_splits = get_compile_time_arg_val(5);
    constexpr uint32_t transpose_out = get_compile_time_arg_val(6);

    const uint32_t num_k_blks = get_arg_val<uint32_t>(0);
    const uint32_t split_idx = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in0_raw = 0;
    constexpr uint32_t cb_in0 = 1;
    constexpr uint32_t cb_in1 = 2;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_interm = 24;
    constexpr uint32_t cb_reduce = 25;

    constexpr uint32_t in0_tiles = pm * K_blk;
    constexpr uint32_t in1_tiles = K_blk * pn;
    constexpr uint32_t out_tiles = pm * pn;
    constexpr uint32_t sub_tiles = sub_h * sub_w;
    constexpr uint32_t num_sub_m = pm / sub_h;
    constexpr uint32_t num_sub_n = pn / sub_w;

    mm_block_init(cb_in0, cb_in1, cb_interm, /*transpose=*/false, sub_w, sub_h, K_blk);

    for (uint32_t kb = 0; kb < num_k_blks; ++kb) {
        // 1. Transpose in0_raw [pm, K_blk] -> cb_in0 [pm, K_blk]
        reconfig_data_format_srca(cb_in0_raw);
        transpose_wh_init_short(cb_in0_raw);
        PACK((pack_reconfig_data_format(cb_in0)));
        PACK((llk_pack_reconfig_l1_acc(0)));

        constexpr uint32_t tr_blk = 4;
        constexpr uint32_t tr_full = in0_tiles / tr_blk;
        constexpr uint32_t tr_rem = in0_tiles % tr_blk;
        cb_wait_front(cb_in0_raw, in0_tiles);
        for (uint32_t b = 0; b < tr_full; ++b) {
            cb_reserve_back(cb_in0, tr_blk);
            tile_regs_acquire();
            for (uint32_t i = 0; i < tr_blk; ++i) {
                transpose_wh_tile(cb_in0_raw, b * tr_blk + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_in0, tr_blk);
            tile_regs_release();
            cb_push_back(cb_in0, tr_blk);
        }
        if constexpr (tr_rem > 0) {
            cb_reserve_back(cb_in0, tr_rem);
            tile_regs_acquire();
            for (uint32_t i = 0; i < tr_rem; ++i) {
                transpose_wh_tile(cb_in0_raw, tr_full * tr_blk + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile_block(0, cb_in0, tr_rem);
            tile_regs_release();
            cb_push_back(cb_in0, tr_rem);
        }
        cb_pop_front(cb_in0_raw, in0_tiles);

        // 2. Matmul sub-blocks into private cb_interm (fp32 L1 acc across K blocks)
        reconfig_data_format(cb_in1, cb_in0);
        mm_block_init_short(cb_in0, cb_in1, /*transpose=*/false, sub_w, sub_h, K_blk);
        PACK((pack_reconfig_data_format(cb_interm)));
        if (kb == 0) {
            PACK((llk_pack_reconfig_l1_acc(0)));
        } else {
            PACK((llk_pack_reconfig_l1_acc(1)));
        }

        cb_wait_front(cb_in0, in0_tiles);
        cb_wait_front(cb_in1, in1_tiles);

        uint32_t in0_sub_off = 0;
        for (uint32_t sm = 0; sm < num_sub_m; ++sm) {
            uint32_t in1_sub_off = 0;
            for (uint32_t sn = 0; sn < num_sub_n; ++sn) {
                tile_regs_acquire();
                uint32_t i0 = in0_sub_off;
                uint32_t i1 = in1_sub_off;
                for (uint32_t j = 0; j < K_blk; ++j) {
                    matmul_block(cb_in0, cb_in1, i0, i1, 0, false, sub_w, sub_h, K_blk);
                    i0 += 1;
                    i1 += pn;
                }
                tile_regs_commit();
                cb_reserve_back(cb_interm, sub_tiles);
                tile_regs_wait();
                pack_tile_block(0, cb_interm, sub_tiles);
                tile_regs_release();
                cb_push_back(cb_interm, sub_tiles);
                in1_sub_off += sub_w;
            }
            in0_sub_off += sub_h * K_blk;
        }
        if (kb < num_k_blks - 1) {
            cb_wait_front(cb_interm, out_tiles);
            cb_pop_front(cb_interm, out_tiles);
        }
        cb_pop_front(cb_in0, in0_tiles);
        cb_pop_front(cb_in1, in1_tiles);
    }

    // 3. Emit final partial / cross-split sum into cb_out ONCE (with optional fused tile transpose).
    cb_wait_front(cb_interm, out_tiles);
    if (n_splits == 1 || split_idx > 0) {
        reconfig_data_format_srca(cb_interm);
        const bool do_tr = (transpose_out != 0) && (n_splits == 1);
        if (do_tr) {
            transpose_wh_init_short(cb_interm);
        } else {
            copy_tile_to_dst_init_short(cb_interm);
        }
        PACK((pack_reconfig_data_format(cb_out)));
        PACK((llk_pack_reconfig_l1_acc(0)));
        for (uint32_t t = 0; t < out_tiles; ++t) {
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            if (do_tr) {
                transpose_wh_tile(cb_interm, t, 0);
            } else {
                copy_tile(cb_interm, t, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
        }
        cb_pop_front(cb_interm, out_tiles);
    } else {
        cb_wait_front(cb_reduce, (n_splits - 1) * out_tiles);
        if constexpr (transpose_out != 0) {
            reconfig_data_format_srca(cb_reduce);
            copy_tile_to_dst_init_short(cb_reduce);
            PACK((pack_reconfig_data_format(cb_interm)));
            for (uint32_t s = 0; s < n_splits - 1; ++s) {
                cb_pop_front(cb_interm, out_tiles);
                PACK((llk_pack_reconfig_l1_acc(1)));
                for (uint32_t t = 0; t < out_tiles; ++t) {
                    cb_reserve_back(cb_interm, 1);
                    tile_regs_acquire();
                    copy_tile(cb_reduce, s * out_tiles + t, 0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_interm);
                    tile_regs_release();
                    cb_push_back(cb_interm, 1);
                }
                cb_wait_front(cb_interm, out_tiles);
            }
            reconfig_data_format_srca(cb_interm);
            transpose_wh_init_short(cb_interm);
            PACK((pack_reconfig_data_format(cb_out)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            for (uint32_t t = 0; t < out_tiles; ++t) {
                cb_reserve_back(cb_out, 1);
                tile_regs_acquire();
                transpose_wh_tile(cb_interm, t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
            cb_pop_front(cb_interm, out_tiles);
            cb_pop_front(cb_reduce, (n_splits - 1) * out_tiles);
        } else {
            if constexpr (n_splits > 2) {
                reconfig_data_format_srca(cb_reduce);
                copy_tile_to_dst_init_short(cb_reduce);
                PACK((pack_reconfig_data_format(cb_interm)));
                for (uint32_t s = 0; s < n_splits - 2; ++s) {
                    cb_pop_front(cb_interm, out_tiles);
                    PACK((llk_pack_reconfig_l1_acc(1)));
                    for (uint32_t t = 0; t < out_tiles; ++t) {
                        cb_reserve_back(cb_interm, 1);
                        tile_regs_acquire();
                        copy_tile(cb_reduce, s * out_tiles + t, 0);
                        tile_regs_commit();
                        tile_regs_wait();
                        pack_tile(0, cb_interm);
                        tile_regs_release();
                        cb_push_back(cb_interm, 1);
                    }
                    cb_wait_front(cb_interm, out_tiles);
                }
            }
            reconfig_data_format(cb_interm, cb_reduce);
            add_tiles_init(cb_interm, cb_reduce);
            PACK((pack_reconfig_data_format(cb_out)));
            PACK((llk_pack_reconfig_l1_acc(0)));
            constexpr uint32_t last_off = (n_splits - 2) * out_tiles;
            for (uint32_t t = 0; t < out_tiles; ++t) {
                cb_reserve_back(cb_out, 1);
                tile_regs_acquire();
                add_tiles(cb_interm, cb_reduce, t, last_off + t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_out);
                tile_regs_release();
                cb_push_back(cb_out, 1);
            }
            cb_pop_front(cb_interm, out_tiles);
            cb_pop_front(cb_reduce, (n_splits - 1) * out_tiles);
        }
    }
}
