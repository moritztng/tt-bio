// SPDX-License-Identifier: Apache-2.0
// TRISC: Zero-RTA fused qkv+gate_proj (8 x C_GRID) compute.
// Computes n_sub (4 or 5) 2x2 sub-strips from resident cb_a (48t) and streamed cb_w (2x48t).
// Optional K-block l1_acc reduction (KB_ACC) for bit-exactness with ttnn.linear.
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 24
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1);   // 8
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2);   // 3
    constexpr uint32_t KB_ACC = get_compile_time_arg_val(3);   // 2, 4, 8, or 24
    constexpr uint32_t NT_Q = get_compile_time_arg_val(4);     // 96
    constexpr uint32_t n_start = get_compile_time_arg_val(5);  // tile col start (only >=NT_Q test)
    constexpr uint32_t n_sub = get_compile_time_arg_val(6);    // 4 or 5
    constexpr uint32_t n_q = get_compile_time_arg_val(7);      // 0, 6, 8, or 10

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    constexpr uint32_t cb_f32 = tt::CBIndex::c_5;
    constexpr uint32_t NB_ACC = KT / KB_ACC;

    mm_block_init(cb_a, cb_w, (NB_ACC > 1 ? cb_f32 : cb_out), false, 2, 2, KB_IN0);

    // Wait for all 3 chunks of cb_a (actually compute sub-strip 0 chunk-by-chunk as cb_a/cb_w arrive!)
    if (n_q > 0) {
        // Reserve cb_bias later so sub-strip 0 starts immediately while cb_bias loads
    }

    // Sub-strip 0: pipelined with cb_a and cb_w arriving in NB_IN0 chunks of KB_IN0
    constexpr uint32_t ACC_PER_IN0 = KB_IN0 / KB_ACC;
    {
        const bool is_g = (n_start >= NT_Q);
        // Wait for each chunk b = 0..NB_IN0-1 and run ACC_PER_IN0 K-blocks
        if constexpr (NB_ACC == 1) {
            tile_regs_acquire();
            for (uint32_t b = 0; b < NB_IN0; ++b) {
                cb_wait_front(cb_a, (b + 1) * 2 * KB_IN0);
                cb_wait_front(cb_w, 2 * KB_IN0);
                const uint32_t a_off = b * 2 * KB_IN0;
                for (uint32_t k = 0; k < KB_IN0; ++k) {
                    matmul_block(cb_a, cb_w, a_off + k, k * 2, 0, false, 2, 2, KB_IN0);
                }
                cb_pop_front(cb_w, 2 * KB_IN0);
            }
            tile_regs_commit();
            if (!is_g) {
                cb_reserve_back(cb_f32, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_f32, 4);
                tile_regs_release();
                cb_push_back(cb_f32, 4);
            } else {
                cb_reserve_back(cb_out, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_out, 4);
                tile_regs_release();
                cb_push_back(cb_out, 4);
            }
        } else {
            cb_reserve_back(cb_f32, 4);
            uint32_t acc_idx = 0;
            for (uint32_t b = 0; b < NB_IN0; ++b) {
                cb_wait_front(cb_a, (b + 1) * 2 * KB_IN0);
                cb_wait_front(cb_w, 2 * KB_IN0);
                const uint32_t a_off = b * 2 * KB_IN0;
                for (uint32_t ba = 0; ba < ACC_PER_IN0; ++ba) {
                    const uint32_t k0 = ba * KB_ACC;
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KB_ACC; ++k) {
                        matmul_block(cb_a, cb_w, a_off + k0 + k, (k0 + k) * 2, 0, false, 2, 2, KB_IN0);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_f32, i);
                    tile_regs_release();
                    if (acc_idx == 0) PACK((llk_pack_reconfig_l1_acc(1)));
                    ++acc_idx;
                }
                cb_pop_front(cb_w, 2 * KB_IN0);
            }
            cb_push_back(cb_f32, 4);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

        if (!is_g) {
            cb_wait_front(cb_f32, 4);
            cb_wait_front(cb_bias, n_q);
            reconfig_data_format(cb_f32, cb_bias);
            pack_reconfig_data_format(cb_out);
            add_bcast_rows_init_short(cb_f32, cb_bias);
            tile_regs_acquire();
            add_tiles_bcast_rows(cb_f32, cb_bias, 0, 0, 0);
            add_tiles_bcast_rows(cb_f32, cb_bias, 1, 1, 1);
            add_tiles_bcast_rows(cb_f32, cb_bias, 2, 0, 2);
            add_tiles_bcast_rows(cb_f32, cb_bias, 3, 1, 3);
            tile_regs_commit();
            cb_reserve_back(cb_out, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 4);
            tile_regs_release();
            cb_pop_front(cb_f32, 4);
            cb_push_back(cb_out, 4);
        } else if constexpr (NB_ACC > 1) {
            cb_wait_front(cb_f32, 4);
            reconfig_data_format_srca(cb_f32);
            pack_reconfig_data_format(cb_out);
            copy_tile_to_dst_init_short(cb_f32);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_f32, i, i);
            tile_regs_commit();
            cb_reserve_back(cb_out, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 4);
            tile_regs_release();
            cb_pop_front(cb_f32, 4);
            cb_push_back(cb_out, 4);
        }
    }

    // Sub-strips 1 .. n_sub-1: cb_a (48t) is fully resident, cb_w streams in bulk 48t chunks
    for (uint32_t ns = 1; ns < n_sub; ++ns) {
        const uint32_t nt0 = n_start + ns * 2;
        const bool is_g = (nt0 >= NT_Q);
        cb_wait_front(cb_w, 48);

        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(NB_ACC > 1 ? cb_f32 : (is_g ? cb_out : cb_f32));
        mm_block_init_short(cb_a, cb_w, false, 2, 2, KB_IN0);

        if constexpr (NB_ACC == 1) {
            tile_regs_acquire();
            for (uint32_t b = 0; b < NB_IN0; ++b) {
                const uint32_t a_off = b * 2 * KB_IN0;
                const uint32_t w_off = b * 2 * KB_IN0;
                for (uint32_t k = 0; k < KB_IN0; ++k) {
                    matmul_block(cb_a, cb_w, a_off + k, w_off + k * 2, 0, false, 2, 2, KB_IN0);
                }
            }
            tile_regs_commit();
            cb_pop_front(cb_w, 48);
            if (!is_g) {
                cb_reserve_back(cb_f32, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_f32, 4);
                tile_regs_release();
                cb_push_back(cb_f32, 4);
            } else {
                cb_reserve_back(cb_out, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_out, 4);
                tile_regs_release();
                cb_push_back(cb_out, 4);
            }
        } else {
            cb_reserve_back(cb_f32, 4);
            for (uint32_t ba = 0; ba < NB_ACC; ++ba) {
                const uint32_t k_base = ba * KB_ACC;
                tile_regs_acquire();
                for (uint32_t k = 0; k < KB_ACC; ++k) {
                    const uint32_t kg = k_base + k;
                    const uint32_t b = kg / KB_IN0;
                    const uint32_t kl = kg % KB_IN0;
                    const uint32_t a_off = b * 2 * KB_IN0 + kl;
                    const uint32_t w_off = b * 2 * KB_IN0 + kl * 2;
                    matmul_block(cb_a, cb_w, a_off, w_off, 0, false, 2, 2, KB_IN0);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, cb_f32, i);
                tile_regs_release();
                if (ba == 0) PACK((llk_pack_reconfig_l1_acc(1)));
            }
            cb_pop_front(cb_w, 48);
            cb_push_back(cb_f32, 4);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

        if (!is_g) {
            const uint32_t bi = ns * 2;
            cb_wait_front(cb_f32, 4);
            cb_wait_front(cb_bias, n_q);
            reconfig_data_format(cb_f32, cb_bias);
            pack_reconfig_data_format(cb_out);
            add_bcast_rows_init_short(cb_f32, cb_bias);
            tile_regs_acquire();
            add_tiles_bcast_rows(cb_f32, cb_bias, 0, bi, 0);
            add_tiles_bcast_rows(cb_f32, cb_bias, 1, bi + 1, 1);
            add_tiles_bcast_rows(cb_f32, cb_bias, 2, bi, 2);
            add_tiles_bcast_rows(cb_f32, cb_bias, 3, bi + 1, 3);
            tile_regs_commit();
            cb_reserve_back(cb_out, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 4);
            tile_regs_release();
            cb_pop_front(cb_f32, 4);
            cb_push_back(cb_out, 4);
        } else if constexpr (NB_ACC > 1) {
            cb_wait_front(cb_f32, 4);
            reconfig_data_format_srca(cb_f32);
            pack_reconfig_data_format(cb_out);
            copy_tile_to_dst_init_short(cb_f32);
            tile_regs_acquire();
            for (uint32_t i = 0; i < 4; ++i) copy_tile(cb_f32, i, i);
            tile_regs_commit();
            cb_reserve_back(cb_out, 4);
            tile_regs_wait();
            pack_tile_block(0, cb_out, 4);
            tile_regs_release();
            cb_pop_front(cb_f32, 4);
            cb_push_back(cb_out, 4);
        }
    }

    if (n_q > 0) cb_pop_front(cb_bias, n_q);
    cb_pop_front(cb_a, 48);
}
