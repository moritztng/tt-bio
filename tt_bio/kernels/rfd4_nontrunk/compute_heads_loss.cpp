// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hardware-SFPU fused RFD4 Heads Flow-Matching + Sequence CE compute (TRISC, exact IEEE-754 fp32!)
// (tt_bio/rfd4/nontrunk_fused.py):
//   All inputs use UnpackToDestFp32 -> exact fp32 SFPU arithmetic (exp_tile<false> ~2.5e-8,
//   log_tile ~2.8e-8, div_binary_tile, sfpu_reduce<REDUCE_ROW>), ~50-100x faster than soft-fp BRISC.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/tile_move_copy.h"

constexpr uint32_t DO_SEQ = get_compile_time_arg_val(0);
constexpr uint32_t SEQ_WT = get_compile_time_arg_val(1);
constexpr uint32_t N_PARAMS = (DO_SEQ != 0) ? 10u : 6u;
constexpr uint32_t RED_BATCH = 3u;

constexpr uint32_t cb_ca = tt::CBIndex::c_0;
constexpr uint32_t cb_ll = tt::CBIndex::c_1;
constexpr uint32_t cb_seq = tt::CBIndex::c_2;
constexpr uint32_t cb_pack = tt::CBIndex::c_3;
constexpr uint32_t cb_params = tt::CBIndex::c_4;
constexpr uint32_t cb_onehot = tt::CBIndex::c_5;
constexpr uint32_t cb_exp = tt::CBIndex::c_6;
constexpr uint32_t cb_se_col = tt::CBIndex::c_7;
constexpr uint32_t cb_se_bcast = tt::CBIndex::c_8;
constexpr uint32_t cb_scale = tt::CBIndex::c_9;

constexpr uint32_t cb_dca = tt::CBIndex::c_16;
constexpr uint32_t cb_dll = tt::CBIndex::c_17;
constexpr uint32_t cb_dseq = tt::CBIndex::c_18;
constexpr uint32_t cb_lca = tt::CBIndex::c_19;
constexpr uint32_t cb_lll = tt::CBIndex::c_20;
constexpr uint32_t cb_lseq = tt::CBIndex::c_21;

ALWI void run_fm_head(
    uint32_t cb_raw,
    uint32_t pk_tile,
    uint32_t p_omt,
    uint32_t p_alpha,
    uint32_t p_gsc,
    uint32_t cb_dout,
    uint32_t cb_lout
) {
    cb_reserve_back(cb_dout, 1);
    cb_reserve_back(cb_lout, 1);
    tile_regs_acquire();
    // DST[0] = pk, DST[1] = raw, DST[2] = omt
    copy_tile_to_dst_init_short(cb_pack);
    copy_tile(cb_pack, pk_tile, 0);
    copy_tile(cb_raw, 0, 1);
    copy_tile(cb_params, p_omt, 2);
    // DST[1] = raw * omt; DST[0] = err = pk - raw * omt
    mul_binary_tile_init();
    mul_binary_tile(1, 2, 1);
    sub_binary_tile_init();
    sub_binary_tile(0, 1, 0);
    // DST[1] = gsc, DST[2] = alpha
    copy_tile_to_dst_init_short(cb_params);
    copy_tile(cb_params, p_gsc, 1);
    copy_tile(cb_params, p_alpha, 2);
    // DST[1] = d_out = err * gsc; DST[0] = err^2 * alpha
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 1);
    mul_binary_tile(0, 0, 0);
    mul_binary_tile(0, 2, 0);
    // Exact fp32 row-sum -> col 0 of DST[0]
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(1, cb_dout);
    pack_tile(0, cb_lout);
    tile_regs_release();
    cb_push_back(cb_dout, 1);
    cb_push_back(cb_lout, 1);
}

void kernel_main() {
    const uint32_t num_trs = get_arg_val<uint32_t>(0);
    if (num_trs == 0) {
        return;
    }

    binary_op_init_common(cb_ca, cb_ca, cb_dca);
    reconfig_data_format_srca(cb_ca);

    for (uint32_t k = 0; k < num_trs; ++k) {
        cb_wait_front(cb_ca, 1);
        cb_wait_front(cb_ll, 1);
        cb_wait_front(cb_pack, 2);
        cb_wait_front(cb_params, N_PARAMS);

        // 1. bb_ca flow matching (D_CA <= 3)
        run_fm_head(cb_ca, 0u, 0u, 1u, 2u, cb_dca, cb_lca);
        // 2. local_latents flow matching (D_LL <= 32)
        run_fm_head(cb_ll, 1u, 3u, 4u, 5u, cb_dll, cb_lll);

        cb_pop_front(cb_ca, 1);
        cb_pop_front(cb_ll, 1);
        cb_pop_front(cb_pack, 2);

        if constexpr (DO_SEQ != 0) {
            cb_wait_front(cb_seq, SEQ_WT);
            cb_wait_front(cb_onehot, SEQ_WT);

            // Pass 1: cb_exp[t] = exp(seq[t] - mx)
            cb_reserve_back(cb_exp, SEQ_WT);
            for (uint32_t t = 0; t < SEQ_WT; ++t) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_seq);
                copy_tile(cb_seq, t, 0);
                copy_tile(cb_params, 6u, 1);  // mx
                sub_binary_tile_init();
                sub_binary_tile(0, 1, 0);
                exp_tile_init<false>();
                exp_tile<false>(0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_exp);
                tile_regs_release();
            }
            cb_push_back(cb_exp, SEQ_WT);
            cb_pop_front(cb_seq, SEQ_WT);

            // Pass 2: sum cb_exp[0..SEQ_WT-1] in DST[0] -> sfpu_reduce<REDUCE_ROW> -> cb_se_col
            cb_wait_front(cb_exp, SEQ_WT);
            cb_reserve_back(cb_se_col, 1);
            tile_regs_acquire();
            {
                const uint32_t cnt = (SEQ_WT < RED_BATCH) ? SEQ_WT : RED_BATCH;
                copy_tile_to_dst_init_short(cb_exp);
                for (uint32_t c = 0; c < cnt; ++c) {
                    copy_tile(cb_exp, c, c);
                }
                if (cnt > 1u) {
                    add_binary_tile_init();
                    for (uint32_t c = 1; c < cnt; ++c) {
                        add_binary_tile(0, c, 0);
                    }
                }
                uint32_t t0 = cnt;
                while (t0 < SEQ_WT) {
                    const uint32_t rem = SEQ_WT - t0;
                    const uint32_t n = (rem < RED_BATCH) ? rem : RED_BATCH;
                    copy_tile_to_dst_init_short(cb_exp);
                    for (uint32_t c = 0; c < n; ++c) {
                        copy_tile(cb_exp, t0 + c, 1u + c);
                    }
                    add_binary_tile_init();
                    for (uint32_t c = 0; c < n; ++c) {
                        add_binary_tile(0, 1u + c, 0);
                    }
                    t0 += n;
                }
            }
            sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
            sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_se_col);
            tile_regs_release();
            cb_push_back(cb_se_col, 1);

            // Pass 3: wait broadcast se from BRISC -> l_seq = (log(se) - (z_tgt - mx)) * sl & scale = sg / se
            cb_wait_front(cb_se_bcast, 1);
            cb_reserve_back(cb_lseq, 1);
            cb_reserve_back(cb_scale, 1);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_se_bcast);
            copy_tile(cb_se_bcast, 0, 0);  // se (for log)
            copy_tile(cb_se_bcast, 0, 1);  // se (for div)
            copy_tile(cb_params, 9u, 2);   // sg
            // DST[2] = scale = sg / se (all 32 cols)
            div_binary_tile_init();
            div_binary_tile(2, 1, 2);
            // DST[0] = log(se)
            log_tile_init();
            log_tile(0);
            // DST[1] = z_tgt, DST[3] = mx -> DST[1] = z_tgt - mx
            copy_tile_to_dst_init_short(cb_params);
            copy_tile(cb_params, 7u, 1);
            copy_tile(cb_params, 6u, 3);
            sub_binary_tile_init();
            sub_binary_tile(1, 3, 1);
            sub_binary_tile(0, 1, 0);  // DST[0] = log(se) - (z_tgt - mx)
            // DST[3] = sl -> DST[0] = l_seq
            copy_tile_to_dst_init_short(cb_params);
            copy_tile(cb_params, 8u, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_lseq);
            pack_tile(2, cb_scale);
            tile_regs_release();
            cb_push_back(cb_lseq, 1);
            cb_push_back(cb_scale, 1);
            cb_pop_front(cb_se_bcast, 1);

            // Pass 4: d_seq[t] = cb_exp[t] * cb_scale - cb_onehot[t]
            cb_wait_front(cb_scale, 1);
            cb_reserve_back(cb_dseq, SEQ_WT);
            for (uint32_t t = 0; t < SEQ_WT; ++t) {
                tile_regs_acquire();
                copy_tile_to_dst_init_short(cb_exp);
                copy_tile(cb_exp, t, 0);
                copy_tile(cb_scale, 0, 1);
                copy_tile(cb_onehot, t, 2);
                mul_binary_tile_init();
                mul_binary_tile(0, 1, 0);
                sub_binary_tile_init();
                sub_binary_tile(0, 2, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_dseq);
                tile_regs_release();
            }
            cb_push_back(cb_dseq, SEQ_WT);
            cb_pop_front(cb_scale, 1);
            cb_pop_front(cb_exp, SEQ_WT);
            cb_pop_front(cb_onehot, SEQ_WT);
        }

        cb_pop_front(cb_params, N_PARAMS);
    }
}
