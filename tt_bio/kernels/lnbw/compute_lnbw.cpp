// Layer-norm backward over the last dim, one tile-row (32 rows x K) at a time, all in L1:
//   xc = x - mean(x); rstd = rsqrt(mean(xc^2) + eps); norm = xc * rstd; dn = g * gamma
//   dx = (dn - mean(dn) - norm * mean(dn * norm)) * rstd
// The same two-pass statistics as `autograd._layer_norm_bw`; intermediates are float32 CBs and
// the reductions accumulate in a float32 DEST.
// DO_W (training, trainable gamma/beta): this core also keeps float32 running sums of g * norm and g over
// its tile-rows, elementwise per tile (32 rows x K), and hands them to the writer once at the end. The
// caller sums those per-core partials over rows: dgamma = sum(g * norm), dbeta = sum(g).
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_binary_sfpu.h"

constexpr uint32_t Wt = get_compile_time_arg_val(1);
constexpr uint32_t DO_GAMMA = get_compile_time_arg_val(2);
constexpr uint32_t DO_W = get_compile_time_arg_val(3);
// K not a power of two: the bf16 scaler is 2^-floor(log2 K) (exact) and the mean is finished by an fp32
// multiply by 2^floor(log2 K) / K on the SFPU, in DEST, before the pack. 0 = scaler already exactly 1/K.
constexpr uint32_t MEAN_FIX = get_compile_time_arg_val(4);
// CENTER=1: LayerNorm (subtract mean(x) and mean(dn)); CENTER=0: RMSNorm (no centring).
constexpr uint32_t CENTER = get_compile_time_arg_val(5);
// DO_BETA=1: accumulate dbeta = sum(g) when DO_W=1; DO_BETA=0: skip dbeta (RMSNorm has no beta).
constexpr uint32_t DO_BETA = get_compile_time_arg_val(6);
// P2_BITS: fp32 bit pattern of 2^floor(log2 K) to undo the 1/p2 scaler after REDUCE_COL on dgamma/dbeta.
constexpr uint32_t P2_BITS = get_compile_time_arg_val(7);
constexpr uint32_t cb_acc_gn = 17, cb_acc_b = 18, cb_t2 = 19, cb_wo_gn = 20, cb_wo_b = 21;
constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3, cb_eps = 4, cb_mean = 5,
                   cb_xc = 6, cb_tmp = 7, cb_var = 8, cb_rstd = 9, cb_norm = 10, cb_dn = 11,
                   cb_a = 12, cb_b = 13, cb_t = 14, cb_out = 16;
// fp32 DEST holds 4 tile registers: batch 4 tiles per acquire for 1-reg ops, 2 tiles for 2-reg fused ops.
constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
constexpr uint32_t CH2 = (Wt % 2 == 0) ? 2 : 1;

// Sum of each row of Wt tiles of `in`, times the 1/K scaler, into one tile of `out`.
ALWI void row_mean(uint32_t in, uint32_t out, bool pop) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_wait_front(in, Wt);
    cb_reserve_back(out, 1);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, out);
    for (uint32_t i = 0; i < Wt; ++i) reduce_tile<REDUCE_OP, REDUCE_DIM, true>(in, cb_scaler, i, 0, 0);
    reduce_uninit<true>();
    if constexpr (MEAN_FIX != 0) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, MEAN_FIX);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out);
    tile_regs_release();
    cb_push_back(out, 1);
    if (pop) cb_pop_front(in, Wt);
}

enum Op { SUB_COL, MUL_COL, MUL_ROW, MUL, SUB, ADD, COPY };

// out[i] = a[i] (op) b[i or 0], Wt tiles, batched CH4 tiles per DEST acquire. Neither input is popped here.
template <Op OP>
ALWI void stage(uint32_t a, uint32_t b, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_COL) mul_bcast_cols_init_short(a, b);
    if constexpr (OP == MUL_ROW) mul_bcast_rows_init_short(a, b);
    if constexpr (OP == MUL) mul_tiles_init(a, b);
    if constexpr (OP == SUB) sub_tiles_init(a, b);
    if constexpr (OP == ADD) add_tiles_init(a, b);
    if constexpr (OP == COPY) copy_tile_to_dst_init_short(a);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < CH4; ++k) {
            if constexpr (OP == SUB_COL) sub_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_COL) mul_tiles_bcast_cols(a, b, i + k, 0, k);
            if constexpr (OP == MUL_ROW) mul_tiles_bcast_rows(a, b, i + k, i + k, k);
            if constexpr (OP == MUL) mul_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == SUB) sub_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == ADD) add_tiles(a, b, i + k, i + k, k);
            if constexpr (OP == COPY) copy_tile(a, i + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, out);
        tile_regs_release();
    }
    cb_push_back(out, Wt);
}

// Fused acc_gn += g * norm in fp32 DEST (eliminates cb_tmp round-trip).
ALWI void fuse_acc_gn() {
    pack_reconfig_data_format(cb_acc_gn);
    cb_reserve_back(cb_acc_gn, Wt);
    for (uint32_t i = 0; i < Wt; i += CH2) {
        tile_regs_acquire();
        reconfig_data_format(cb_g, cb_norm);
        mul_tiles_init(cb_g, cb_norm);
        for (uint32_t k = 0; k < CH2; ++k) mul_tiles(cb_g, cb_norm, i + k, i + k, k);
        reconfig_data_format_srca(cb_acc_gn);
        copy_tile_to_dst_init_short(cb_acc_gn);
        for (uint32_t k = 0; k < CH2; ++k) copy_tile(cb_acc_gn, i + k, CH2 + k);
        add_binary_tile_init();
        for (uint32_t k = 0; k < CH2; ++k) add_binary_tile(k, CH2 + k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH2; ++k) pack_tile(k, cb_acc_gn);
        tile_regs_release();
    }
    cb_push_back(cb_acc_gn, Wt);
}

// Fused numerator: CENTER ? (dn - a - norm * b) : (dn - norm * b) -> cb_xc in one pass.
template <uint32_t dn_id>
ALWI void fuse_dx_numer() {
    pack_reconfig_data_format(cb_xc);
    cb_reserve_back(cb_xc, Wt);
    for (uint32_t i = 0; i < Wt; i += CH2) {
        tile_regs_acquire();
        if constexpr (CENTER) {
            reconfig_data_format(dn_id, cb_a);
            sub_bcast_cols_init_short(dn_id, cb_a);
            for (uint32_t k = 0; k < CH2; ++k) sub_tiles_bcast_cols(dn_id, cb_a, i + k, 0, k);
        } else {
            reconfig_data_format_srca(dn_id);
            copy_tile_to_dst_init_short(dn_id);
            for (uint32_t k = 0; k < CH2; ++k) copy_tile(dn_id, i + k, k);
        }
        reconfig_data_format(cb_norm, cb_b);
        mul_bcast_cols_init_short(cb_norm, cb_b);
        for (uint32_t k = 0; k < CH2; ++k) mul_tiles_bcast_cols(cb_norm, cb_b, i + k, 0, CH2 + k);
        sub_binary_tile_init();
        for (uint32_t k = 0; k < CH2; ++k) sub_binary_tile(k, CH2 + k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH2; ++k) pack_tile(k, cb_xc);
        tile_regs_release();
    }
    cb_push_back(cb_xc, Wt);
}

// Reduce each of Wt tiles along its 32 rows into row 0 (for DO_W partials), undoing the 1/p2 scaler.
ALWI void col_sum(uint32_t in, uint32_t out) {
    reconfig_data_format(in, cb_scaler);
    pack_reconfig_data_format(out);
    cb_reserve_back(out, Wt);
    for (uint32_t i = 0; i < Wt; i += CH4) {
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in, cb_scaler, out);
        for (uint32_t k = 0; k < CH4; ++k) reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL, true>(in, cb_scaler, i + k, 0, k);
        reduce_uninit<true>();
        binop_with_scalar_tile_init();
        for (uint32_t k = 0; k < CH4; ++k) mul_unary_tile(k, P2_BITS);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < CH4; ++k) pack_tile(k, out);
        tile_regs_release();
    }
    cb_push_back(out, Wt);
}

void kernel_main() {
    const uint32_t num_rows = get_arg_val<uint32_t>(0);
    binary_op_init_common(cb_x, cb_scaler, cb_var);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    if constexpr (DO_GAMMA) cb_wait_front(cb_gamma, Wt);
    for (uint32_t r = 0; r < num_rows; ++r) {
        if constexpr (CENTER) {
            row_mean(cb_x, cb_mean, false);                       // mean
            cb_wait_front(cb_mean, 1);
            stage<SUB_COL>(cb_x, cb_mean, cb_xc);                 // xc
            cb_pop_front(cb_x, Wt);
            cb_pop_front(cb_mean, 1);
            cb_wait_front(cb_xc, Wt);
            stage<MUL>(cb_xc, cb_xc, cb_tmp);                     // xc^2
        } else {
            cb_wait_front(cb_x, Wt);
            stage<MUL>(cb_x, cb_x, cb_tmp);                       // x^2
        }
        row_mean(cb_tmp, cb_var, true);                       // var
        // rstd = rsqrt(var + eps)
        cb_wait_front(cb_var, 1);
        reconfig_data_format(cb_var, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_var, cb_eps);
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_var, cb_eps, 0, 0, 0);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_var, 1);
        cb_wait_front(cb_rstd, 1);
        if constexpr (CENTER) {
            stage<MUL_COL>(cb_xc, cb_rstd, cb_norm);              // norm
            cb_pop_front(cb_xc, Wt);
        } else {
            stage<MUL_COL>(cb_x, cb_rstd, cb_norm);               // norm = x * rstd
            cb_pop_front(cb_x, Wt);
        }
        cb_wait_front(cb_g, Wt);
        if constexpr (DO_W) {
            cb_wait_front(cb_norm, Wt);
            if (r == 0) {
                stage<MUL>(cb_g, cb_norm, cb_acc_gn);
                if constexpr (DO_BETA) stage<COPY>(cb_g, cb_g, cb_acc_b);
            } else {
                // acc' = acc + g * norm, fused in fp32 DEST without a cb_tmp round-trip.
                cb_wait_front(cb_acc_gn, Wt);
                fuse_acc_gn();
                cb_pop_front(cb_acc_gn, Wt);
                if constexpr (DO_BETA) {
                    cb_wait_front(cb_acc_b, Wt);
                    stage<ADD>(cb_acc_b, cb_g, cb_acc_b);
                    cb_pop_front(cb_acc_b, Wt);
                }
            }
        }
        // For CENTER=1, cb_xc was popped after computing norm and is not reused until after dn is popped,
        // so dn aliases cb_xc to save a Wt*fp32 CB (enabling K=768 LayerNorm+weights to fit in L1).
        constexpr uint32_t dn_cb = CENTER ? cb_xc : cb_dn;
        if constexpr (DO_GAMMA) {
            stage<MUL_ROW>(cb_g, cb_gamma, dn_cb);            // dn = g * gamma
            cb_pop_front(cb_g, Wt);
        }
        constexpr uint32_t dn = DO_GAMMA ? dn_cb : cb_g;
        if constexpr (CENTER) {
            row_mean(dn, cb_a, false);                            // a = mean(dn)
        } else {
            if constexpr (DO_GAMMA) cb_wait_front(dn_cb, Wt);
        }
        cb_wait_front(cb_norm, Wt);
        stage<MUL>(dn, cb_norm, cb_tmp);                      // dn * norm
        row_mean(cb_tmp, cb_b, true);                         // b = mean(dn * norm)
        if constexpr (CENTER) {
            cb_wait_front(cb_a, 1);
        }
        cb_wait_front(cb_b, 1);
        // When CENTER=1 and DO_GAMMA=1, dn == cb_xc: writing cb_xc while reading dn would alias the same CB.
        // Use cb_t as output in that case (only 1 pass instead of 3); otherwise write directly to cb_xc.
        if constexpr (CENTER && DO_GAMMA) {
            pack_reconfig_data_format(cb_t);
            cb_reserve_back(cb_t, Wt);
            for (uint32_t i = 0; i < Wt; i += CH2) {
                tile_regs_acquire();
                reconfig_data_format(dn, cb_a);
                sub_bcast_cols_init_short(dn, cb_a);
                for (uint32_t k = 0; k < CH2; ++k) sub_tiles_bcast_cols(dn, cb_a, i + k, 0, k);
                reconfig_data_format(cb_norm, cb_b);
                mul_bcast_cols_init_short(cb_norm, cb_b);
                for (uint32_t k = 0; k < CH2; ++k) mul_tiles_bcast_cols(cb_norm, cb_b, i + k, 0, CH2 + k);
                sub_binary_tile_init();
                for (uint32_t k = 0; k < CH2; ++k) sub_binary_tile(k, CH2 + k, k);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < CH2; ++k) pack_tile(k, cb_t);
                tile_regs_release();
            }
            cb_push_back(cb_t, Wt);
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_b, 1);
            cb_wait_front(cb_t, Wt);
            stage<MUL_COL>(cb_t, cb_rstd, cb_out);                // dx = v * rstd
            cb_pop_front(cb_t, Wt);
            cb_pop_front(cb_rstd, 1);
        } else if constexpr (CENTER) {
            fuse_dx_numer<dn>();
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_a, 1);
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_b, 1);
            cb_wait_front(cb_xc, Wt);
            stage<MUL_COL>(cb_xc, cb_rstd, cb_out);               // dx = v * rstd
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
        } else {
            // CENTER=0 (RMSNorm, including fp32 QK-norm): keep full FPU HiFi4 precision with CH4 batching.
            stage<MUL_COL>(cb_norm, cb_b, cb_tmp);                // norm * b
            cb_pop_front(cb_norm, Wt);
            cb_pop_front(cb_b, 1);
            cb_wait_front(cb_tmp, Wt);
            stage<SUB>(dn, cb_tmp, cb_xc);                        // v = dn - norm * b
            cb_pop_front(dn, Wt);
            cb_pop_front(cb_tmp, Wt);
            cb_wait_front(cb_xc, Wt);
            stage<MUL_COL>(cb_xc, cb_rstd, cb_out);               // dx = v * rstd
            cb_pop_front(cb_xc, Wt);
            cb_pop_front(cb_rstd, 1);
        }
    }
    if constexpr (DO_W) {
        // Reduce each core's 32-row accumulator tile into row 0 before handing to writer so the host
        // sums [cores, 1, K] with lead_sum instead of a full 2D ttnn.sum over [cores*32, K].
        // cb_acc_gn uses UnpackToDestFp32 for exact fp32 accumulation, so stage it through cb_tmp
        // (Default unpack mode) once before REDUCE_COL.
        if (num_rows > 0) {
            cb_wait_front(cb_acc_gn, Wt);
            stage<COPY>(cb_acc_gn, cb_acc_gn, cb_tmp);
            cb_pop_front(cb_acc_gn, Wt);
            cb_wait_front(cb_tmp, Wt);
            col_sum(cb_tmp, cb_wo_gn);
            cb_pop_front(cb_tmp, Wt);
            if constexpr (DO_BETA) {
                cb_wait_front(cb_acc_b, Wt);
                col_sum(cb_acc_b, cb_wo_gn);
                cb_pop_front(cb_acc_b, Wt);
            }
        }
    }
}
