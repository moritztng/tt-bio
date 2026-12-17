// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2, weights resident: z += (layer_norm(x) @ Wp) * sigmoid(g), one Mb x Nt block at a
// time, z written in place. The four ops of the c_z = 128 tail (layer_norm, _pair_proj_linear,
// multiply_ with SIGMOID on b, add_) in one program. Each core holds whole rows of K, so the
// channel LayerNorm is local: per 32-row tile, the lnbw kernel's two-pass statistics (fp32 CBs,
// fp32 DEST reductions, scaler 1/K exact for K a power of two), then * gamma + beta (row 0 of each
// gamma/beta tile broadcast down the rows) packed to bf16 into c_3, the CB the GEMM reads. Wp sits
// in c_1 for the whole program. The GEMM packs p to bf16 (c_4) as the incumbent's L1 p_out does;
// the epilogue copies g (bf16, read from DRAM, c_5) into DST, applies the sigmoid there, multiplies
// by p and adds z (c_7) by DEST reuse, and packs to c_2 for the writer. NEVER RUN ON A DEVICE YET.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/transpose_wh.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#include "../trimul_gin_moved/sigmoid_lut2.hpp"
#if defined(T2_PSIG) && defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"   // the packer-side SFPU init, as trimul_in_t1's T1_PSIG
#endif
#include "../common/ln_prologue.hpp"
#include "../common/mm_fid.hpp"

constexpr uint32_t Kt = get_compile_time_arg_val(0);
constexpr uint32_t Nt = get_compile_time_arg_val(1);
constexpr uint32_t Mb = get_compile_time_arg_val(2);
constexpr uint32_t SBW = get_compile_time_arg_val(3);
constexpr uint32_t SIGPOLY = get_compile_time_arg_val(4);   // 1/2: sigmoid_poly.hpp's degree-8/6 polynomial
// Round DST to bf16 nearest-even: bit 0 before the output pack, bit 2 the product before the
// residual add (as the res compute's bits 0 / 2).
constexpr uint32_t RNE = get_compile_time_arg_val(5);
// GATE 1: g is not read but computed here, sigmoid(xb @ Wg) with xb the trimul's input norm (c_6) and Wg
// resident in c_1 after Wp, as trimul_tail_res's pass 1. The callers whose in-projection does not
// leave a g_out (gin_moved, c_z 256) take this form.
constexpr uint32_t GATE = get_compile_time_arg_val(6);
// MOVED 1 (T2m, reader_moved.cpp): x arrives per row as CP tiles already in the output layout (c_18)
// and Kt - CP gathered tiles M = x^T (c_15); this kernel assembles the row in cb_x, transposing M.
constexpr uint32_t MOVED = get_compile_time_arg_val(7);
constexpr uint32_t CP = get_compile_time_arg_val(8);
// ABL (bench-only, trimul_tail.T2_ABL; 0 in every model path): bits that skip one stage's compute and
// push its CB as is, so the stage's time drops out while the reader and writer move the same bytes.
// 1 LayerNorm, 2 the p GEMM, 4 the gate GEMM + sigmoid (GATE), 8 the epilogue, 16 the epilogue's sigmoid (not GATE).
// 64 runs the p GEMM twice into the same tiles (same output): the price of one more K x N GEMM in this kernel.
constexpr uint32_t ABL = get_compile_time_arg_val(9);
// EXTRA (MOVED only, 0 for every caller before AF2): 1 a bias on p, 2 a bias on the GATE g, each as Nt
// tiles with the bias row in all 32 rows (c_19, p first), copied into DST before the K accumulation;
// 4 the update times a per-row dropout mask (Nt tiles per block in c_20, shared by the block's rows),
// rounded with the product under RNE bit 2, as rne_add_masked rounds it. 8 is the writer's.
constexpr uint32_t EXTRA = get_compile_time_arg_val(10);
// FOLD 1 (trimul_tail.T2_FOLD, GATE and not MOVED only): the host folded the LN's centring and gamma into Wp,
// Wc = (I - 11^T / K) diag(gamma) Wp, and beta @ Wp into c_9 as Nt full bias tiles. Here only rstd is computed
// (E[x^2] - mean^2), the GEMM reads x itself, and the epilogue is rstd * (x @ Wc) + bias.
constexpr uint32_t FOLD = get_compile_time_arg_val(11);

// T2_MM_FID (trimul_tail.t2_mm_fid, lever trimul_tail_hifi2): the p GEMM's fidelity. The LayerNorm and the epilogue
// multiplies keep the compute config's, so at HiFi2 the only bit dropped is layer_norm(x)'s last one, in srcB.
#ifdef T2_MM_FID
constexpr auto MM_FID = static_cast<MathFidelity>(T2_MM_FID);
#elif defined(TRISC_MATH)
constexpr auto MM_FID = static_cast<MathFidelity>(MATH_FIDELITY);
#else
constexpr auto MM_FID = MathFidelity::HiFi4;  // MATH_FIDELITY exists only on the math TRISC, the only reader
#endif

constexpr uint32_t cb_x = tt::CBIndex::c_0;      // x_out rows, bf16, Mb * Kt double buffered
constexpr uint32_t cb_w = tt::CBIndex::c_1;      // Wp, Kt * Nt, resident
constexpr uint32_t cb_out = tt::CBIndex::c_2;    // z + update, to the writer
constexpr uint32_t cb_ln = tt::CBIndex::c_3;     // layer_norm(x) rows, bf16, Mb * Kt
constexpr uint32_t cb_p = tt::CBIndex::c_4;      // x_norm @ Wp, bf16, Mb * Nt
constexpr uint32_t cb_g = tt::CBIndex::c_5;      // g_out rows, bf16, from DRAM (GATE: sigmoid(xb @ Wg))
constexpr uint32_t cb_xb = tt::CBIndex::c_6;     // GATE: xb rows, bf16, Mb * Kt double buffered
constexpr uint32_t cb_z = tt::CBIndex::c_7;      // z rows, bf16 (bfp8 under T2_Z8), from DRAM
constexpr uint32_t cb_gamma = tt::CBIndex::c_8;  // Kt tiles, resident
constexpr uint32_t cb_beta = tt::CBIndex::c_9;   // Kt tiles, resident
constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
constexpr uint32_t cb_eps = tt::CBIndex::c_11;   // fp32, every element eps
constexpr uint32_t cb_mean = tt::CBIndex::c_12;  // fp32, one tile (column 0)
constexpr uint32_t cb_var = tt::CBIndex::c_13;
constexpr uint32_t cb_rstd = tt::CBIndex::c_14;
constexpr uint32_t cb_xc = tt::CBIndex::c_16;    // fp32, Kt tiles
constexpr uint32_t cb_tmp = tt::CBIndex::c_17;   // fp32, Kt tiles
constexpr uint32_t cb_in = tt::CBIndex::c_15;    // MOVED: gathered x^T tiles, one at a time
constexpr uint32_t cb_prev = tt::CBIndex::c_18;  // MOVED: the CP earlier channel tiles of the row
constexpr uint32_t cb_bias = tt::CBIndex::c_19;  // EXTRA 1 / 2: row-replicated bias tiles, resident
constexpr uint32_t cb_mask = tt::CBIndex::c_20;  // EXTRA 4: the block's Nt mask tiles
constexpr uint32_t NBIAS = (EXTRA & 1) + ((EXTRA >> 1) & 1);
// T2_PSIG (trimul_tail.T2_PSIG, the plain form): the gate sigmoid leaves the math thread. After each GEMM section the
// same g tiles are copied to DST and the packer thread runs the polynomial on the dest half it holds and packs the
// result float32 to c_26, while the FPU computes the next GEMM section (trimul_in_t1's T1_PSIG pattern). The epilogue
// multiplies p by c_26 instead of copying g and running the sigmoid itself.
#ifdef T2_PSIG
constexpr bool PSIG = true;
constexpr uint32_t cb_sg = tt::CBIndex::c_26;    // sigmoid(g), float32, Mb * Nt
static_assert(!GATE && !FOLD && !EXTRA && !RNE && SIGPOLY, "T2_PSIG is the plain form with the polynomial sigmoid");
#else
constexpr bool PSIG = false;
#endif
// T2_GIN (trimul_tail.fused_tail_ln `gin`, lever trimul_t2_gin; the plain non-moved form): g is not read from DRAM but
// formed here byte for byte as trimul_in_t1 forms the g_out it no longer writes. layer_norm_in(z) from T1's own row
// statistics (c_29 mean, c_30 rstd, column 0, forwarded under T1_RSTD_OUT 2) by T1's stage chain: x - mean and * rstd
// and * gamma each packed float32, + beta packed bf16 into c_6; then xn @ Wg_out (resident after Wp in c_1) as one
// K block in k order through matmul_block at the kernel's fidelity, packed bf16 into c_5. z (c_7) is the tensor T1
// normalised; the epilogue pops it as before, so everything after c_5 is the plain form unchanged.
#ifdef T2_GIN
constexpr bool GIN = true;
static_assert(!GATE && !FOLD && !MOVED && !EXTRA && Kt == Nt, "T2_GIN is the plain non-moved form, K == N");
constexpr uint32_t cb_gin_w = tt::CBIndex::c_27;   // layer_norm_in gamma, Kt tiles, resident
constexpr uint32_t cb_gin_b = tt::CBIndex::c_28;   // layer_norm_in beta, Kt tiles, resident
constexpr uint32_t cb_mz = tt::CBIndex::c_29;      // z row means, fp32, Mb tiles a block (column 0)
constexpr uint32_t cb_rz = tt::CBIndex::c_30;      // z rsqrt(var + eps), fp32, Mb tiles a block (column 0)
#else
constexpr bool GIN = false;
#endif
#ifndef T2STATS
#define T2STATS 0
#endif
#ifdef T2_LN_BATCH
constexpr bool LN_BATCH = true;
static_assert(!GATE && !FOLD && !MOVED && !EXTRA && !T2STATS, "T2_LN_BATCH is the plain non-moved form");
#else
constexpr bool LN_BATCH = false;
#endif
// T2_RES32 (RFD4's float32 pair stream; not with FOLD or EXTRA): z (c_7) is float32, unpacked straight to DST
// (UnpackToDestFp32, set by the host) beside the update and added by the SFPU, so z + update is one float32
// rounding; the sum is packed float32 to c_2 (written over z) and bfloat16 to c_21 (over the trimul's input, the
// copy the next sublayer reads). Two tiles a group, the update in DST 0-1 and z in 2-3.
// T2_RNE (bfloat16 z, plain or GATE form; trimul_tail.RES_RNE): the same SFPU add with z unpacked from bfloat16 (exact),
// then one round to nearest-even before the pack. The FPU add (DEST_TO_SRCA) instead truncates the update into srcA
// and its bf16 sum breaks ties away from zero, an outward bias on every residual (state/opendde-v2/evidence/confshift.md).
#ifdef T2_RES32
constexpr uint32_t cb_copy = tt::CBIndex::c_21;
#endif
#if defined(T2_RES32) || defined(T2_RNE)
constexpr uint32_t G = 2;
static_assert(!FOLD && !EXTRA, "the SFPU residual add is the plain or GATE form");
#else
constexpr uint32_t G = 4;
#endif
// T2STATS (trimul_tail.fused_tail_ln `stats`, the stream16 form only): every output tile is also packed to c_22 in the
// output's format, i.e. z' as the next LayerNorm reads it; after the block, ln_prologue::row_stats forms each row
// tile's mean and rsqrt(var + eps) over its Nt tiles (scaler c_23 = the truncated-bf16 1/C trimul T1 uses, eps c_11,
// fp32 temporaries c_12..c_17, which the host sizes for max(Kt, Nt)), and both go to c_24 for the writer, as
// outer_residual OR_STATS does. Producer 2 of T1's forwarded statistics (state/spd-m-rfd4-2.md).
#ifndef T2STATS
#define T2STATS 0
#endif
#if T2STATS
static_assert(!FOLD && !EXTRA, "T2STATS is the plain or GATE form");
#ifdef T2_RES32
static_assert(false, "T2STATS is the stream16 form");
#endif
struct StCbs {
    static constexpr uint32_t Kt = Nt, x = tt::CBIndex::c_22, scaler = tt::CBIndex::c_23, eps = tt::CBIndex::c_11,
        mean = tt::CBIndex::c_12, var = tt::CBIndex::c_13, rstd = tt::CBIndex::c_14, xc = tt::CBIndex::c_16,
        tmp = tt::CBIndex::c_17;
};
constexpr uint32_t cb_st = tt::CBIndex::c_24;

// The row tile at the front of c_22: its statistics into c_24 (mean tile, then rstd tile, column 0), copied through
// srcA as outer_residual's forward_stats copies them.
ALWI void forward_stats() {
    ln_prologue::row_stats<StCbs, false>();
    cb_pop_front(StCbs::xc, StCbs::Kt);
    cb_pop_front(StCbs::x, StCbs::Kt);
    reconfig_data_format_srca(StCbs::mean);
    pack_reconfig_data_format(cb_st);
    copy_tile_to_dst_init_short(StCbs::mean);
    cb_reserve_back(cb_st, 2);
    tile_regs_acquire();
    copy_tile(StCbs::mean, 0, 0);
    copy_tile(StCbs::rstd, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_st);
    pack_tile(1, cb_st);
    tile_regs_release();
    cb_push_back(cb_st, 2);
    cb_pop_front(StCbs::mean, 1);
    cb_pop_front(StCbs::rstd, 1);
}
#endif

ALWI void sigmoid_bf16_tile(uint32_t idst) {
    MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(idst, (int)VectorMode::RC)));
}

// SBW bias tiles from c_19 (from tile `first`) into DST 0.., then back to the GEMM's configuration.
ALWI void bias_to_dst(uint32_t first, uint32_t cb_a) {
    reconfig_data_format_srca(cb_bias);
    copy_tile_to_dst_init_short(cb_bias);
    for (uint32_t i = 0; i < SBW; ++i) copy_tile(cb_bias, first + i, i);
    mm_block_init_short(cb_a, cb_w, false, SBW, 1, Kt);
    reconfig_data_format(cb_w, cb_a);
}

struct LnCbs {
    static constexpr uint32_t Kt = ::Kt, x = cb_x, gamma = cb_gamma, beta = cb_beta, scaler = cb_scaler,
        eps = cb_eps, mean = cb_mean, var = cb_var, rstd = cb_rstd, xc = cb_xc, tmp = cb_tmp;
};

// One 32-row tile of x (Kt tiles at the front of cb_x, popped) -> Kt bf16 tiles appended to cb_ln.
ALWI void layer_norm_row() {
    if constexpr (MOVED) {
        pack_reconfig_data_format(cb_x);
        cb_reserve_back(cb_x, Kt);
        if constexpr (CP > 0) {
            reconfig_data_format_srca(cb_prev);
            copy_tile_to_dst_init_short(cb_prev);
            cb_wait_front(cb_prev, CP);
            for (uint32_t t = 0; t < CP; ++t) {
                tile_regs_acquire();
                copy_tile(cb_prev, t, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, cb_x);
                tile_regs_release();
            }
            cb_pop_front(cb_prev, CP);
        }
        reconfig_data_format_srca(cb_in);
        transpose_wh_init_short(cb_in);
        for (uint32_t t = CP; t < Kt; ++t) {
            cb_wait_front(cb_in, 1);
            tile_regs_acquire();
            transpose_wh_tile(cb_in, 0, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_x);
            tile_regs_release();
            cb_pop_front(cb_in, 1);
        }
        cb_push_back(cb_x, Kt);
    }
    cb_reserve_back(cb_ln, Kt);
    if constexpr (ABL & 1) {
        cb_wait_front(cb_x, Kt);
        cb_pop_front(cb_x, Kt);
    } else {
        ln_prologue::layer_norm_row<LnCbs>(cb_ln, [](uint32_t) { pack_tile(0, cb_ln); });
    }
    cb_push_back(cb_ln, Kt);
}

// FOLD: rstd of row tile mi of the Mb * Kt x tiles at the front of cb_x (not popped), appended to cb_rstd.
ALWI void fold_rstd_row(uint32_t mi) {
    const uint32_t x0 = mi * Kt;
    reconfig_data_format(cb_x, cb_scaler);                      // mean
    pack_reconfig_data_format(cb_mean);
    cb_reserve_back(cb_mean, 1);
    tile_regs_acquire();
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_x, cb_scaler, cb_mean);
    for (uint32_t i = 0; i < Kt; ++i) reduce_tile<REDUCE_OP, REDUCE_DIM, true>(cb_x, cb_scaler, x0 + i, 0, 0);
    reduce_uninit<true>();
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_mean);
    tile_regs_release();
    cb_push_back(cb_mean, 1);
    reconfig_data_format(cb_x, cb_x);                           // x^2
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_x, cb_x);
    cb_reserve_back(cb_tmp, Kt);
    for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4 && i0 + j < Kt; ++j) mul_tiles(cb_x, cb_x, x0 + i0 + j, x0 + i0 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4 && i0 + j < Kt; ++j) pack_tile(j, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, Kt);
    ln_prologue::row_mean<LnCbs>(cb_tmp, cb_var, true);         // E[x^2]
    cb_wait_front(cb_mean, 1);                                  // rstd = rsqrt(E[x^2] - mean^2 + eps)
    cb_wait_front(cb_var, 1);
    reconfig_data_format(cb_mean, cb_mean);
    pack_reconfig_data_format(cb_rstd);
    cb_reserve_back(cb_rstd, 1);
    tile_regs_acquire();
    mul_tiles_init(cb_mean, cb_mean);
    mul_tiles(cb_mean, cb_mean, 0, 0, 0);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWSUB, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_var, 0, 0);
    binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps);
    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_eps, 0, 0);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rstd);
    tile_regs_release();
    cb_push_back(cb_rstd, 1);
    cb_pop_front(cb_mean, 1);
    cb_pop_front(cb_var, 1);
}

#ifdef T2_PSIG
template <uint32_t CNT = SBW>
ALWI void psig_pack_block(uint32_t g0, bool do_init) {
    cb_reserve_back(cb_sg, CNT);
    tile_regs_acquire();
    reconfig_data_format_srca(cb_g);
    copy_tile_to_dst_init_short(cb_g);
    for (uint32_t i = 0; i < CNT; ++i) copy_tile(cb_g, g0 + i, i);
    tile_regs_commit();
    PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                     semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    if constexpr (!(ABL & 16)) {
        if constexpr (SIGPOLY == 3) {
            if (do_init) sigmoid_lut2_init_pack();
            sigmoid_lut2_tiles_pack_nostall<CNT>(0);
        } else {
            if (do_init) sigmoid_poly_pack_init<SIGPOLY>();
            sigmoid_poly_tiles_pack_nostall<SIGPOLY, CNT, false>(0);
        }
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_reconfig_data_format(cb_sg);
    for (uint32_t i = 0; i < CNT; ++i) pack_tile(i, cb_sg);
    tile_regs_release();
    cb_push_back(cb_sg, CNT);
}
#endif

#ifdef T2_GIN
// One row tile's `x op b` over Kt tiles, as ln_prologue::stage issues it, with the a / b tiles at offsets: a tile
// a0 + i, b tile b0 (COL) or i (ROW), packed in i order to `out`.
template <ln_prologue::Op OP>
ALWI void gin_stage(uint32_t a, uint32_t a0, uint32_t b, uint32_t b0, uint32_t out) {
    reconfig_data_format(a, b);
    pack_reconfig_data_format(out);
    if constexpr (OP == ln_prologue::SUB_COL) sub_bcast_cols_init_short(a, b);
    if constexpr (OP == ln_prologue::MUL_COL) {
        mul_bcast_cols_init_short(a, b);
        ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(a, b);
    }
    if constexpr (OP == ln_prologue::MUL_ROW) {
        mul_bcast_rows_init_short(a, b);
        ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(a, b);
    }
    cb_reserve_back(out, Kt);
    for (uint32_t i = 0; i < Kt; ++i) {
        tile_regs_acquire();
        if constexpr (OP == ln_prologue::SUB_COL) sub_tiles_bcast_cols(a, b, a0 + i, b0, 0);
        if constexpr (OP == ln_prologue::MUL_COL) ln_prologue::mul<BroadcastType::COL, LN_CFID>(a, b, a0 + i, b0, 0);
        if constexpr (OP == ln_prologue::MUL_ROW) ln_prologue::mul<BroadcastType::ROW, LN_GFID>(a, b, a0 + i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out);
        tile_regs_release();
    }
    cb_push_back(out, Kt);
}

// The chained form (T2_GIN 2): the four stages on one row tile's Kt tiles in one dest acquire, each later stage
// taking the running value from DST into srcA (DEST_TO_SRCA) instead of through a packed fp32 tile, the second
// operand unpacked into srcB with the stage's broadcast as before.
template <EltwiseBinaryType OP, BroadcastType B, MathFidelity F>
ALWI void gin_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<B, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<OP, B, F, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false)));
}

template <EltwiseBinaryType OP, BroadcastType B, MathFidelity F>
ALWI void gin_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<B, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<OP, B, DST_ACCUM_MODE, F, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(idst, true)));
}

// The block's g (Mb * Nt bf16 tiles) into cb_g from the Mb row tiles of z at the front of cb_z (not popped).
ALWI void gin_block() {
    constexpr uint32_t blk = Mb * Nt;
    cb_wait_front(cb_z, blk);
    cb_wait_front(cb_mz, Mb);
    cb_wait_front(cb_rz, Mb);
#if T2_GIN == 3
    // Timing-only ceiling (NOT exact, never served by default): skip LN_in, g = z @ Wg_out.
    constexpr uint32_t cb_ga = cb_z;
    cb_pop_front(cb_mz, Mb);
    cb_pop_front(cb_rz, Mb);
#else
    constexpr uint32_t cb_ga = cb_xb;
    cb_reserve_back(cb_xb, Mb * Kt);
#if T2_GIN == 2
    static_assert(Kt <= 4, "one row tile in a half-sync fp32 dest");
    pack_reconfig_data_format(cb_xb);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        tile_regs_acquire();
        reconfig_data_format(cb_z, cb_mz);
        sub_bcast_cols_init_short(cb_z, cb_mz);
        for (uint32_t i = 0; i < Kt; ++i) sub_tiles_bcast_cols(cb_z, cb_mz, mi * Kt + i, mi, i);     // z - mean
        reconfig_data_format_srcb(cb_rz);
        gin_dest_init<ELWMUL, BroadcastType::COL, LN_CFID>(cb_rz);
        for (uint32_t i = 0; i < Kt; ++i) gin_dest<ELWMUL, BroadcastType::COL, LN_CFID>(cb_rz, mi, i);  // * rstd
        reconfig_data_format_srcb(cb_gin_w);
        gin_dest_init<ELWMUL, BroadcastType::ROW, LN_GFID>(cb_gin_w);
        for (uint32_t i = 0; i < Kt; ++i) gin_dest<ELWMUL, BroadcastType::ROW, LN_GFID>(cb_gin_w, i, i); // * gamma
        gin_dest_init<ELWADD, BroadcastType::ROW, LN_GFID>(cb_gin_b);
        for (uint32_t i = 0; i < Kt; ++i) gin_dest<ELWADD, BroadcastType::ROW, LN_GFID>(cb_gin_b, i, i); // + beta
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Kt; ++i) pack_tile(i, cb_xb);
        tile_regs_release();
    }
#else
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        gin_stage<ln_prologue::SUB_COL>(cb_z, mi * Kt, cb_mz, mi, cb_xc);      // xc = z - mean
        cb_wait_front(cb_xc, Kt);
        gin_stage<ln_prologue::MUL_COL>(cb_xc, 0, cb_rz, mi, cb_tmp);         // * rstd
        cb_pop_front(cb_xc, Kt);
        cb_wait_front(cb_tmp, Kt);
        gin_stage<ln_prologue::MUL_ROW>(cb_tmp, 0, cb_gin_w, 0, cb_xc);       // * gamma
        cb_pop_front(cb_tmp, Kt);
        cb_wait_front(cb_xc, Kt);
        reconfig_data_format(cb_xc, cb_gin_b);                                 // + beta, bf16
        pack_reconfig_data_format(cb_xb);
        add_bcast_rows_init_short(cb_xc, cb_gin_b);
        for (uint32_t i = 0; i < Kt; ++i) {
            tile_regs_acquire();
            add_tiles_bcast_rows(cb_xc, cb_gin_b, i, i, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xb);
            tile_regs_release();
        }
        cb_pop_front(cb_xc, Kt);
    }
#endif
    cb_push_back(cb_xb, Mb * Kt);
    cb_pop_front(cb_mz, Mb);
    cb_pop_front(cb_rz, Mb);
    cb_wait_front(cb_xb, Mb * Kt);
#endif
                                                                               // g = xn @ Wg_out
    mm_block_init_short(cb_ga, cb_w, false, Nt, 1, Kt);
    reconfig_data_format(cb_w, cb_ga);
    pack_reconfig_data_format(cb_g);
    cb_reserve_back(cb_g, blk);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        tile_regs_acquire();
        uint32_t i0 = mi * Kt;
        uint32_t i1 = Kt * Nt;
        for (uint32_t k = 0; k < Kt; ++k, ++i0, i1 += Nt) matmul_block(cb_ga, cb_w, i0, i1, 0, false, Nt, 1, Kt);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Nt; ++i) pack_tile(i, cb_g);
        tile_regs_release();
    }
    cb_push_back(cb_g, blk);
#if T2_GIN != 3
    cb_pop_front(cb_xb, Mb * Kt);
#endif
}
#endif

#ifdef T2_LN_BATCH
// Batched LayerNorm across all Mb rows of a block: 4-phase stage-major with 4-tile DST acquires (bit-exact with
// ln_prologue::layer_norm_row).
ALWI void layer_norm_block_batched() {
    constexpr uint32_t MK = Mb * Kt;
    cb_reserve_back(cb_ln, MK);
    if constexpr (ABL & 1) {
        cb_wait_front(cb_x, MK);
        cb_pop_front(cb_x, MK);
        cb_push_back(cb_ln, MK);
        return;
    }
    // Phase 1: row means for all Mb rows (up to 4 rows per DST acquire).
    cb_wait_front(cb_x, MK);
    reconfig_data_format(cb_x, cb_scaler);
    pack_reconfig_data_format(cb_mean);
    cb_reserve_back(cb_mean, Mb);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_x, cb_scaler, cb_mean);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t m0 = 0; m0 < Mb; m0 += 4) {
        const uint32_t nm = Mb - m0 < 4 ? Mb - m0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < nm; ++j) {
            const uint32_t base = (m0 + j) * Kt;
            for (uint32_t i = 0; i < Kt; ++i) {
                MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
                    cb_x, cb_scaler, j)));
                UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_x, cb_scaler, base + i, 0)));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nm; ++j) pack_tile(j, cb_mean);
        tile_regs_release();
    }
    reduce_uninit<true>();
    cb_push_back(cb_mean, Mb);

    // Phase 2: xc = x - mean across all Mb rows (BLK = 4).
    cb_wait_front(cb_mean, Mb);
    reconfig_data_format(cb_x, cb_mean);
    pack_reconfig_data_format(cb_xc);
    sub_bcast_cols_init_short(cb_x, cb_mean);
    cb_reserve_back(cb_xc, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) sub_tiles_bcast_cols(cb_x, cb_mean, mi * Kt + i0 + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, MK);
    cb_pop_front(cb_x, MK);
    cb_pop_front(cb_mean, Mb);

    // Phase 3: tmp = xc^2, var = row_mean(tmp), rstd = rsqrt(var + eps) for all Mb rows.
    cb_wait_front(cb_xc, MK);
    reconfig_data_format(cb_xc, cb_xc);
    pack_reconfig_data_format(cb_tmp);
    mul_tiles_init(cb_xc, cb_xc);
    ln_prologue::mul_math_init<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc);
    cb_reserve_back(cb_tmp, MK);
    for (uint32_t t0 = 0; t0 < MK; t0 += 4) {
        const uint32_t n = MK - t0 < 4 ? MK - t0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < n; ++j)
            ln_prologue::mul<BroadcastType::NONE, LN_QFID>(cb_xc, cb_xc, t0 + j, t0 + j, j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_tmp);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, MK);

    cb_wait_front(cb_tmp, MK);
    reconfig_data_format(cb_tmp, cb_scaler);
    pack_reconfig_data_format(cb_var);
    cb_reserve_back(cb_var, Mb);
    reduce_init<REDUCE_OP, REDUCE_DIM, true>(cb_tmp, cb_scaler, cb_var);
    MATH((llk_math_reduce_init<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, true>()));
    for (uint32_t m0 = 0; m0 < Mb; m0 += 4) {
        const uint32_t nm = Mb - m0 < 4 ? Mb - m0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < nm; ++j) {
            const uint32_t base = (m0 + j) * Kt;
            for (uint32_t i = 0; i < Kt; ++i) {
                MATH((llk_math_reduce<REDUCE_OP, REDUCE_DIM, DST_ACCUM_MODE, LN_RFID, false, true>(
                    cb_tmp, cb_scaler, j)));
                UNPACK((llk_unpack_AB_reduce<REDUCE_OP, REDUCE_DIM>(cb_tmp, cb_scaler, base + i, 0)));
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nm; ++j) pack_tile(j, cb_var);
        tile_regs_release();
    }
    reduce_uninit<true>();
    cb_push_back(cb_var, Mb);
    cb_pop_front(cb_tmp, MK);

    cb_wait_front(cb_var, Mb);
    reconfig_data_format(cb_var, cb_eps);
    pack_reconfig_data_format(cb_rstd);
    add_tiles_init(cb_var, cb_eps);
    cb_reserve_back(cb_rstd, Mb);
    for (uint32_t m0 = 0; m0 < Mb; m0 += 4) {
        const uint32_t nm = Mb - m0 < 4 ? Mb - m0 : 4;
        tile_regs_acquire();
        for (uint32_t j = 0; j < nm; ++j) add_tiles(cb_var, cb_eps, m0 + j, 0, j);
        rsqrt_tile_init();
        for (uint32_t j = 0; j < nm; ++j) rsqrt_tile(j);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < nm; ++j) pack_tile(j, cb_rstd);
        tile_regs_release();
    }
    cb_push_back(cb_rstd, Mb);
    cb_pop_front(cb_var, Mb);
    cb_wait_front(cb_rstd, Mb);

    // Phase 4: cb_ln = (xc * rstd) * gamma + beta (all BLK = 4).
    reconfig_data_format(cb_xc, cb_rstd);
    pack_reconfig_data_format(cb_tmp);
    mul_bcast_cols_init_short(cb_xc, cb_rstd);
    ln_prologue::mul_math_init<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd);
    cb_reserve_back(cb_tmp, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j)
                ln_prologue::mul<BroadcastType::COL, LN_CFID>(cb_xc, cb_rstd, mi * Kt + i0 + j, mi, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_tmp);
            tile_regs_release();
        }
    }
    cb_push_back(cb_tmp, MK);
    cb_pop_front(cb_xc, MK);
    cb_pop_front(cb_rstd, Mb);

    cb_wait_front(cb_tmp, MK);
    reconfig_data_format(cb_tmp, cb_gamma);
    pack_reconfig_data_format(cb_xc);
    mul_bcast_rows_init_short(cb_tmp, cb_gamma);
    ln_prologue::mul_math_init<BroadcastType::ROW, LN_GFID>(cb_tmp, cb_gamma);
    cb_reserve_back(cb_xc, MK);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j)
                ln_prologue::mul<BroadcastType::ROW, LN_GFID>(cb_tmp, cb_gamma, mi * Kt + i0 + j, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_xc);
            tile_regs_release();
        }
    }
    cb_push_back(cb_xc, MK);
    cb_pop_front(cb_tmp, MK);

    cb_wait_front(cb_xc, MK);
    reconfig_data_format(cb_xc, cb_beta);
    pack_reconfig_data_format(cb_ln);
    add_bcast_rows_init_short(cb_xc, cb_beta);
    for (uint32_t mi = 0; mi < Mb; ++mi) {
        for (uint32_t i0 = 0; i0 < Kt; i0 += 4) {
            const uint32_t n = Kt - i0 < 4 ? Kt - i0 : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) add_tiles_bcast_rows(cb_xc, cb_beta, mi * Kt + i0 + j, i0 + j, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_ln);
            tile_regs_release();
        }
    }
    cb_push_back(cb_ln, MK);
    cb_pop_front(cb_xc, MK);
}
#endif

void kernel_main() {
    const uint32_t nblocks = get_arg_val<uint32_t>(0);
    constexpr uint32_t blk = Mb * Nt;

    mm_init(cb_ln, cb_w, cb_p);
#ifdef T2_PSIG
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));   // the packer thread's SFPU address modes
#endif
    cb_wait_front(cb_w, (1 + (GATE || GIN)) * Kt * Nt);
    cb_wait_front(cb_gamma, Kt);
    cb_wait_front(cb_beta, Kt);
#ifdef T2_GIN
    cb_wait_front(cb_gin_w, Kt);
    cb_wait_front(cb_gin_b, Kt);
#endif
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    if constexpr (NBIAS > 0) cb_wait_front(cb_bias, NBIAS * Nt);

    for (uint32_t b = 0; b < nblocks; ++b) {
        // 1. LayerNorm prologue, row tile by row tile (FOLD: rstd only; T2_LN_BATCH: stage-major over Mb rows).
        constexpr uint32_t cb_a = FOLD ? cb_x : cb_ln;
        if constexpr (FOLD) {
            cb_wait_front(cb_x, Mb * Kt);
            for (uint32_t mi = 0; mi < Mb; ++mi) fold_rstd_row(mi);
        } else {
#ifdef T2_LN_BATCH
            layer_norm_block_batched();
#else
            for (uint32_t mi = 0; mi < Mb; ++mi) {
                layer_norm_row();
            }
#endif
        }
#ifdef T2_GIN
        gin_block();
#endif

        // 2. p = x_norm @ Wp (FOLD: x @ Wc), one K block accumulated in DST in k order, packed to bf16.
        cb_wait_front(cb_a, Mb * Kt);
        cb_reserve_back(cb_p, blk);
#ifdef T2_PSIG
        cb_wait_front(cb_g, blk);
#endif
        mm_fid::block_init_short<MM_FID>(cb_a, cb_w, SBW, 1, Kt);
        reconfig_data_format(cb_w, cb_a);
        pack_reconfig_data_format(cb_p);
        for (uint32_t pm = 0, mi = 0; pm < ((ABL & 2) && !PSIG ? 0 : (ABL & 64) ? 2 * Mb : Mb); ++pm, mi = pm % Mb) {
            for (uint32_t n0 = 0; n0 < Nt; n0 += SBW) {
#if defined(T2_PSIG) && defined(T2_PSIG_FIRST)
                // Copy g to DST first so the packer's nostall sigmoid overlaps this section's p GEMM.
                // Under ABL & 64 (compute-only bench), pm runs 2*Mb times; only pack cb_sg on the first Mb rows.
                if (pm < Mb) psig_pack_block<SBW>(mi * Nt + n0, pm == 0 && n0 == 0);
                mm_fid::block_init_short<MM_FID>(cb_a, cb_w, SBW, 1, Kt);
                reconfig_data_format(cb_w, cb_a);
                pack_reconfig_data_format(cb_p);
                if constexpr (!(ABL & 2)) {
                    tile_regs_acquire();
                    if constexpr (EXTRA & 1) bias_to_dst(n0, cb_ln);
                    uint32_t i0 = mi * Kt;
                    uint32_t i1 = n0;
                    for (uint32_t k = 0; k < Kt; ++k) {
                        mm_fid::block<MM_FID>(cb_a, cb_w, i0, i1, 0, SBW, 1, Kt);
                        i0++;
                        i1 += Nt;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, cb_p, mi * Nt + n0 + i);
                    tile_regs_release();
                }
#else
                if constexpr (!(ABL & 2)) {
                    tile_regs_acquire();
                    if constexpr (EXTRA & 1) bias_to_dst(n0, cb_ln);
                    uint32_t i0 = mi * Kt;
                    uint32_t i1 = n0;
                    for (uint32_t k = 0; k < Kt; ++k) {
                        mm_fid::block<MM_FID>(cb_a, cb_w, i0, i1, 0, SBW, 1, Kt);
                        i0++;
                        i1 += Nt;
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, cb_p, mi * Nt + n0 + i);
                    tile_regs_release();
                }
#ifdef T2_PSIG
                // g of the same tiles to DST; the packer's nostall SFPU runs beside the next GEMM section.
                if (pm < Mb) psig_pack_block<SBW>(mi * Nt + n0, pm == 0 && n0 == 0);
                mm_fid::block_init_short<MM_FID>(cb_a, cb_w, SBW, 1, Kt);
                reconfig_data_format(cb_w, cb_a);
                pack_reconfig_data_format(cb_p);
#endif
#endif
            }
        }
        cb_push_back(cb_p, blk);
#ifdef T2_PSIG
        cb_wait_front(cb_sg, blk);
#endif
        cb_pop_front(cb_a, Mb * Kt);

        // 2b (GATE). g = sigmoid(xb @ Wg), the sigmoid in DST before the pack. Its init follows the
        // GEMM init: the prologue's rsqrt init reprograms the SFPU every block.
        if constexpr (GATE) {
            mm_block_init_short(cb_xb, cb_w, false, SBW, 1, Kt);
            reconfig_data_format(cb_w, cb_xb);
            pack_reconfig_data_format(cb_g);
            sigmoid_tile_init();
            cb_wait_front(cb_xb, Mb * Kt);
            cb_reserve_back(cb_g, blk);
            for (uint32_t mi = 0; mi < ((ABL & 4) ? 0 : Mb); ++mi) {
                for (uint32_t n0 = 0; n0 < Nt; n0 += SBW) {
                    tile_regs_acquire();
                    if constexpr (EXTRA & 2) {
                        bias_to_dst((EXTRA & 1) * Nt + n0, cb_xb);
                        sigmoid_tile_init();
                    }
                    uint32_t i0 = mi * Kt;
                    uint32_t i1 = Kt * Nt + n0;
                    for (uint32_t k = 0; k < Kt; ++k) {
                        matmul_block(cb_xb, cb_w, i0, i1, 0, false, SBW, 1, Kt);
                        i0++;
                        i1 += Nt;
                    }
                    for (uint32_t i = 0; i < SBW; ++i) {
                        if constexpr (SIGPOLY == 3) {
                            if (i == 0) sigmoid_lut2_init();
                            sigmoid_lut2_tile_noinit(i);
                        } else if constexpr (SIGPOLY) {
                            sigmoid_poly_tile<SIGPOLY>(i);
                        } else {
                            sigmoid_bf16_tile(i);
                        }
                    }
                    if constexpr (RNE & 2) {
                        for (uint32_t i = 0; i < SBW; ++i) round_bf16_rne_tile(i);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t i = 0; i < SBW; ++i) pack_tile<true>(i, cb_g, mi * Nt + n0 + i);
                    tile_regs_release();
                }
            }
            cb_push_back(cb_g, blk);
            cb_pop_front(cb_xb, Mb * Kt);
        }

        // 3 + 4. out = z + p * sigmoid(g). The sigmoid is re-initialised every block: the
        // prologue's rsqrt init reprograms the SFPU.
        cb_wait_front(cb_p, blk);
        cb_wait_front(cb_g, blk);
        cb_wait_front(cb_z, blk);
        if constexpr (EXTRA & 4) cb_wait_front(cb_mask, Nt);
        cb_reserve_back(cb_out, blk);
#ifdef T2_RES32
        cb_reserve_back(cb_copy, blk);
#endif
#if T2STATS
        cb_reserve_back(StCbs::x, blk);
#endif
        // Under T2_PSIG the math thread leaves the SFPU alone here: the packer may still be on the block's last sigmoid.
        if constexpr (!PSIG) {
            sigmoid_tile_init();
            if constexpr (SIGPOLY == 3 && !GATE && !(ABL & 16)) sigmoid_lut2_init();
            else if constexpr (SIGPOLY && !GATE && !(ABL & 16)) sigmoid_poly_init<SIGPOLY>();
        }
        pack_reconfig_data_format(cb_out);
        if constexpr (FOLD) cb_wait_front(cb_rstd, Mb);
        for (uint32_t t0 = 0; t0 < ((ABL & 8) ? 0 : blk); t0 += G) {
            tile_regs_acquire();
#if defined(T2_RES32) || defined(T2_RNE)
            if constexpr (!PSIG) {
                sigmoid_tile_init();    // the SFPU add below reprograms it
                if constexpr (SIGPOLY == 3 && !GATE && !(ABL & 16)) sigmoid_lut2_init();
                else if constexpr (SIGPOLY && !GATE && !(ABL & 16)) sigmoid_poly_init<SIGPOLY>();
            }
#endif
            if constexpr (FOLD) {
                // DST = p * rstd + bias, then * g below in the same DST (g is already a sigmoid under GATE).
                reconfig_data_format(cb_p, cb_rstd);
                mul_bcast_cols_init_short(cb_p, cb_rstd);
                for (uint32_t i = 0; i < 4; ++i) mul_tiles_bcast_cols(cb_p, cb_rstd, t0 + i, (t0 + i) / Nt, i);
                reconfig_data_format(cb_beta, cb_beta);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_beta);
                for (uint32_t i = 0; i < 4; ++i)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                        cb_beta, (t0 + i) % Nt, i);
                reconfig_data_format(cb_g, cb_g);
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                    cb_g);
                for (uint32_t i = 0; i < 4; ++i)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_g, t0 + i, i);
            } else {
#ifdef T2_PSIG
            reconfig_data_format(cb_p, cb_sg);
            mul_tiles_init(cb_p, cb_sg);
            for (uint32_t i = 0; i < G; ++i) mul_tiles(cb_p, cb_sg, t0 + i, t0 + i, i);
            reconfig_data_format_srcb(cb_z);
#else
            reconfig_data_format_srca(cb_g);
            copy_tile_to_dst_init_short(cb_g);
            for (uint32_t i = 0; i < G; ++i) copy_tile(cb_g, t0 + i, i);
            if constexpr (!GATE && !(ABL & 16)) {
                for (uint32_t i = 0; i < G; ++i) {
                    if constexpr (SIGPOLY == 3) sigmoid_lut2_tile_noinit(i);
                    else if constexpr (SIGPOLY) sigmoid_poly_tile_noinit<SIGPOLY>(i);
                    else sigmoid_bf16_tile(i);
                }
            }
            reconfig_data_format(cb_p, cb_p);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                cb_p);
            for (uint32_t i = 0; i < G; ++i)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                    cb_p, t0 + i, i);
#endif
            }
            if constexpr (FOLD) reconfig_data_format(cb_z, cb_z);
            if constexpr (RNE & 4) {
                for (uint32_t i = 0; i < G; ++i) round_bf16_rne_tile(i);
            }
            if constexpr (EXTRA & 4) {
                binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                    cb_mask);
                for (uint32_t i = 0; i < G; ++i)
                    binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                        cb_mask, (t0 + i) % Nt, i);
                if constexpr (RNE & 4) {
                    for (uint32_t i = 0; i < G; ++i) round_bf16_rne_tile(i);
                }
            }
#if defined(T2_RES32) || defined(T2_RNE)
            reconfig_data_format_srca(cb_z);
            copy_tile_to_dst_init_short(cb_z);
            for (uint32_t i = 0; i < G; ++i) copy_tile(cb_z, t0 + i, G + i);
            add_binary_tile_init();
            for (uint32_t i = 0; i < G; ++i) add_binary_tile(i, G + i, i);
#ifdef T2_RNE
            for (uint32_t i = 0; i < G; ++i) round_bf16_rne_tile(i);
#endif
#else
#ifdef T2_Z8
            reconfig_data_format_srcb(cb_z);    // a bfp8 z (pair_bfp8z) unpacks into srcB in its own format
#endif
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                cb_z);
            for (uint32_t i = 0; i < G; ++i)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWADD, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    cb_z, t0 + i, i);
            if constexpr (RNE & 1) {
                for (uint32_t i = 0; i < G; ++i) round_bf16_rne_tile(i);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
#ifdef T2_RES32
            pack_reconfig_data_format(cb_out);
            for (uint32_t i = 0; i < G; ++i) pack_tile(i, cb_out);
            pack_reconfig_data_format(cb_copy);
            for (uint32_t i = 0; i < G; ++i) pack_tile(i, cb_copy);
#else
            for (uint32_t i = 0; i < G; ++i) pack_tile(i, cb_out);
#if T2STATS
            for (uint32_t i = 0; i < G; ++i) pack_tile(i, StCbs::x);   // c_22 has c_2's format
#endif
#endif
            tile_regs_release();
        }
        cb_push_back(cb_out, blk);
#ifdef T2_RES32
        cb_push_back(cb_copy, blk);
#endif
        cb_pop_front(cb_p, blk);
        cb_pop_front(cb_g, blk);
        cb_pop_front(cb_z, blk);
#ifdef T2_PSIG
        cb_pop_front(cb_sg, blk);
#endif
        if constexpr (EXTRA & 4) cb_pop_front(cb_mask, Nt);
        if constexpr (FOLD) cb_pop_front(cb_rstd, Mb);
#if T2STATS
        cb_push_back(StCbs::x, blk);
        for (uint32_t mi = 0; mi < Mb; ++mi) forward_stats();
#endif
    }
}
