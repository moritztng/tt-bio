// SPDX-License-Identifier: Apache-2.0
//
// pair_swiglu_ws: fc3(silu(x @ w1) * (x @ w2)) for one 32-row tile at a time, weights resident in L1.
//
// Per row tile, for each group of SW hidden tiles: fc1 group -> silu -> c_3 (gate); fc2 group, times the gate in
// dest (dest reused as srcB, as kernels/fc12g does) -> c_4 (hidden). With all NH hidden tiles of the row in c_4,
// fc3 accumulates the CT output tiles in dest and packs them to c_16. x is read once, the output written once,
// and fc1/fc2/the product never leave the core.
//
// The gate, the hidden and the output are bf16; x and the weights are bf16 or bfp8, each CB in its own format, and
// srcA / srcB are reconfigured at every phase change. SW = 4 hidden tiles per fc1/fc2 pass, fc3 in groups of 4 output tiles
// (one fp32 dest half each), so c_z = 256 (CT = 8) runs two fc3 groups per row tile.
// WS_NO_{FC12,SILU,GATE,FC3,LN} drop one phase for time attribution only (perf/spd_fastmode/ws_attr.py,
// perf/opendde_v2/hsplit2/attr.py), on the math-thread and the WS_PACK_SILU paths alike; the output is then wrong by design. No production call sets them.
// WS_RNE (not with WS_PACK_SILU): fc2's fp32 result is rounded to bf16 nearest-even in dest before the gate multiply
// moves it to srcB, where the FPU reads it truncated. ttnn's linear rounds a2 before its multiply, so this matches the
// four-program path (atom_ws; float64 test). The packs already round on Blackhole: rounding before them changed nothing.
// WS_LN (the `ws_ln` lever): the caller's LayerNorm runs here instead, per row tile, from the raw x in c_5 into
// c_0 (kernels/common/ln_prologue.hpp, shared with trimul T1/T2), so the normalised x never goes to DRAM.
// WS_RMS with it: the norm is an RMSNorm (RFdiffusion3's pair Transition); the beta CB is loaded and unused.
// WS_L1ACC (the `ws_l1acc` lever): every matmul sums at most KC K tiles in dest and the packer adds the chunks into the
// fp32 c_19, which then comes back into dest by a copy (no accumulation) for the silu, the gate multiply or the bf16
// pack. On Wormhole an fp32 dest summing all of K writes exact +-1 / 2 / 4 into ~1e-8 of the outputs (dest_guard.py).
// WS_RESID (the `ws_resid` lever): fc3's fp32 dest is seeded with the residual's row tiles from c_20 (an exact copy)
// and fc3 accumulates on top, so z + t is rounded to bf16 once, by the pack; the writer puts it back over z. The
// transition's `z + t` and the hidden-chunk sum then cost no add pass over the pair. (Adding after fc3 with dest
// reused as srcA truncates t to srcA's bf16 first: rel_rms 0.0037 -> 0.0046 at c 256.)
// WS_RESID2: the seed is c_20 + c_24 (z and the chained partial of the earlier hidden chunks), added by the FPU into
// the fp32 dest, so z + partial + t is rounded once and the transition's residual add is not a pass of its own.
// WS_RES_X (with WS_LN and WS_RESID, the residual being x itself: `ws_ln_resid`): the seed is the raw x row the
// prologue already holds in c_5, kept there until fc3 is done, so c_20 and the reader's second read of x go. Same
// values as the c_20 copy: bit-identical, one row tile of L1 less.
// WS_RELU (AF2's Transition): fc3(relu(x @ w1 + b1)) + b3. c_1 holds w1 alone and there is no gate; each bias is a
// CB of tiles whose 32 rows all carry the vector (c_21 = b1, NH tiles; c_22 = b3, CT tiles), copied into dest as the
// seed its matmul accumulates on, so the bias costs no pass and is summed in fp32 with the products.
// WS_RES32 (with WS_RELU and WS_RESID; RFD4's float32 pair stream): the residual c_20 is float32, unpacked straight to
// dest (UnpackToDestFp32, set by the host) beside fc3's unrounded fp32 result and added by the SFPU, so z + t is one
// float32 rounding; the sum is packed twice, float32 to c_16 (written over z) and bfloat16 to c_25 (written over x,
// the copy the next sublayer reads). Four dest slots a group, so fc3 runs two output tiles at a time.
// WS_RES_NOCOPY (with WS_RES32; RFD4's bfloat16 pair stream, `pair_bf16z`): c_20 and c_16 are bfloat16 and the residual
// is x itself, so the sum is rounded once to bfloat16 and written over x; there is no copy (c_25 is not built).
// WS_Z8 (with WS_RES_NOCOPY; `pair_bfp8z`): x, c_5, c_20 and c_16 are bfloat8_b, the sum packed straight into it; the
// packer goes back to the bf16 hidden's format after each output group.
// WS_PB (with WS_RES_NOCOPY; `pair_relu(pb=...)`): the attention pair biases of the next blocks from the z'
// this program writes, as kernels/pair_bias_rms computes them from z' read back, so that z' read goes. fc3's output
// tiles are also packed to c_6 (c_16's format); per row tile i of a (b, ib, jb) group: sq = z'^2 (c_28), P = W^T @
// z'^T, S = ONES @ sq^T, P *= rsqrt(S / C + eps), packed to c_30: row h of P is row i of head h's bias tile, which the
// writer scatters there. W^T is c_7, the ones tile c_15. Same ops in the same order as pair_bias_rms with ROWS = 1, so
// the biases equal rms_pair_bias(z') bit for bit.
// WS_HS_FIRST / WS_HS_OUT32 (`pair_swiglu_hsplit`: a group of cores, one hidden chunk each, the float32 partial passed
// core to core; dataflow in hs_reader.cpp / hs_writer.cpp). OUT32 packs fc3's fp32 dest unrounded into a float32 c_16
// for the next core. The first core (WS_LN + WS_RES_X: seeded with the raw x) pops each normed row only after its
// writer's token in c_29 says the row was relayed. Later cores take the partial as WS_RESID + WS_RES32 + WS_RES_NOCOPY
// (float32 c_20 unpacked to dest, SFPU add); the last one packs bf16, the transition's only rounding.
// WS_HS_SEED (`ws_hsplit_seed`, in place of WS_RES32 on the later cores): the float32 partial is unpacked into dest
// first and fc3 accumulates on it, so fc3 runs four output tiles a pass (RES32 needs four dest slots for two) and
// there is no SFPU add. The same float32 sum in another order: not bit-identical.
// WS_GRES (with WS_RESID + WS_RES32; Protenix's atom transition, `atom_gres`): the gated residual `z + t * g`. fc3
// runs from zero, the float32 gate row tiles of c_31 (unpacked to dest, as the residual) multiply its unrounded fp32
// result on the SFPU, then the residual is added as under WS_RES32: one float32 rounding each, as ttnn's fp32
// addcmul. The sum is written over z only (no bf16 copy). The FPU multiply would read t through srcB truncated.
// WS_RELU_BW (that Transition's backward to its normed input): ((x @ w1 + b1 > 0) * (dy @ w2t)) @ w3 with w12 =
// [w1 | w2^T] and w3 = w1^T, the SwiGLU program with b1 seeding fc1, a step function for the silu, and fc2 reading
// the cotangent dy (c_23, KT tiles a row) instead of x. The hidden pre-activation is recomputed, never stored.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/comp.h"
#if defined(WS_RES32) || defined(WS_PB)
#include "api/compute/eltwise_binary_sfpu.h"
#endif
#ifdef WS_PB
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#endif

#if defined(WS_PACK_SILU) && defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"   // the packer-side SFPU init, as kernels/fc12g
#endif

// Dest 0..N-1 = the residual tiles i0..i0+N-1 of c_20 (+ c_24's under WS_RESID2), then the matmul `in0 x in1` is
// re-armed: the seed fc3 accumulates on.
template <uint32_t N>
void seed_res(uint32_t cb_res, uint32_t in0, uint32_t in1, uint32_t K, uint32_t i0) {
#ifdef WS_RESID2
    constexpr uint32_t cb_res2 = 24;
    add_tiles_init(cb_res, cb_res2);
    reconfig_data_format(in1, cb_res, in0, cb_res2);
    for (uint32_t i = 0; i < N; ++i) {
        add_tiles(cb_res, cb_res2, i0 + i, i0 + i, i);
    }
    mm_block_init_short(in0, in1, false, N, 1, K);
    reconfig_data_format(cb_res, in1, cb_res2, in0);
#else
    copy_tile_to_dst_init_short(cb_res);
    // Unconditional 1-arg reconfig: when in1 and cb_res share a dtype (e.g. both bfp8), 2-arg is a no-op and leaves srcA stale.
    reconfig_data_format_srca(cb_res);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(cb_res, i0 + i, i);
    }
    mm_block_init_short(in0, in1, false, N, 1, K);
    reconfig_data_format_srca(in1);
#endif
}
#include "../trimul_gin_moved/sigmoid_poly.hpp"

#ifdef WS_L1ACC
// cb_acc holds SLOT tiles (one fp32 dest half) and every result takes all of them, N <= SLOT used. The packer and
// copy_tile index past the CB's pointer without wrapping, so a 2-tile fc3 result (c_z 64, OG 2) pushed as 2 would leave
// the next 4-tile result straddling the CB's end and writing into c_20, the residual.
constexpr uint32_t KC = 2, cb_acc = 19, SLOT = 4;

// sum over k of in0[k] x in1[k * s + b], N output tiles, into cb_acc: KC K tiles per dest pass, the packer adds the passes
// With `seed` (a CB holding N tiles at its front) the first pass starts from them instead of zero.
template <uint32_t K, uint32_t N>
void mm_acc(uint32_t in0, uint32_t in1, uint32_t s, uint32_t b, int32_t seed = -1, uint32_t i0 = 0) {
    static_assert(K % KC == 0 && N <= SLOT);
    mm_block_init_short(in0, in1, false, N, 1, K);
    reconfig_data_format(in1, in0);
    pack_reconfig_data_format(cb_acc);
    cb_reserve_back(cb_acc, SLOT);
    for (uint32_t k0 = 0; k0 < K; k0 += KC) {
        tile_regs_acquire();
        if (seed >= 0 && k0 == 0) {
            seed_res<N>(seed, in0, in1, K, i0);
        }
        for (uint32_t k = k0; k < k0 + KC; ++k) {
            matmul_block(in0, in1, k, k * s + b, 0, false, N, 1, K);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(k0 > 0);
        for (uint32_t i = 0; i < N; ++i) {
            pack_tile<true>(i, cb_acc, i);
        }
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
    cb_push_back(cb_acc, SLOT);
}

// cb_acc's N summed tiles into dest 0..N-1; the caller holds the dest
template <uint32_t N>
void acc_to_dest() {
    cb_wait_front(cb_acc, SLOT);
    copy_tile_to_dst_init_short(cb_acc);
    reconfig_data_format_srca(cb_acc);
    for (uint32_t i = 0; i < N; ++i) {
        copy_tile(cb_acc, i, i);
    }
    cb_pop_front(cb_acc, SLOT);
}
#endif

#ifdef WS_PACK_SILU
// WS_PACK_SILU (the `ws_psilu` lever; not with RELU or RELU_BW): the silu runs on the packer thread's SFPU
// calls (kernels/fc12g's pattern) instead of the math thread's, and fc1 of group j + SW is issued before fc2 of group
// j, so the FPU's matmuls overlap the silu instead of waiting for it. The gate CB's 2 SW tiles hold the two groups in
// flight. Same SFPU instructions on the same dest values: bit-identical to the math-thread silu. With WS_LN the math
// thread's LayerNorm SFPU work never meets the packer's: a row's last silu is packed into the gate CB before that
// row's fc2 can finish, and the next row's fc1 (the packer's next silu) waits on the LN's packed x. With WS_L1ACC
// the matmul's K chunks go through c_19 as on the math-thread path and the silu reads the same fp32 copy in dest.
template <uint32_t KT, uint32_t NH, uint32_t SW, uint32_t V>
void fc1_gate(uint32_t j) {
    constexpr uint32_t cb_x = 0, cb_w12 = 1, cb_gate = 3;
#ifdef WS_L1ACC
    mm_acc<KT, SW>(cb_x, cb_w12, 2 * NH, j);
    tile_regs_acquire();
    acc_to_dest<SW>();
    pack_reconfig_data_format(cb_gate);
#else
    mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
    reconfig_data_format(cb_w12, cb_x);
    tile_regs_acquire();
#ifndef WS_NO_FC12
    for (uint32_t k = 0; k < KT; ++k) {
        matmul_block(cb_x, cb_w12, k, k * 2 * NH + j, 0, false, SW, 1, KT);
    }
#endif
#endif
    tile_regs_commit();
    cb_reserve_back(cb_gate, SW);
    // tile_regs_wait() that also points the SFPU at the packer's dest half, then the silu before the pack
#ifdef WS_PSILU_NOSTALL
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG | p_stall::STALL_SFPU,
        semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#else
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
#endif
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
#ifndef WS_NO_SILU
    for (uint32_t i = 0; i < SW; ++i) {
#ifdef WS_SILU_LUT2
#ifdef WS_PSILU_NOSTALL
        silu_lut2_tile_pack_nostall(i);
#else
        silu_lut2_tile_pack(i);
#endif
#elif defined(WS_PSILU_NOSTALL)
        silu_poly_v_tile_pack_nostall<V>(i);
#else
        silu_poly_v_tile_pack<V>(i);
#endif
    }
#endif
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile_block(0, cb_gate, SW);
    tile_regs_release();
    cb_push_back(cb_gate, SW);
}
#endif
#ifdef WS_LN
#include "../common/ln_prologue.hpp"

struct LnCbs {
    static constexpr uint32_t Kt = get_compile_time_arg_val(0), x = 5, gamma = 8, beta = 9, scaler = 10, eps = 11,
                              mean = 12, var = 13, rstd = 14, xc = 17, tmp = 18;
};
#endif


#if defined(WS_PB) || defined(WS_STATS)
constexpr uint32_t cb_zb = 6;
#endif
#ifdef WS_PB
constexpr uint32_t cb_pw = 7, cb_one = 15, cb_sq = 28, cb_pb = 30;
#ifdef WS_PB_NO_ZB_PACK
constexpr uint32_t cb_zb_sync = 24;
#endif
#ifndef WS_PB_FID
#ifdef UCK_CHLKC_MATH
#define WS_PB_FID MATH_FIDELITY
#else
#define WS_PB_FID MathFidelity::HiFi4
#endif
#endif
#ifndef WS_PB_SQ_FID
#define WS_PB_SQ_FID WS_PB_FID
#endif

// One row tile: its KT tiles of z' wait at c_6's front (or in c_16's active slot under WS_PB_NO_ZB_PACK).
#if defined(WS_PB_FAST_COL_RSQRT) && defined(TRISC_MATH)
namespace pws_sfpu {
ALWI void init_rstd_eps() {
    sfpi::vConstIntPrgm0 = 0x5f0b3892;
    sfpi::vConstFloatPrgm1 = 1.89099014875f;
    union { uint32_t u; float f; } eb{WS_PB_EPS};
    sfpi::vConstFloatPrgm2 = eb.f;
}
ALWI void rstd_eps_rows() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; ++d) {
        sfpi::vFloat v = sfpi::dst_reg[0];
#ifndef WS_PB_FCR_NOCLAMP
        sfpi::vFloat lo = 0.0f;
        sfpi::vec_min_max(lo, v);
#endif
        v = v + sfpi::vConstFloatPrgm2;
        sfpi::vInt i = sfpi::reinterpret<sfpi::vInt>(sfpi::reinterpret<sfpi::vUInt>(v) >> 1);
        sfpi::vFloat y = sfpi::reinterpret<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
        sfpi::vFloat c = v * y;
        sfpi::vFloat ny = -y;
        y = y * (sfpi::vConstFloatPrgm1 + ny * c);
#ifndef WS_PB_FCR_1NR
        sfpi::vFloat xy = v * y;
        ny = -y;
        sfpi::vFloat err = sfpi::vConst1 + ny * xy;
        sfpi::vFloat half_y = sfpi::addexp(y, -1);
        sfpi::dst_reg[0] = err * half_y + y;
#else
        sfpi::dst_reg[0] = y;
#endif
        sfpi::dst_reg++;
    }
}
}  // namespace pws_sfpu
#endif
template <uint32_t KT>
ALWI void pb_row(uint32_t out_zb_rd = 0) {
#ifdef WS_PB_NO_ZB_PACK
    cb_wait_front(cb_zb_sync, 1);
    UNPACK((get_local_cb_interface(cb_zb).fifo_rd_ptr = out_zb_rd));
#else
    cb_wait_front(cb_zb, KT);
#endif
#ifndef WS_PB_MIN_RECFG
    reconfig_data_format(cb_zb, cb_zb);
#endif
    pack_reconfig_data_format(cb_sq);
#ifdef WS_PB_SQ1
    cb_reserve_back(cb_sq, 1);
    tile_regs_acquire();
#ifndef WS_NO_PB_SQ
    mul_tiles_init(cb_zb, cb_zb);
    MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, WS_PB_SQ_FID>(cb_zb, cb_zb, false)));
    UNPACK((llk_unpack_AB(cb_zb, cb_zb, 0, 0)));
    MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, WS_PB_SQ_FID, EltwiseBinaryReuseDestType::NONE>(
        cb_zb, cb_zb, 0, true)));
    if constexpr (KT > 1) {
        MATH((llk_math_eltwise_binary_init_with_operands<ELWMUL, NONE, WS_PB_SQ_FID>(cb_zb, cb_zb, true)));
        for (uint32_t k = 1; k < KT; ++k) {
            UNPACK((llk_unpack_AB(cb_zb, cb_zb, k, k)));
            MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, WS_PB_SQ_FID, EltwiseBinaryReuseDestType::NONE>(
                cb_zb, cb_zb, 0, true)));
        }
    }
#endif
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sq);
    tile_regs_release();
    cb_push_back(cb_sq, 1);
    cb_wait_front(cb_sq, 1);
#else
    mul_tiles_init(cb_zb, cb_zb);
    cb_reserve_back(cb_sq, KT);
    for (uint32_t t0 = 0; t0 < KT; t0 += 4) {
        const uint32_t m = KT - t0 < 4 ? KT - t0 : 4;
        tile_regs_acquire();
        for (uint32_t k = 0; k < m; ++k) {
            mul_tiles(cb_zb, cb_zb, t0 + k, t0 + k, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile_block(0, cb_sq, m);
        tile_regs_release();
    }
    cb_push_back(cb_sq, KT);
    cb_wait_front(cb_sq, KT);
#endif
    tile_regs_acquire();
#ifndef WS_NO_PB_P
#if defined(WS_PB_MIN_RECFG)
    reconfig_data_format_srcb(cb_pw);       // srcA stays cb_zb (bfloat8_b); srcB switches to cb_pw (bf16)
#elif !defined(WS_PB_NO_RECFG)
    reconfig_data_format(cb_zb, cb_pw);   // srcA takes in1 (z'), srcB in0 (W^T)
#endif
    UNPACK((llk_unpack_AB_matmul_init(cb_pw, cb_zb, 1)));
    MATH((llk_math_matmul_init<WS_PB_FID, MM_THROTTLE>(cb_pw, cb_zb, 1)));
    for (uint32_t c = 0; c < KT; ++c) {
        UNPACK((llk_unpack_AB_matmul(cb_pw, cb_zb, c, c)));
        MATH((llk_math_matmul<WS_PB_FID, MM_THROTTLE>(0)));
    }
#endif
#ifndef WS_NO_PB_S
#if defined(WS_PB_MIN_RECFG)
    reconfig_data_format_srca(cb_sq);       // srcB stays bf16 (cb_pw/cb_one); srcA switches to cb_sq (bf16)
#elif !defined(WS_PB_NO_RECFG)
    reconfig_data_format(cb_sq, cb_one);
#endif
    UNPACK((llk_unpack_AB_matmul_init(cb_one, cb_sq, 1)));
    MATH((llk_math_matmul_init<WS_PB_FID, MM_THROTTLE>(cb_one, cb_sq, 1)));
#ifdef WS_PB_SQ1
    UNPACK((llk_unpack_AB_matmul(cb_one, cb_sq, 0, 0)));
    MATH((llk_math_matmul<WS_PB_FID, MM_THROTTLE>(1)));
#else
    for (uint32_t c = 0; c < KT; ++c) {
        UNPACK((llk_unpack_AB_matmul(cb_one, cb_sq, 0, c)));
        MATH((llk_math_matmul<WS_PB_FID, MM_THROTTLE>(1)));
    }
#endif
#endif
#ifndef WS_NO_PB_REST
#ifdef WS_PB_FAST_COL_RSQRT
    rsqrt_tile_init();
    MATH((pws_sfpu::init_rstd_eps()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(pws_sfpu::rstd_eps_rows, 1, static_cast<int>(VectorMode::RC))));
#else
#ifndef WS_NO_PB_ADD
    binop_with_scalar_tile_init();
#ifndef WS_PB_INVC_TILE
    mul_unary_tile(1, WS_PB_INVC);
#endif
    add_unary_tile(1, WS_PB_EPS);
#endif
#ifndef WS_NO_PB_RSQRT
#ifdef WS_PB_FAST_RSQRT
    rsqrt_tile_init<true>();
    rsqrt_tile<true>(1);
#else
    rsqrt_tile_init();
    rsqrt_tile(1);
#endif
#endif
#endif
#ifndef WS_NO_PB_MUL
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
#endif
#endif
    tile_regs_commit();
    tile_regs_wait();
#if !defined(WS_PB_NO_RECFG) && !defined(WS_PB_MIN_RECFG)
    pack_reconfig_data_format(cb_pb);
#endif
    cb_reserve_back(cb_pb, 1);
    pack_tile(0, cb_pb);
    tile_regs_release();
    cb_push_back(cb_pb, 1);
#ifdef WS_PB_SQ1
    cb_pop_front(cb_sq, 1);
#else
    cb_pop_front(cb_sq, KT);
#endif
#ifdef WS_PB_NO_ZB_PACK
    cb_pop_front(cb_zb_sync, 1);
#else
    cb_pop_front(cb_zb, KT);
#endif
}
#endif

#ifdef WS_STATS
template <uint32_t Ct>
struct WsStCbs {
    static constexpr uint32_t Kt = Ct, x = tt::CBIndex::c_6, scaler = tt::CBIndex::c_10,
        eps = tt::CBIndex::c_11, mean = tt::CBIndex::c_12, var = tt::CBIndex::c_13,
        rstd = tt::CBIndex::c_14, xc = tt::CBIndex::c_17, tmp = tt::CBIndex::c_18;
};
#endif
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    // 0: metal's silu_tile, 1: sigmoid_poly.hpp's degree-8 silu (3e-4), 2: its degree-6 fp16-coefficient silu (7.4e-4)
    constexpr uint32_t SILU_POLY = get_compile_time_arg_val(3);
#ifdef WS_ROWLIST   // the reader's row list: this core's share of n entries dealt round-robin (common/row_list.hpp)
    const uint32_t me = get_arg_val<uint32_t>(0), nl = get_common_arg_val<uint32_t>(0);
    const uint32_t count = me < nl ? (nl - 1 - me) / get_common_arg_val<uint32_t>(1) + 1 : 0;
#else
    const uint32_t count = get_arg_val<uint32_t>(1);
#endif
    constexpr uint32_t SW = 4;
#ifdef WS_RES32
    constexpr uint32_t OG = CT < 2 ? CT : 2, cb_outb = 25;
#else
    // Groups of 4 output tiles (one fp32 dest half), or of 2 where CT is not a multiple of 4 (Mol-1: c_z 448 = 14, 320 = 10).
    constexpr uint32_t OG = CT < 4 ? CT : CT % 4 == 0 ? 4 : 2;
#endif
    static_assert(NH % SW == 0 && CT % OG == 0);
#ifdef WS_RES_X
    static_assert(CT == KT);
    constexpr uint32_t cb_res = 5;   // the raw x row, held from the prologue until fc3 is done
#else
    constexpr uint32_t cb_res = 20;
#endif
    constexpr uint32_t cb_x = 0, cb_w12 = 1, cb_w3 = 2, cb_gate = 3, cb_hid = 4, cb_out = 16;
#ifdef WS_GRES
    constexpr uint32_t cb_gres = 31;
#endif
#ifdef WS_RELU
    constexpr uint32_t cb_b1 = 21, cb_b3 = 22, W12 = NH;   // c_1 is w1 alone, [KT, NH]
#else
    constexpr uint32_t W12 = 2 * NH;
#endif
#ifdef WS_RELU_BW
    constexpr uint32_t cb_b1 = 21, cb_dy = 23, cb_fc2 = cb_dy;
#else
    constexpr uint32_t cb_fc2 = cb_x;
#endif
    // The gate multiply keeps HiFi4 whatever the matmuls run at: at HiFi2 it would drop the gate's low bits.
#ifdef WS_MUL_LOFI
    constexpr auto mul_fidelity = MathFidelity::LoFi;
#else
    constexpr auto mul_fidelity = MathFidelity::HiFi4;
#endif
    if (count == 0) {
        return;
    }
#ifdef WS_RELU
    mm_block_init(cb_x, cb_w12, cb_hid, false, SW, 1, KT);   // no gate CB in this mode
#else
    mm_block_init(cb_x, cb_w12, cb_gate, false, SW, 1, KT);
#endif
#ifdef WS_PACK_SILU
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));   // the packer thread's SFPU address modes, as fc12g
#if defined(WS_PSILU_NOSTALL) && !defined(WS_LN)
#ifdef WS_SILU_LUT2
    silu_lut2_init_pack();
#else
    silu_poly_v_init_pack<SILU_POLY>();
#endif
#endif
#endif
#ifdef WS_B1_SAME_CB
    cb_wait_front(cb_w12, (KT + 1) * W12);
#else
    cb_wait_front(cb_w12, KT * W12);
#endif
    cb_wait_front(cb_w3, NH * CT);
#ifdef WS_RELU
#ifndef WS_B1_SAME_CB
    cb_wait_front(cb_b1, NH);
#endif
    cb_wait_front(cb_b3, CT);
#endif
#if (!defined(WS_B1_SAME_CB) && defined(WS_B1_MM)) || defined(WS_B3_MM)
    constexpr uint32_t cb_one_c0 = 26;
    cb_wait_front(cb_one_c0, 1);
#endif
#ifdef WS_B3_MM
    constexpr uint32_t cb_eye = 27;
    cb_wait_front(cb_eye, 1);
#endif
#ifdef WS_RELU_BW
    cb_wait_front(cb_b1, NH);
#endif
#ifdef WS_LN
#if !defined(LN_NO_GB) || !LN_NO_GB
    cb_wait_front(LnCbs::gamma, KT);
    cb_wait_front(LnCbs::beta, KT);
#endif
    cb_wait_front(LnCbs::scaler, 1);
    cb_wait_front(LnCbs::eps, 1);
#endif

#ifdef WS_PB_NO_ZB_PACK
    uint32_t out_base = 0, out_slot = 0, out_zb_rd = 0;
    UNPACK((out_base = get_local_cb_interface(cb_out).fifo_limit - get_local_cb_interface(cb_out).fifo_size));
    UNPACK((out_slot = CT * get_local_cb_interface(cb_out).fifo_page_size));
#endif
#ifdef WS_B1_SAME_CB
    constexpr uint32_t WS_X_TILES = KT + 1;
#else
    constexpr uint32_t WS_X_TILES = KT;
#endif
    for (uint32_t r = 0; r < count; ++r) {
#ifdef WS_PB_NO_ZB_PACK
        UNPACK((out_zb_rd = out_base + (r & 1u) * out_slot));
#endif
#ifdef WS_LN
        cb_reserve_back(cb_x, WS_X_TILES);
#ifdef WS_RES_X
        constexpr bool keep_x = true;
#else
        constexpr bool keep_x = false;
#endif
        auto pack_x = [](uint32_t i) { pack_tile<true>(0, cb_x, i); };
#if defined(WS_NO_LN)   // attribution only: the raw row is consumed, c_0 is pushed unwritten
        cb_wait_front(LnCbs::x, LnCbs::Kt);
        if constexpr (!keep_x) cb_pop_front(LnCbs::x, LnCbs::Kt);
        (void)pack_x;
#elif defined(WS_RMS)
        ln_prologue::rms_norm_row<LnCbs, decltype(pack_x), keep_x>(cb_x, pack_x);
#else
        ln_prologue::layer_norm_row<LnCbs, decltype(pack_x), keep_x>(cb_x, pack_x);
#endif
        cb_push_back(cb_x, WS_X_TILES);
#ifdef WS_HS_X8
        pack_reconfig_data_format(cb_gate);
#endif
#if defined(WS_PACK_SILU) && defined(WS_PSILU_NOSTALL)
        // WS_LN's rsqrt_tile_init on MATH shares the SFPU constant/LReg file; reload once per row after LN packs cb_x.
#ifdef WS_SILU_LUT2
        silu_lut2_init_pack();
#else
        silu_poly_v_init_pack<SILU_POLY>();
#endif
#endif
#endif
        cb_wait_front(cb_x, WS_X_TILES);
#ifdef WS_RELU_BW
        cb_wait_front(cb_dy, KT);
#endif
#ifdef WS_PACK_SILU
#ifdef WS_RNE
#error "WS_RNE runs on the math thread's SFPU, which the packer-thread silu holds"
#endif
        static_assert(SILU_POLY == 1 || SILU_POLY == 2 || SILU_POLY == 3);
        fc1_gate<KT, NH, SW, SILU_POLY>(0);
        for (uint32_t j = 0; j < NH; j += SW) {
            if (j + SW < NH) {
                fc1_gate<KT, NH, SW, SILU_POLY>(j + SW);
            }
#ifdef WS_L1ACC
            mm_acc<KT, SW>(cb_x, cb_w12, 2 * NH, NH + j);
            tile_regs_acquire();
            acc_to_dest<SW>();
            pack_reconfig_data_format(cb_hid);
            cb_wait_front(cb_gate, SW);
            reconfig_data_format_srca(cb_acc, cb_gate);
#else
            if (j + SW >= NH) {
                mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
                reconfig_data_format(cb_w12, cb_x);
            }
            tile_regs_acquire();
#ifndef WS_NO_FC12
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_block(cb_x, cb_w12, k, k * 2 * NH + NH + j, 0, false, SW, 1, KT);
            }
#endif
            cb_wait_front(cb_gate, SW);
            reconfig_data_format_srca(cb_w12, cb_gate);
#endif
#ifndef WS_NO_GATE
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_gate)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, mul_fidelity, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false)));
            for (uint32_t i = 0; i < SW; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, i)));
                MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, mul_fidelity,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, i, true)));
            }
#endif
            cb_pop_front(cb_gate, SW);
            tile_regs_commit();
            cb_reserve_back(cb_hid, SW);
            tile_regs_wait();
            pack_tile_block(0, cb_hid, SW);
            tile_regs_release();
            cb_push_back(cb_hid, SW);
        }
#else
#ifdef WS_RELU
#if defined(WS_PACK_RECFG_OPT) && defined(WS_PB)
        if (r == 0) {
            pack_reconfig_data_format(cb_hid);
        }
#else
        pack_reconfig_data_format(cb_hid);
#endif
#if defined(WS_B1_MM) || defined(WS_B1_SAME_CB)
        mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
        reconfig_data_format(cb_w12, cb_x);
#endif
#ifdef WS_PACK_RELU
        PACK((llk_pack_relu_config(ReluType::ZERO_RELU)));
#endif
#endif
        for (uint32_t j = 0; j < NH; j += SW) {
#ifdef WS_RELU
            // fc1 group on top of b1 -> relu -> hidden
            tile_regs_acquire();
#if defined(WS_B1_SAME_CB)
#if !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC1) && !defined(WS_B1_AFTER)
            matmul_block(cb_x, cb_w12, KT, KT * W12 + j, 0, false, SW, 1, KT);
#endif
#elif defined(WS_B1_MM)
            // Zero-reconfig matmul bias seed: cb_one_c0 (1.0 in col 0) @ cb_b1[j..j+SW-1]
#if !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC1) && !defined(WS_B1_AFTER)
#ifdef WS_B1_MM_DIR
            UNPACK((llk_unpack_AB_matmul(cb_one_c0, cb_b1, 0, j, SW, 1, 1)));
            MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, SW, 1)));
#elif defined(WS_B1_MM_KT1)
            matmul_block(cb_one_c0, cb_b1, 0, j, 0, false, SW, 1, 1);
#elif defined(WS_B1_USE_X)
            matmul_block(cb_x, cb_b1, 0, j, 0, false, SW, 1, KT);
#elif defined(WS_B1_USE_W12)
            matmul_block(cb_one_c0, cb_w12, 0, j, 0, false, SW, 1, KT);
#else
            matmul_block(cb_one_c0, cb_b1, 0, j, 0, false, SW, 1, KT);
#endif
#endif
#elif !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC1)
            copy_tile_to_dst_init_short(cb_b1);
#ifndef WS_B1_NO_RECFG
            reconfig_data_format_srca(cb_b1);
#endif
            for (uint32_t i = 0; i < SW; ++i) {
                copy_tile(cb_b1, j + i, i);
            }
            mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
#ifdef WS_FC1_SRCAREG
#ifndef WS_B1_NO_RECFG
            reconfig_data_format_srca(cb_b1, cb_w12);
#endif
            if (j == 0) {
                reconfig_data_format_srcb(cb_x);
            }
#else
            reconfig_data_format(cb_w12, cb_x);
#endif
#endif
#ifndef WS_NO_FC12
#ifdef WS_FC12_K13
            matmul_block(cb_x, cb_w12, 0, j, 0, false, SW, 1, KT);
#endif
            for (uint32_t k = 0; k < KT; ++k) {
#ifdef WS_MM_DIRECT
                UNPACK((llk_unpack_AB_matmul(cb_x, cb_w12, k, k * W12 + j, SW, 1, KT)));
                MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, SW, 1)));
#else
                matmul_block(cb_x, cb_w12, k, k * W12 + j, 0, false, SW, 1, KT);
#endif
            }
#endif
#if defined(WS_B1_SAME_CB) && defined(WS_B1_AFTER) && !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC1)
            matmul_block(cb_x, cb_w12, KT, KT * W12 + j, 0, false, SW, 1, KT);
#elif defined(WS_B1_MM) && defined(WS_B1_AFTER) && !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC1)
#ifdef WS_B1_MM_KT1
            matmul_block(cb_one_c0, cb_b1, 0, j, 0, false, SW, 1, 1);
#else
            matmul_block(cb_one_c0, cb_b1, 0, j, 0, false, SW, 1, KT);
#endif
#endif
#ifndef WS_PACK_RELU
            relu_tile_init();
            for (uint32_t i = 0; i < SW; ++i) {
                relu_tile(i);
            }
#endif
            tile_regs_commit();
            cb_reserve_back(cb_hid, SW);
            tile_regs_wait();
            pack_tile_block(0, cb_hid, SW);
            tile_regs_release();
            cb_push_back(cb_hid, SW);
#else
            // fc1 group -> silu -> gate
#ifdef WS_L1ACC
            mm_acc<KT, SW>(cb_x, cb_w12, 2 * NH, j);
            tile_regs_acquire();
            acc_to_dest<SW>();
            pack_reconfig_data_format(cb_gate);
#else
#ifdef WS_RELU_BW
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb_b1);
            reconfig_data_format_srca(cb_b1);
            for (uint32_t i = 0; i < SW; ++i) {
                copy_tile(cb_b1, j + i, i);
            }
            mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
            reconfig_data_format(cb_w12, cb_x);
#else
            mm_block_init_short(cb_x, cb_w12, false, SW, 1, KT);
            reconfig_data_format(cb_w12, cb_x);  // srcA = the weights, srcB = x, each in its own format
            tile_regs_acquire();
#endif
#ifndef WS_NO_FC12
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_block(cb_x, cb_w12, k, k * 2 * NH + j, 0, false, SW, 1, KT);
            }
#endif
#endif
#if defined(WS_RELU_BW)
            gtz_tile_init();   // relu's derivative: 1 where the pre-activation is positive, else 0
            for (uint32_t i = 0; i < SW; ++i) {
                gtz_tile(i);
            }
#elif !defined(WS_NO_SILU)
            silu_tile_init();  // the dest-reuse multiply's init does not keep the SFPU's
            for (uint32_t i = 0; i < SW; ++i) {
#ifdef WS_SILU_LUT2
                silu_lut2_tile(i);
#else
                if constexpr (SILU_POLY == 2) {
                    silu_poly6_tile(i);
                } else if constexpr (SILU_POLY == 1) {
                    silu_poly_tile(i);
                } else {
                    silu_tile(i);
                }
#endif
            }
#endif
            tile_regs_commit();
            cb_reserve_back(cb_gate, SW);
            tile_regs_wait();
            pack_tile_block(0, cb_gate, SW);
            tile_regs_release();
            cb_push_back(cb_gate, SW);
            // fc2 group, times the gate in dest -> hidden
#ifdef WS_L1ACC
            mm_acc<KT, SW>(cb_x, cb_w12, 2 * NH, NH + j);
            tile_regs_acquire();
            acc_to_dest<SW>();
            pack_reconfig_data_format(cb_hid);
            cb_wait_front(cb_gate, SW);
            reconfig_data_format_srca(cb_acc, cb_gate);
#else
            tile_regs_acquire();
#ifdef WS_RELU_BW
            mm_block_init_short(cb_dy, cb_w12, false, SW, 1, KT);
            reconfig_data_format(cb_w12, cb_dy);
#endif
#ifndef WS_NO_FC12
            for (uint32_t k = 0; k < KT; ++k) {
                matmul_block(cb_fc2, cb_w12, k, k * 2 * NH + NH + j, 0, false, SW, 1, KT);
            }
#endif
            cb_wait_front(cb_gate, SW);
            reconfig_data_format_srca(cb_w12, cb_gate);  // bfp8 weights leave srcA in their format
#endif
#ifndef WS_NO_GATE
#ifdef WS_RNE
            for (uint32_t i = 0; i < SW; ++i) {
                round_bf16_rne_tile(i);
            }
#endif
            UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false, false, cb_gate)));
            MATH((llk_math_eltwise_binary_init<ELWMUL, NONE, mul_fidelity, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(
                false)));
            for (uint32_t i = 0; i < SW; ++i) {
                UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, i)));
                MATH((llk_math_eltwise_binary<ELWMUL, NONE, DST_ACCUM_MODE, mul_fidelity,
                                              EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_gate, cb_gate, i, true)));
            }
#endif
            cb_pop_front(cb_gate, SW);
            tile_regs_commit();
            cb_reserve_back(cb_hid, SW);
            tile_regs_wait();
            pack_tile_block(0, cb_hid, SW);
            tile_regs_release();
            cb_push_back(cb_hid, SW);
#endif
        }
#if defined(WS_RELU) && defined(WS_PACK_RELU)
        PACK((llk_pack_relu_config(ReluType::NO_RELU)));
#endif
#endif  // WS_PACK_SILU
#ifdef WS_HS_FIRST
        cb_wait_front(29, 1);    // the writer has relayed this normed row to the next core
        cb_pop_front(cb_x, WS_X_TILES);
        cb_pop_front(29, 1);     // after c_0: a free token slot tells the writer row r has left c_0
#else
        cb_pop_front(cb_x, WS_X_TILES);
#endif
#ifdef WS_RELU_BW
        cb_pop_front(cb_dy, KT);
#endif
        // fc3 over the row's NH hidden tiles, OG output tiles (one fp32 dest half) at a time
        cb_wait_front(cb_hid, NH);
#if defined(WS_RELU) && !defined(WS_RES32) && !defined(WS_HS_OUT32)
        pack_reconfig_data_format(cb_out);
#endif
#if !defined(WS_L1ACC) && !(defined(WS_RESID) && !defined(WS_RES32) && !defined(WS_HS_SEED) && !defined(WS_RELU))
        mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
        reconfig_data_format(cb_w3, cb_hid);
#elif defined(WS_RESID) && !defined(WS_RES32) && !defined(WS_HS_SEED) && !defined(WS_RELU) && !defined(WS_L1ACC)
        // WS_PACK_SILU leaves srcA configured for bf16 cb_gate; unconditionally restore srcA for cb_w3 (e.g. bfp8 WS_Z8).
        reconfig_data_format(cb_w3, cb_hid);
#endif
#ifdef WS_PB_NO_ZB_PACK
        cb_reserve_back(cb_out, CT);
#endif
        for (uint32_t c = 0; c < CT; c += OG) {
#ifdef WS_RES_X
            const uint32_t ri = c;   // c_5 holds the whole row, popped after the loop
#else
            constexpr uint32_t ri = 0;
#endif
#if defined(WS_RESID) && !defined(WS_RES_X)
            cb_wait_front(cb_res, OG);
#ifdef WS_RESID2
            cb_wait_front(24, OG);
#endif
#endif
#ifdef WS_L1ACC
#if defined(WS_RESID) && !defined(WS_GRES)
            mm_acc<NH, OG>(cb_hid, cb_w3, CT, c, cb_res, ri);
#else
            mm_acc<NH, OG>(cb_hid, cb_w3, CT, c);
#endif
            tile_regs_acquire();
            acc_to_dest<OG>();
            pack_reconfig_data_format(cb_out);
#else
            tile_regs_acquire();
#if defined(WS_RES32) && !defined(WS_RELU)
            // the previous group's float32 copy re-pointed the unpacker; WS_RELU re-arms after its bias copy below
            mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
            reconfig_data_format(cb_w3, cb_hid);
#endif
#if defined(WS_RELU) && defined(WS_RESID) && !defined(WS_RES32)
#if defined(WS_B3_MM)
#if !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC3) && !defined(WS_B3_AFTER)
            matmul_block(cb_one_c0, cb_b3, 0, c, 0, false, OG, 1, NH);
            matmul_block(cb_eye, cb_res, 0, ri, 0, false, OG, 1, NH);
#endif
#elif !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC3)
#if defined(WS_FC3_SRCAREG) && defined(WS_Z8) && defined(WS_ACT8)
            add_tiles_init(cb_b3, cb_res);
#ifndef WS_B3_NO_RECFG
            reconfig_data_format_srca(cb_w3, cb_b3);
#endif
            for (uint32_t i = 0; i < OG; ++i) {
                add_tiles(cb_b3, cb_res, c + i, ri + i, i);
            }
            mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
#ifndef WS_B3_NO_RECFG
            reconfig_data_format_srca(cb_b3, cb_w3);
#endif
#else
            add_tiles_init(cb_res, cb_b3);
            reconfig_data_format(cb_res, cb_b3);
            for (uint32_t i = 0; i < OG; ++i) {
                add_tiles(cb_res, cb_b3, ri + i, c + i, i);
            }
            mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
            reconfig_data_format(cb_w3, cb_hid);
#endif
#endif
#elif defined(WS_RELU)
            copy_tile_to_dst_init_short(cb_b3);
            reconfig_data_format_srca(cb_b3);
            for (uint32_t i = 0; i < OG; ++i) {
                copy_tile(cb_b3, c + i, i);
            }
            mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
            reconfig_data_format(cb_w3, cb_hid);
#elif defined(WS_HS_SEED)
            // the previous cores' float32 partial straight into dest (c_20 is UnpackToDestFp32), fc3 accumulating on it
            copy_tile_to_dst_init_short_with_dt(cb_w3, cb_res);
            for (uint32_t i = 0; i < OG; ++i) {
                copy_tile(cb_res, i, i);
            }
#if defined(ARCH_WORMHOLE)
            // WH B0 llk_unpack_A_api.h sets RISCV_DEBUG_REG_DBG_FEATURE_DISABLE bit 11 on fp32 unpack-to-dest
            // (budabackend#1372 / tt-metal#36411) and never clears it, corrupting subsequent matmuls on r >= 1.
            UNPACK(tensix_sync());
            UNPACK(reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0));
#endif
            mm_block_init_short(cb_hid, cb_w3, false, OG, 1, NH);
            reconfig_data_format(cb_w3, cb_hid);
#elif defined(WS_RESID) && !defined(WS_RES32)
            seed_res<OG>(cb_res, cb_hid, cb_w3, NH, ri);
#endif
#ifndef WS_NO_FC3
            for (uint32_t k = 0; k < NH; ++k) {
#ifdef WS_MM_DIRECT
                UNPACK((llk_unpack_AB_matmul(cb_hid, cb_w3, k, k * CT + c, OG, 1, NH)));
                MATH((llk_math_matmul<MATH_FIDELITY, MM_THROTTLE>(0, OG, 1)));
#else
                matmul_block(cb_hid, cb_w3, k, k * CT + c, 0, false, OG, 1, NH);
#endif
            }
#endif
#if defined(WS_B3_MM) && defined(WS_B3_AFTER) && !defined(WS_NO_BIAS_SEED) && !defined(WS_NO_BIAS_FC3)
            matmul_block(cb_one_c0, cb_b3, 0, c, 0, false, OG, 1, NH);
            matmul_block(cb_eye, cb_res, 0, ri, 0, false, OG, 1, NH);
#endif
#endif
#ifdef WS_GRES
            cb_wait_front(cb_gres, OG);
            copy_tile_to_dst_init_short_with_dt(cb_w3, cb_gres);
            for (uint32_t i = 0; i < OG; ++i) {
                copy_tile(cb_gres, i, OG + i);
            }
            mul_binary_tile_init();
            for (uint32_t i = 0; i < OG; ++i) {
                mul_binary_tile(i, OG + i, i);
            }
            cb_pop_front(cb_gres, OG);
            copy_tile_to_dst_init_short_with_dt(cb_gres, cb_res);
#elif defined(WS_RES32)
            copy_tile_to_dst_init_short_with_dt(cb_w3, cb_res);
#endif
#ifdef WS_RES32
            for (uint32_t i = 0; i < OG; ++i) {
                copy_tile(cb_res, ri + i, OG + i);
            }
#if defined(ARCH_WORMHOLE)
            // Restore RISCV_DEBUG_REG_DBG_FEATURE_DISABLE cleared after fp32 unpack-to-dest (see WS_HS_SEED above).
            UNPACK(tensix_sync());
            UNPACK(reg_write(RISCV_DEBUG_REG_DBG_FEATURE_DISABLE, 0));
#endif
            add_binary_tile_init();
            for (uint32_t i = 0; i < OG; ++i) {
                add_binary_tile(i, OG + i, i);
            }
#endif
#if defined(WS_RESID) && !defined(WS_RES_X)
            cb_pop_front(cb_res, OG);
#ifdef WS_RESID2
            cb_pop_front(24, OG);
#endif
#endif
            tile_regs_commit();
#ifndef WS_PB_NO_ZB_PACK
            cb_reserve_back(cb_out, OG);
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
            cb_reserve_back(cb_outb, OG);
#endif
#if (defined(WS_PB) && !defined(WS_PB_NO_ZB_PACK)) || defined(WS_STATS)
            cb_reserve_back(cb_zb, OG);
#endif
            tile_regs_wait();
#if defined(WS_RES32) || defined(WS_HS_OUT32) || defined(WS_Z8)
            pack_reconfig_data_format(cb_out);
#endif
#ifdef WS_PB_NO_ZB_PACK
            for (uint32_t i = 0; i < OG; ++i) {
                pack_tile<true>(i, cb_out, c + i);
            }
#else
            pack_tile_block(0, cb_out, OG);
#endif
#if (defined(WS_PB) && !defined(WS_PB_NO_ZB_PACK)) || defined(WS_STATS)
            pack_tile_block(0, cb_zb, OG);   // c_6 has c_16's format
#endif
#if defined(WS_Z8) || defined(WS_HS_OUT32)
            pack_reconfig_data_format(cb_hid);
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
            pack_reconfig_data_format(cb_outb);
            pack_tile_block(0, cb_outb, OG);
#endif
            tile_regs_release();
#ifndef WS_PB_NO_ZB_PACK
            cb_push_back(cb_out, OG);
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
            cb_push_back(cb_outb, OG);
#endif
#if (defined(WS_PB) && !defined(WS_PB_NO_ZB_PACK)) || defined(WS_STATS)
            cb_push_back(cb_zb, OG);
#endif
        }
        cb_pop_front(cb_hid, NH);
#ifdef WS_RES_X
        cb_pop_front(cb_res, KT);
#endif
#ifdef WS_STATS
        {
            static_assert(CT == KT, "WS_STATS reuses SCALER (1/KT) for 1/CT");
            constexpr uint32_t cb_st = tt::CBIndex::c_28;
            using St = WsStCbs<CT>;
            ln_prologue::row_stats<St, false>();
            cb_pop_front(St::xc, St::Kt);
            cb_pop_front(St::x, St::Kt);
            reconfig_data_format_srca(St::mean);
            pack_reconfig_data_format(cb_st);
            copy_tile_to_dst_init_short(St::mean);
            cb_reserve_back(cb_st, 2);
            tile_regs_acquire();
            copy_tile(St::mean, 0, 0);
            copy_tile(St::rstd, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_st);
            pack_tile(1, cb_st);
            tile_regs_release();
            cb_push_back(cb_st, 2);
            cb_pop_front(St::mean, 1);
            cb_pop_front(St::rstd, 1);
            pack_reconfig_data_format(cb_hid);
#if defined(WS_PACK_SILU) && defined(WS_PSILU_NOSTALL)
#ifdef WS_SILU_LUT2
            silu_lut2_init_pack();
#else
            silu_poly_v_init_pack<SILU_POLY>();
#endif
#endif
        }
#endif
#ifdef WS_PB
        static_assert(CT == KT);
#ifdef WS_PB_NO_ZB_PACK
        cb_reserve_back(cb_zb_sync, 1);
        cb_push_back(cb_zb_sync, 1);
        pb_row<KT>(out_zb_rd);
        cb_reserve_back(cb_zb_sync, 1);   // UNPACK popped cb_zb_sync after reading slot r & 1
        cb_push_back(cb_out, CT);
#else
        pb_row<KT>();
#endif
        pack_reconfig_data_format(cb_hid);   // the next row's packs assume the bf16 hidden's format
#endif
    }
}
