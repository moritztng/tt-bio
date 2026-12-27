// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// SFPU helpers shared by the pair kernels: the gates' sigmoid and the transition's silu as polynomials, and a
// round-to-nearest-even of DST to bf16 ahead of a pack.
#pragma once

#if defined(TRISC_MATH) || (defined(TRISC_PACK) && (defined(WS_PACK_SILU) || defined(T1_PSIG) || defined(T2_PSIG) || defined(TAIL_PG) || defined(GATE_PACK_THREAD) || defined(GATE_LUT2)))
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {
// The packer thread's nostall SFPU passes wait only for their own dest-address write. Blackhole has a stall condition
// for that (CFGEXU); Wormhole does not, so there they wait on MATH, as the LLK's own SFPU start does.
#ifdef ARCH_BLACKHOLE
constexpr uint32_t SIG_PACK_STALL = p_stall::CFGEXU;
#else
constexpr uint32_t SIG_PACK_STALL = p_stall::MATH;
#endif
// Two polynomial sigmoids, sigmoid(x) = 0.5 + sign(x) * h, h(0) = 0, output inside (0, 1):
// V 1: h a degree-8 polynomial in t = min(|x| / 9, 1), fitted (weighted minimax) to sigmoid(9 t) - 0.5 on [0, 1].
//      Max |error| 3.0e-4 over all x in float32 (bf16's half-ULP is 1-2e-3 above 0.25).
// V 2: h a degree-6 polynomial in a = min(|x|, 7) itself, every coefficient exact in fp16
//      (perf/spd_fastmode/silu_fit.py fits it and emulates this float32 Horner order). Max |error| 7.4e-4, so silu
//      is within 7.4e-4 relative for x > 1 and |x| * 7.4e-4 at most below (0.005 at x = -7).
// metal's sigmoid / silu under fp32 dest run the accurate exp and a two-step reciprocal: the sigmoid was 3.3 of
// gin_moved's 7.3 ms at 736 on WH, the silu ~85 % of pair_swiglu_ws (perf/spd_fastmode/ws_attr.py).
//
// Cost is SFPU instruction issue, so the coefficients stay out of the loop: three sit in the programmable constant
// registers (_sig_init_, run per tile because every metal SFPU init reprograms them), the rest load once per pass
// or per face, and two SFPI rows run per pass so each Horner step's MAD latency is covered by the other row's
// instead of an SFPNOP. That needs every LREG, which an out-of-line SFPI function does not get: compiled out of
// line the loop falls back to SFPMOV / SFPNOP chains (no faster than one row) or GCC's reload ICEs, and the JIT
// outlines a face function it receives as a function pointer once a kernel has several call sites. So the tile
// wrappers hand the LLK an always_inline lambda. Executed SFPU instructions per tile at the JIT's -Os against the
// one-row form with every coefficient a 32-bit immediate (perf/sfpu_count --rev 904d0a98e, WH): V 1 sigmoid
// 1440 -> 720, silu / gate 1536 -> 816; V 2 silu 1056 -> 616. Same operations in the same order on every element,
// so the output is bit-identical to that form.
template <uint32_t V>
inline void _sig_init_() {
    if constexpr (V == 2) {
        sfpi::vConstFloatPrgm0 = 0.007404327392578125f;
        sfpi::vConstFloatPrgm1 = -0.0260009765625f;
        sfpi::vConstFloatPrgm2 = -0.0027103424072265625f;
    } else {
        sfpi::vConstFloatPrgm0 = -135.66062927246094f;
        sfpi::vConstFloatPrgm1 = 89.25188446044922f;
        sfpi::vConstFloatPrgm2 = -29.09324073791504f;
    }
}

// t (V 1) or a (V 2) of row x, as the one-row form computes it; k the 1/9 scale (V 1).
template <uint32_t V>
__attribute__((always_inline)) inline sfpi::vFloat _sig_t_(sfpi::vFloat x, sfpi::vFloat k) {
    sfpi::vFloat t = sfpi::abs(x);
    if constexpr (V != 2) t = t * k;
    sfpi::vFloat lim = V == 2 ? 7.0f : 1.0f;
    sfpi::vec_min_max(t, lim);
    return t;
}

// MUL false: row <- sigmoid(row + GOFF). MUL true: row <- row * sigmoid(row + GOFF), i.e. silu at GOFF 0 and the
// gate multiply otherwise (trimul_gin_moved's FUSE path: neither product is packed and read back). GOFF is a template
// argument because the JIT's LTO compiles this out of line, where a runtime DST offset turns every load of it into an
// instruction built in a GPR and stored to the instruction buffer.
template <uint32_t V, bool MUL, uint32_t GOFF = 0, int ITERATIONS = 8>
__attribute__((always_inline)) inline void _sig_rows_() {
    static_assert(ITERATIONS % 2 == 0);
    // Hoisted per face: the two leading coefficients. The 1/9 scale (V 1) loads per pass: hoisted too it is one
    // LREG more than the loop has once the function is compiled out of line, and GCC's reload ICEs.
    const sfpi::vFloat ch = V == 2 ? 3.552436828613281e-05f : 9.57322883605957f;
    const sfpi::vFloat cl = V == 2 ? -0.0008435249328613281f : -51.5362548828125f;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS / 2; d++) {
        const sfpi::vFloat k = V == 2 ? 0.0f : 0.1111111119389534f;
        sfpi::vFloat t0 = _sig_t_<V>(sfpi::dst_reg[GOFF], k);
        sfpi::vFloat t1 = _sig_t_<V>(sfpi::dst_reg[GOFF + 1], k);
        sfpi::vFloat h0 = t0 * ch + cl;
        sfpi::vFloat h1 = t1 * ch + cl;
        if constexpr (V != 2) {
            sfpi::vFloat c = 114.75630187988281f;
            h0 = h0 * t0 + c;
            h1 = h1 * t1 + c;
        }
        h0 = h0 * t0 + sfpi::vConstFloatPrgm0;
        h1 = h1 * t1 + sfpi::vConstFloatPrgm0;
        h0 = h0 * t0 + sfpi::vConstFloatPrgm1;
        h1 = h1 * t1 + sfpi::vConstFloatPrgm1;
        h0 = h0 * t0 + sfpi::vConstFloatPrgm2;
        h1 = h1 * t1 + sfpi::vConstFloatPrgm2;
        if constexpr (V == 2) {
            sfpi::vFloat c = 0.2529296875f;
            h0 = h0 * t0 + c;
            h1 = h1 * t1 + c;
        } else {
            sfpi::vFloat c = 0.9815341234207153f;
            h0 = h0 * t0 + c;
            h1 = h1 * t1 + c;
            c = 2.2268805503845215f;
            h0 = h0 * t0 + c;
            h1 = h1 * t1 + c;
        }
        h0 = sfpi::setsgn(h0 * t0, sfpi::vFloat(sfpi::dst_reg[GOFF])) + 0.5f;
        h1 = sfpi::setsgn(h1 * t1, sfpi::vFloat(sfpi::dst_reg[GOFF + 1])) + 0.5f;
        if constexpr (MUL) {
            sfpi::dst_reg[0] = sfpi::dst_reg[0] * h0;
            sfpi::dst_reg[1] = sfpi::dst_reg[1] * h1;
        } else {
            sfpi::dst_reg[0] = h0;
            sfpi::dst_reg[1] = h1;
        }
        sfpi::dst_reg += 2;
    }
}

// Round DST to bf16, nearest-even, so the pack that follows is exact. The fp32 -> bf16 pack from DST
// truncates: the resident tail's z + p * sigmoid(g) came out a full bf16 ULP short toward zero on
// 0.18 % of elements, rel_rms 0.0024 to float64 where one rounding gives 0.0014 (epi2_diag.py).
template <int ITERATIONS = 8>
inline void _round_bf16_rne_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = sfpi::reinterpret<sfpi::vFloat>(sfpi::float_to_fp16b(v, sfpi::RoundMode::NearestEven));
        sfpi::dst_reg++;
    }
}
}  // namespace sfpu
}  // namespace ckernel
#endif  // TRISC_MATH, or TRISC_PACK under WS_PACK_SILU / T1_PSIG / T2_PSIG / TAIL_PG

// V is the kernels' SIGPOLY compile-time arg: 1 the degree-8 polynomial, 2 the degree-6 one.
template <uint32_t V = 1>
ALWI void sigmoid_poly_tile(uint32_t idst) {
    MATH((ckernel::sfpu::_sig_init_<V>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, false>(); }, idst, (int)VectorMode::RC)));
}

template <uint32_t V = 1>
ALWI void sigmoid_poly_tile_noinit(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, false>(); }, idst, (int)VectorMode::RC)));
}

template <uint32_t V = 1>
ALWI void sigmoid_poly_init() {
    MATH((ckernel::sfpu::_sig_init_<V>()));
}

template <uint32_t V = 1>
ALWI void silu_poly_v_tile(uint32_t idst) {
    MATH((ckernel::sfpu::_sig_init_<V>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, true>(); }, idst, (int)VectorMode::RC)));
}
ALWI void silu_poly_tile(uint32_t idst) { silu_poly_v_tile<1>(idst); }
ALWI void silu_poly6_tile(uint32_t idst) { silu_poly_v_tile<2>(idst); }

// silu_poly_v_tile issued by the packer thread, on the dest half the packer holds; the caller points the SFPU at that
// half first (pair_swiglu_ws's WS_PACK_SILU, as kernels/fc12g). Same instructions on the same values: bit-identical.
#if defined(WS_PACK_SILU) || defined(T1_PSIG) || defined(T2_PSIG) || defined(TAIL_PG) || defined(GATE_PACK_THREAD)
template <uint32_t V = 1>
ALWI void sigmoid_poly_tile_pack(uint32_t idst) {
    PACK((ckernel::sfpu::_sig_init_<V>()));
    PACK((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, false>(); }, idst, (int)VectorMode::RC)));
}

// gate_poly_tile issued by the packer thread on the dest half it holds (trimul_in_t1's T1FGATE).
template <uint32_t V, uint32_t GAP>
ALWI void gate_poly_tile_pack(uint32_t ip) {
    PACK((ckernel::sfpu::_sig_init_<V>()));
    PACK((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, true, GAP * 32>(); }, ip, (int)VectorMode::RC)));
}

// Same as gate_poly_tile_pack without _llk_math_eltwise_unary_sfpu_start_'s STALLWAIT(STALL_SFPU, MATH),
// which serializes TRISC_PACK SFPU behind TRISC_MATH FPU on the opposite DST half. Caller must have already
// waited on MATH_PACK with STALL_SFPU | STALL_CFG before invoking.
#if defined(TRISC_PACK) && (defined(GATE_PACK_THREAD) || defined(T1_PSIG) || defined(T2_PSIG) || defined(WS_PACK_SILU) || defined(TAIL_PG))
namespace ckernel {
namespace sfpu {
template <uint32_t V, uint32_t GAP, uint32_t NTILES = 1, bool DO_INIT = true>
ALWI void _gate_poly_tiles_pack_nostall_(uint32_t ip0) {
    if constexpr (DO_INIT) _sig_init_<V>();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(ip0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (uint32_t face = 0; face < 4 * NTILES; face++) {
        _sig_rows_<V, true, GAP * 32>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    math::clear_dst_reg_addr();
}

template <uint32_t V, uint32_t GAP>
ALWI void _gate_poly_pack_nostall_(uint32_t ip) {
    _gate_poly_tiles_pack_nostall_<V, GAP, 1, true>(ip);
}

template <uint32_t V, uint32_t NTILES = 1, bool DO_INIT = true>
ALWI void _sigmoid_poly_tiles_pack_nostall_(uint32_t idst0) {
    if constexpr (DO_INIT) _sig_init_<V>();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (uint32_t face = 0; face < 4 * NTILES; face++) {
        _sig_rows_<V, false, 0>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    math::clear_dst_reg_addr();
}
}  // namespace sfpu
}  // namespace ckernel
#endif

template <uint32_t V = 1>
ALWI void sigmoid_poly_pack_init() {
    PACK((ckernel::sfpu::_sig_init_<V>()));
}

template <uint32_t V = 1, bool DO_INIT = true>
ALWI void sigmoid_poly_tile_pack_nostall(uint32_t idst) {
    PACK((ckernel::sfpu::_sigmoid_poly_tiles_pack_nostall_<V, 1, DO_INIT>(idst)));
}

template <uint32_t V = 1, uint32_t NTILES = 4, bool DO_INIT = false>
ALWI void sigmoid_poly_tiles_pack_nostall(uint32_t idst0) {
    PACK((ckernel::sfpu::_sigmoid_poly_tiles_pack_nostall_<V, NTILES, DO_INIT>(idst0)));
}

#if defined(GATE_PACK_THREAD) || defined(T1_PSIG)
template <uint32_t V, uint32_t GAP>
ALWI void gate_poly_tile_pack_nostall(uint32_t ip) {
    PACK((ckernel::sfpu::_gate_poly_pack_nostall_<V, GAP>(ip)));
}

template <uint32_t V, uint32_t GAP, uint32_t NTILES = 2, bool DO_INIT = false>
ALWI void gate_poly_tiles_pack_nostall(uint32_t ip0) {
    PACK((ckernel::sfpu::_gate_poly_tiles_pack_nostall_<V, GAP, NTILES, DO_INIT>(ip0)));
}
#endif

template <uint32_t V = 2>
ALWI void silu_poly_v_tile_pack(uint32_t idst) {
    PACK((ckernel::sfpu::_sig_init_<V>()));
    PACK((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, true>(); }, idst, (int)VectorMode::RC)));
}

// Same as silu_poly_v_tile_pack without _llk_math_eltwise_unary_sfpu_start_'s STALLWAIT(STALL_SFPU, MATH),
// so TRISC_PACK SFPU overlaps TRISC_MATH FPU on the opposite DST half, and with _sig_init_<V> hoisted by the caller.
// Caller must wait on MATH_PACK with STALL_SFPU | STALL_CFG before invoking. Bit-identical to silu_poly_v_tile_pack.
#if defined(TRISC_PACK) && defined(WS_PACK_SILU)
namespace ckernel {
namespace sfpu {
template <uint32_t V>
ALWI void _silu_poly_pack_nostall_(uint32_t idst) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst);
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (int face = 0; face < 4; face++) {
        _sig_rows_<V, true>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    math::clear_dst_reg_addr();
}
}  // namespace sfpu
}  // namespace ckernel
#endif

#ifdef WS_PACK_SILU
template <uint32_t V = 2>
ALWI void silu_poly_v_init_pack() {
    PACK((ckernel::sfpu::_sig_init_<V>()));
}

template <uint32_t V = 2>
ALWI void silu_poly_v_tile_pack_nostall(uint32_t idst) {
    PACK((ckernel::sfpu::_silu_poly_pack_nostall_<V>(idst)));
}
#endif

#endif  // WS_PACK_SILU / T1_PSIG / T2_PSIG / TAIL_PG / GATE_PACK_THREAD

// LUT2 silu stands on its own guard: a caller may arm ws_lut2 without any packer feature
// (ESMFold2 does -- pair_swiglu_ws passes silu_poly=3 with pack_silu False), and both the SFPU
// primitives below and the MATH-thread wrapper have to exist for it. The pack-thread wrappers
// inside keep their own WS_PACK_SILU guard.
#ifdef WS_SILU_LUT2
// Blackhole SFPLUTFP32 6-entry TABLE1 piecewise-linear tanh(u) for silu(x) = u * tanh(u) + u, u = 0.5 * x.
// TABLE1 breakpoints on |u| are [0, 0.5, 1.0, 1.5, 2.0, 3.0, inf] (|x| up to 6.0, saturated exact >= 6.0).
// 5 SFPU instructions/row (vs ~19 for silu_poly6): N(0,2) rel_rms = 0.00309, max_abs = 0.0154, exact at x = 0.
#if defined(TRISC_MATH) || (defined(TRISC_PACK) && defined(WS_PACK_SILU))
namespace ckernel {
namespace sfpu {
ALWI void _lut2_load_imm32_(uint32_t dest, uint32_t val) {
    TT_SFPLOADI(dest, 10, val & 0xFFFFu);
    TT_SFPLOADI(dest, 8, (val >> 16) & 0xFFFFu);
}

// On Wormhole B0, TT_OP_SFPLOAD / TT_OP_SFPSTORE have a 2-bit sfpu_addr_mode at bit 14; passing ADDR_MOD_7
// overflows bit 2 into instr_mod0 (FP16A instead of DEFAULT). Select ADDR_MOD_7 via set_addr_mod_base() + ADDR_MOD_3.
#ifdef ARCH_BLACKHOLE
constexpr uint32_t SILU_LUT2_AMOD = ADDR_MOD_7;
#else
constexpr uint32_t SILU_LUT2_AMOD = ADDR_MOD_3;
#endif

ALWI void _silu_lut2_init_() {
#ifndef ARCH_BLACKHOLE
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
#endif
    sfpi::vConstFloatPrgm0 = 0.5f;
    // TABLE1 breakpoints on |u| = |0.5*x|: [0, 0.5, 1.0, 1.5, 2.0, 3.0, inf] (|x| up to 6.0)
    // Weighted fit to tanh(|u|) on each interval; exact at x = 0 and |x| >= 6.0 (N(0,2) rel_rms=0.00304, max=0.0148)
    // A0=0.8989 (0x3B31), A1=0.5820 (0x38A8); B0=0.01831 (0x24B0), B1=0.1915 (0x3221)
    _lut2_load_imm32_(0, 0x38A83B31u);
    _lut2_load_imm32_(4, 0x322124B0u);
    // A2=0.2783 (0x3474), A3=0.1141 (0x2F4E); B2=0.4956 (0x37EE), B3=0.7393 (0x39EA)
    _lut2_load_imm32_(1, 0x2F4E3474u);
    _lut2_load_imm32_(5, 0x39EA37EEu);
    // A4=0.02776 (0x271B), A5=0.0 (0x7C00 in SFPLUTFP32 fp16); B4=0.9150 (0x3B52), B5=1.0 (0x3C00)
    _lut2_load_imm32_(2, 0x7C00271Bu);
    _lut2_load_imm32_(6, 0x3C003B52u);
}

template <int D>
ALWI void _silu_lut2_row_() {
    constexpr uint32_t off = 2 * D;
    // L3 = u = 0.5 * x; L7 = tanh(u) via SFPLUTFP32 TABLE1 | SGN_RETAIN (mod0=6); L3 = u * L7 + u.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, SILU_LUT2_AMOD, off);
    TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
#ifndef ARCH_BLACKHOLE
    // WH B0 SFPU has no RAW scoreboard: 1 delay slot between SFPMUL->SFPLUTFP32->SFPMAD->SFPSTORE.
    TTI_SFPNOP;
#endif
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
#ifndef ARCH_BLACKHOLE
    TTI_SFPNOP;
#endif
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, 0);
#ifndef ARCH_BLACKHOLE
    TTI_SFPNOP;
#endif
    TTI_SFPSTORE(p_sfpu::LREG3, 0, SILU_LUT2_AMOD, off);
}

template <int ITERATIONS = 8>
__attribute__((always_inline)) inline void _silu_lut2_rows_() {
    static_assert(ITERATIONS == 8);
    _silu_lut2_row_<0>();
    _silu_lut2_row_<1>();
    _silu_lut2_row_<2>();
    _silu_lut2_row_<3>();
    _silu_lut2_row_<4>();
    _silu_lut2_row_<5>();
    _silu_lut2_row_<6>();
    _silu_lut2_row_<7>();
}

#if defined(TRISC_PACK) && defined(WS_PACK_SILU)
template <uint32_t NTILES = 1>
ALWI void _silu_lut2_tiles_pack_nostall_(uint32_t idst0) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(idst0);
#ifndef ARCH_BLACKHOLE
    math::set_addr_mod_base();
#endif
    TTI_STALLWAIT(p_stall::STALL_SFPU, SIG_PACK_STALL);
#pragma GCC unroll 0
    for (uint32_t face = 0; face < 4 * NTILES; face++) {
        _silu_lut2_rows_<8>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
#ifndef ARCH_BLACKHOLE
    math::clear_addr_mod_base();
#endif
    math::clear_dst_reg_addr();
}

ALWI void _silu_lut2_pack_nostall_(uint32_t idst) {
    _silu_lut2_tiles_pack_nostall_<1>(idst);
}
#endif
}  // namespace sfpu
}  // namespace ckernel
#endif

#ifdef WS_PACK_SILU
ALWI void silu_lut2_init_pack() { PACK((ckernel::sfpu::_silu_lut2_init_())); }
ALWI void silu_lut2_tile_pack_nostall(uint32_t idst) { PACK((ckernel::sfpu::_silu_lut2_pack_nostall_(idst))); }
template <uint32_t NTILES = 4>
ALWI void silu_lut2_tiles_pack_nostall(uint32_t idst0) {
    PACK((ckernel::sfpu::_silu_lut2_tiles_pack_nostall_<NTILES>(idst0)));
}
ALWI void silu_lut2_tile_pack(uint32_t idst) {
    PACK((ckernel::sfpu::_silu_lut2_init_()));
    PACK((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_silu_lut2_rows_<8>(); }, idst, (int)VectorMode::RC)));
}
#endif
// The MATH-thread wrapper, reached by pair_swiglu_ws/compute.cpp whenever WS_SILU_LUT2 is set.
ALWI void silu_lut2_tile(uint32_t idst) {
    MATH((ckernel::sfpu::_silu_lut2_init_()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_silu_lut2_rows_<8>(); }, idst, (int)VectorMode::RC)));
}
#endif  // WS_SILU_LUT2
#ifdef TAIL_PG
// round_bf16_rne_tile issued by the packer thread on the dest half it holds (triatt_tail's TAIL_PG).
ALWI void round_bf16_rne_tile_pack(uint32_t idst) {
    PACK((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_round_bf16_rne_(); }, idst, (int)VectorMode::RC)));
}
#endif

ALWI void round_bf16_rne_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        ckernel::sfpu::_round_bf16_rne_<8>, idst, (int)VectorMode::RC)));
}

// DST tile ip <- tile ip * sigmoid(tile ip + GAP), sigmoid as sigmoid_poly_tile<V> (V 1 or 2).
template <uint32_t V, uint32_t GAP>
ALWI void gate_poly_tile(uint32_t ip) {
    MATH((ckernel::sfpu::_sig_init_<V>()));
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_sig_rows_<V, true, GAP * 32>(); }, ip, (int)VectorMode::RC)));
}
