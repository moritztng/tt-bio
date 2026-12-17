// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole bank-local fused L1 elementwise kernel (tt_bio/dit_ew.py):
//   MODE=0: sigmoid(x)
//   MODE=1: sigmoid(g) * a
//   MODE=2: silu(g) * a * b
// Uses Blackhole SFPLUTFP32 TABLE1 piecewise-linear tanh(0.5*x) (5 SFPU instr/row, same table as
// pair_swiglu_ws ws_lut2) and FPU mul_tiles for the products.
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {
ALWI void _ew_load_imm32_(uint32_t dest, uint32_t val) {
    TT_SFPLOADI(dest, 10, val & 0xFFFFu);
    TT_SFPLOADI(dest, 8, (val >> 16) & 0xFFFFu);
}

ALWI void _ew_lut2_init_() {
    sfpi::vConstFloatPrgm0 = 0.5f;
    // TABLE1 breakpoints on |u| = |0.5*x|: [0, 0.5, 1.0, 1.5, 2.0, 3.0, inf]
    _ew_load_imm32_(0, 0x38A83B31u);
    _ew_load_imm32_(4, 0x322124B0u);
    _ew_load_imm32_(1, 0x2F4E3474u);
    _ew_load_imm32_(5, 0x39EA37EEu);
    _ew_load_imm32_(2, 0x7C00271Bu);
    _ew_load_imm32_(6, 0x3C003B52u);
}

template <int D, bool IS_SILU>
ALWI void _ew_lut2_row_() {
    constexpr uint32_t off = 2 * D;
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, off);
    TTI_SFPMUL(p_sfpu::LREG3, 12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    TTI_SFPLUTFP32(p_sfpu::LREG7, 6);
    if constexpr (IS_SILU) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG7, p_sfpu::LREG3, p_sfpu::LREG3, 0);
    } else {
        TTI_SFPMAD(p_sfpu::LREG7, 12, 12, p_sfpu::LREG3, 0);
    }
    TTI_SFPSTORE(p_sfpu::LREG3, 0, ADDR_MOD_7, off);
}

template <bool IS_SILU>
__attribute__((always_inline)) inline void _ew_lut2_rows_() {
    _ew_lut2_row_<0, IS_SILU>();
    _ew_lut2_row_<1, IS_SILU>();
    _ew_lut2_row_<2, IS_SILU>();
    _ew_lut2_row_<3, IS_SILU>();
    _ew_lut2_row_<4, IS_SILU>();
    _ew_lut2_row_<5, IS_SILU>();
    _ew_lut2_row_<6, IS_SILU>();
    _ew_lut2_row_<7, IS_SILU>();
}
}  // namespace sfpu
}  // namespace ckernel
#endif

ALWI void ew_lut2_init() { MATH((ckernel::sfpu::_ew_lut2_init_())); }
template <bool IS_SILU>
ALWI void ew_lut2_tile(uint32_t idst) {
    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
        []() __attribute__((always_inline)) { ckernel::sfpu::_ew_lut2_rows_<IS_SILU>(); }, idst, (int)VectorMode::RC)));
}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0); // 0=SIG, 1=SIG_MUL, 2=SILU_MUL3
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t FAST_SIG = get_compile_time_arg_val(2); // 0=exact SFPU, 1=lut2
    const uint32_t nt = get_arg_val<uint32_t>(0);
    constexpr uint32_t cb0 = tt::CBIndex::c_0, cb1 = tt::CBIndex::c_1, cb2 = tt::CBIndex::c_2;
    constexpr uint32_t cb_t0 = tt::CBIndex::c_24, cb_t1 = tt::CBIndex::c_25;
    constexpr uint32_t cb_o = tt::CBIndex::c_16;

    if constexpr (MODE == 0) {
        unary_op_init_common(cb0, cb_o);
        copy_tile_to_dst_init_short(cb0);
        if constexpr (FAST_SIG) ew_lut2_init();
        else sigmoid_tile_init();
        for (uint32_t i = 0; i < nt; i += BLK) {
            const uint32_t n = (nt - i < BLK) ? (nt - i) : BLK;
            cb_wait_front(cb0, n);
            tile_regs_acquire();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb0, j, j);
                if constexpr (FAST_SIG) ew_lut2_tile<false>(j);
                else sigmoid_tile(j);
            }
            tile_regs_commit();
            cb_pop_front(cb0, n);
            cb_reserve_back(cb_o, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_o);
            tile_regs_release();
            cb_push_back(cb_o, n);
        }
    } else if constexpr (MODE == 1) {
        binary_op_init_common(cb1, cb0, cb_o);
        if constexpr (FAST_SIG) ew_lut2_init();
        for (uint32_t i = 0; i < nt; i += BLK) {
            const uint32_t n = (nt - i < BLK) ? (nt - i) : BLK;
            cb_wait_front(cb0, n);
            cb_reserve_back(cb_t0, n);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb0);
            if constexpr (!FAST_SIG) sigmoid_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb0, j, j);
                if constexpr (FAST_SIG) ew_lut2_tile<false>(j);
                else sigmoid_tile(j);
            }
            tile_regs_commit();
            cb_pop_front(cb0, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_t0);
            tile_regs_release();
            cb_push_back(cb_t0, n);

            cb_wait_front(cb_t0, n);
            cb_wait_front(cb1, n);
            cb_reserve_back(cb_o, n);
            tile_regs_acquire();
            mul_tiles_init(cb1, cb_t0);
            for (uint32_t j = 0; j < n; ++j) mul_tiles(cb1, cb_t0, j, j, j);
            tile_regs_commit();
            cb_pop_front(cb_t0, n);
            cb_pop_front(cb1, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_o);
            tile_regs_release();
            cb_push_back(cb_o, n);
        }
    } else {
        binary_op_init_common(cb0, cb1, cb_o);
        if constexpr (FAST_SIG) ew_lut2_init();
        for (uint32_t i = 0; i < nt; i += BLK) {
            const uint32_t n = (nt - i < BLK) ? (nt - i) : BLK;
            cb_wait_front(cb0, n);
            cb_reserve_back(cb_t0, n);
            tile_regs_acquire();
            copy_tile_to_dst_init_short(cb0);
            if constexpr (!FAST_SIG) silu_tile_init();
            for (uint32_t j = 0; j < n; ++j) {
                copy_tile(cb0, j, j);
                if constexpr (FAST_SIG) ew_lut2_tile<true>(j);
                else silu_tile(j);
            }
            tile_regs_commit();
            cb_pop_front(cb0, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_t0);
            tile_regs_release();
            cb_push_back(cb_t0, n);

            cb_wait_front(cb_t0, n);
            cb_wait_front(cb1, n);
            cb_reserve_back(cb_t1, n);
            tile_regs_acquire();
            mul_tiles_init(cb_t0, cb1);
            for (uint32_t j = 0; j < n; ++j) mul_tiles(cb_t0, cb1, j, j, j);
            tile_regs_commit();
            cb_pop_front(cb_t0, n);
            cb_pop_front(cb1, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_t1);
            tile_regs_release();
            cb_push_back(cb_t1, n);

            cb_wait_front(cb_t1, n);
            cb_wait_front(cb2, n);
            cb_reserve_back(cb_o, n);
            tile_regs_acquire();
            mul_tiles_init(cb_t1, cb2);
            for (uint32_t j = 0; j < n; ++j) mul_tiles(cb_t1, cb2, j, j, j);
            tile_regs_commit();
            cb_pop_front(cb_t1, n);
            cb_pop_front(cb2, n);
            tile_regs_wait();
            for (uint32_t j = 0; j < n; ++j) pack_tile(j, cb_o);
            tile_regs_release();
            cb_push_back(cb_o, n);
        }
    }
}
