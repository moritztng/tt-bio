// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN forward reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Reads x [B, N, N, C] (fp32), lnw [1, 1, 1, C] (fp32), gamma [B, 1, 1, C] (fp32),
//   beta [B, 1, 1, C] (fp32) with per-core circular bank_shift = cid % Wt across all 8 GDDR6
//   channels. Pre-broadcasts row 0 of lnw/gamma/beta into all 32 rows once at startup so
//   compute can fuse epilogue ops in DEST with binary_dest_reuse_tiles.
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void fill_f32_tile(uint32_t cb, uint32_t f32_bits) {
    cb_reserve_back(cb, 1);
    uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 1024; ++i) {
        p[i] = f32_bits;
    }
    asm volatile("" ::: "memory");
    cb_push_back(cb, 1);
}

// Broadcast row 0 of a 32x32 fp32 TILE in-place into all 32 rows (4 faces, 16x16 fp32 each).
FORCE_INLINE void bcast_f32_row0_inplace(uint32_t tile_addr) {
    uint32_t* f0 = reinterpret_cast<uint32_t*>(tile_addr);
    uint32_t* f1 = f0 + 256;
    uint32_t* f2 = f0 + 512;
    uint32_t* f3 = f0 + 768;
    uint32_t v0[16], v1[16];
#pragma GCC unroll 8
    for (uint32_t c = 0; c < 16; ++c) {
        v0[c] = f0[c];
        v1[c] = f1[c];
    }
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t off = r << 4;
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 16; ++c) {
            f0[off + c] = v0[c];
            f2[off + c] = v0[c];
            f1[off + c] = v1[c];
            f3[off + c] = v1[c];
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lnw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t gam_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bet_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t batch_idx = get_arg_val<uint32_t>(2);
    const uint32_t bank_shift = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t INV_C_BITS = get_compile_time_arg_val(1);  // fp32 1.0f / C

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_lnw = tt::CBIndex::c_1;
    constexpr uint32_t cb_gam = tt::CBIndex::c_2;
    constexpr uint32_t cb_bet = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;

    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto lnw_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gam_args = TensorAccessorArgs<lnw_args.next_compile_time_args_offset()>();
    constexpr auto bet_args = TensorAccessorArgs<gam_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto slnw = TensorAccessor(lnw_args, lnw_addr);
    const auto sgam = TensorAccessor(gam_args, gam_addr);
    const auto sbet = TensorAccessor(bet_args, bet_addr);

    fill_f32_tile(cb_scaler, INV_C_BITS);

    const uint32_t tw = get_tile_size(cb_lnw);
    const uint32_t b_off = batch_idx * Wt;
    cb_reserve_back(cb_lnw, Wt);
    cb_reserve_back(cb_gam, Wt);
    cb_reserve_back(cb_bet, Wt);
    const uint32_t base_lnw = get_write_ptr(cb_lnw);
    const uint32_t base_gam = get_write_ptr(cb_gam);
    const uint32_t base_bet = get_write_ptr(cb_bet);
    uint32_t j = bank_shift;
    for (uint32_t k = 0; k < Wt; ++k) {
        noc_async_read_page(j, slnw, base_lnw + k * tw);
        noc_async_read_page(b_off + j, sgam, base_gam + k * tw);
        noc_async_read_page(b_off + j, sbet, base_bet + k * tw);
        if (++j == Wt) {
            j = 0;
        }
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < Wt; ++k) {
        bcast_f32_row0_inplace(base_lnw + k * tw);
        bcast_f32_row0_inplace(base_gam + k * tw);
        bcast_f32_row0_inplace(base_bet + k * tw);
    }
    asm volatile("" ::: "memory");
    cb_push_back(cb_lnw, Wt);
    cb_push_back(cb_gam, Wt);
    cb_push_back(cb_bet, Wt);

    const uint32_t tx = get_tile_size(cb_x);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        uint32_t wx = get_write_ptr(cb_x);
        j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k, wx += tx) {
            noc_async_read_page(page + j, sx, wx);
            if (++j == Wt) {
                j = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
    }
}
