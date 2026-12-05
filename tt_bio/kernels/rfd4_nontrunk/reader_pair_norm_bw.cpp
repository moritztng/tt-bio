// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN backward reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Reads x [B, N, N, C] (fp32), g [B, N, N, C] (bf16 or fp32), lnw [1, 1, 1, C] (fp32),
//   gamma [B, 1, 1, C] (fp32) with per-core bank_shift across all 8 GDDR6 channels.
//   Streams raw lnw/gamma into cb_raw so TRISC broadcasts row 0 via FPU unary_bcast<ROW>.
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

}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t lnw_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t gam_addr = get_common_arg_val<uint32_t>(3);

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
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
    constexpr uint32_t cb_raw = tt::CBIndex::c_14;

    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto lnw_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto gam_args = TensorAccessorArgs<lnw_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto slnw = TensorAccessor(lnw_args, lnw_addr);
    const auto sgam = TensorAccessor(gam_args, gam_addr);

    const uint32_t tw = get_tile_size(cb_raw);
    const uint32_t b_off = batch_idx * Wt;
    cb_reserve_back(cb_raw, 2 * Wt);
    const uint32_t base_lnw = get_write_ptr(cb_raw);
    const uint32_t base_gam = base_lnw + Wt * tw;
    uint32_t j = bank_shift;
    for (uint32_t k = 0; k < Wt; ++k) {
        noc_async_read_page(j, slnw, base_lnw + k * tw);
        noc_async_read_page(b_off + j, sgam, base_gam + k * tw);
        if (++j == Wt) {
            j = 0;
        }
    }
    fill_f32_tile(cb_scaler, INV_C_BITS);
    noc_async_read_barrier();
    cb_push_back(cb_raw, 2 * Wt);

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tg = get_tile_size(cb_g);
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_reserve_back(cb_x, Wt);
        cb_reserve_back(cb_g, Wt);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wg = get_write_ptr(cb_g);
        j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k, wx += tx, wg += tg) {
            noc_async_read_page(page + j, sx, wx);
            noc_async_read_page(page + j, sg, wg);
            if (++j == Wt) {
                j = 0;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Wt);
        cb_push_back(cb_g, Wt);
    }
}
