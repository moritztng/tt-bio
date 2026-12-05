// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass LayerNorm / RMSNorm (+ optional Residual Add + optional stats out)
// forward writer (tt_bio/rfd4/ln_fwd_fused.py).
//
// Drains outputs in compute production order (out_res -> out_mean -> out_rstd -> out)
// with bank-staggered full-row writes (`bank_shift = core_idx % Wt`), one
// `noc_async_writes_flushed()` per row, and one `noc_async_write_barrier()` at exit.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_res_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_rstd_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_mean_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_RES = get_compile_time_arg_val(1);
    constexpr uint32_t WRITE_RSTD = get_compile_time_arg_val(2);
    constexpr uint32_t WRITE_MEAN = get_compile_time_arg_val(3);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_res = tt::CBIndex::c_17;
    constexpr uint32_t cb_out_rstd = tt::CBIndex::c_18;
    constexpr uint32_t cb_out_mean = tt::CBIndex::c_19;

    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto rstd_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto mean_args = TensorAccessorArgs<rstd_args.next_compile_time_args_offset()>();

    const auto sout = TensorAccessor(out_args, out_addr);
    const auto sres = TensorAccessor(res_args, out_res_addr);
    const auto srstd = TensorAccessor(rstd_args, out_rstd_addr);
    const auto smean = TensorAccessor(mean_args, out_mean_addr);

    const uint32_t tb_out = get_tile_size(cb_out);
    const uint32_t tb_res = WRITE_RES ? get_tile_size(cb_out_res) : 0;

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_idx = first_row + r;
        const uint32_t page = row_idx * Wt;

        if constexpr (WRITE_RES) {
            cb_wait_front(cb_out_res, Wt);
            const uint32_t rr = get_read_ptr(cb_out_res);
            uint32_t j = bank_shift;
            for (uint32_t k = 0; k < Wt; ++k) {
                noc_async_write_page(page + j, sres, rr + j * tb_res);
                if (++j == Wt) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_res, Wt);
        }

        if constexpr (WRITE_MEAN) {
            cb_wait_front(cb_out_mean, 1);
            noc_async_write_page(row_idx, smean, get_read_ptr(cb_out_mean));
            noc_async_writes_flushed();
            cb_pop_front(cb_out_mean, 1);
        }

        if constexpr (WRITE_RSTD) {
            cb_wait_front(cb_out_rstd, 1);
            noc_async_write_page(row_idx, srstd, get_read_ptr(cb_out_rstd));
            noc_async_writes_flushed();
            cb_pop_front(cb_out_rstd, 1);
        }

        constexpr uint32_t CH4 = (Wt % 4 == 0) ? 4 : ((Wt % 2 == 0) ? 2 : 1);
        for (uint32_t i = 0; i < Wt; i += CH4) {
            cb_wait_front(cb_out, CH4);
            const uint32_t ro = get_read_ptr(cb_out);
            uint32_t j = bank_shift % CH4;
            for (uint32_t k = 0; k < CH4; ++k) {
                noc_async_write_page(page + i + j, sout, ro + j * tb_out);
                if (++j == CH4) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, CH4);
        }
    }
    noc_async_write_barrier();
}
