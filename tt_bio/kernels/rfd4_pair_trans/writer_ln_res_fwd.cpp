// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm (+ optional Residual Add) forward writer
// (tt_bio/rfd4/pair_trans_fused.py): writes z_new (when WRITE_RES=1) as soon as the residual add
// finishes, overlapping DRAM write with LayerNorm compute, then writes zn.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_res_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_RES = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_out_res = tt::CBIndex::c_17;

    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto res_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const auto sres = TensorAccessor(res_args, out_res_addr);

    const uint32_t tb_out = get_tile_size(cb_out);
    const uint32_t tb_res = WRITE_RES ? get_tile_size(cb_out_res) : 0;

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        if constexpr (WRITE_RES) {
            cb_wait_front(cb_out_res, Wt);
            uint32_t rr = get_read_ptr(cb_out_res);
            for (uint32_t j = 0; j < Wt; ++j, rr += tb_res) {
                noc_async_write_page(page + j, sres, rr);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out_res, Wt);
        }
        cb_wait_front(cb_out, Wt);
        uint32_t ro = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < Wt; ++j, ro += tb_out) {
            noc_async_write_page(page + j, sout, ro);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Wt);
    }
    noc_async_write_barrier();
}
