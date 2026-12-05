// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused LayerNorm + Residual-Grad backward writer (tt_bio/rfd4/pair_trans_fused.py).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_W = get_compile_time_arg_val(1);
    constexpr uint32_t DO_BETA = get_compile_time_arg_val(2);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_wo_gn = tt::CBIndex::c_20;

    constexpr auto d_args = TensorAccessorArgs<3>();
    const auto sd = TensorAccessor(d_args, dst_addr);
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_wait_front(cb_out, Wt);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < Wt; ++j, rd += tb) {
            noc_async_write_page(page + j, sd, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Wt);
    }

    if constexpr (DO_W) {
        constexpr auto p_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
        const uint32_t core = get_arg_val<uint32_t>(2);
        const auto sgn = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1));
        const uint32_t ta = get_tile_size(cb_wo_gn);
        if (num_rows > 0) {
            cb_wait_front(cb_wo_gn, Wt);
            uint32_t ra = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Wt; ++j, ra += ta) {
                noc_async_write_page(core * Wt + j, sgn, ra);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_wo_gn, Wt);
            if constexpr (DO_BETA) {
                const auto sb = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));
                cb_wait_front(cb_wo_gn, Wt);
                uint32_t rb = get_read_ptr(cb_wo_gn);
                for (uint32_t j = 0; j < Wt; ++j, rb += ta) {
                    noc_async_write_page(core * Wt + j, sb, rb);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_wo_gn, Wt);
            }
        }
    }
    noc_async_write_barrier();
}
