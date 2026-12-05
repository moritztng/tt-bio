// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused ReLU backward + bias-grad writer (tt_bio/rfd4/pair_trans_fused.py):
// Writes BLK-tile chunks of dh to DRAM, then writes this core's Wt fp32 bias-grad partial tiles.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t part_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t core_id = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_wo = tt::CBIndex::c_17;

    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto part_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const auto spart = TensorAccessor(part_args, part_addr);

    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t row_base = (first_row + r) * Wt;
        for (uint32_t k0 = 0; k0 < Wt; k0 += BLK) {
            const uint32_t n = (Wt - k0 < BLK) ? (Wt - k0) : BLK;
            cb_wait_front(cb_out, n);
            uint32_t rp = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < n; ++j, rp += tb) {
                noc_async_write_page(row_base + k0 + j, sout, rp);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }

    if (num_rows > 0) {
        const uint32_t ta = get_tile_size(cb_wo);
        cb_wait_front(cb_wo, Wt);
        uint32_t ra = get_read_ptr(cb_wo);
        const uint32_t p_base = core_id * Wt;
        for (uint32_t j = 0; j < Wt; ++j, ra += ta) {
            noc_async_write_page(p_base + j, spart, ra);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_wo, Wt);
    }

    noc_async_write_barrier();
}
