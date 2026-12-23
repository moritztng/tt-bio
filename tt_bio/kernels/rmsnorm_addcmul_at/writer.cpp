// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused rms_norm + addcmul_at writer: drains cb_out (WT tiles per row) to DRAM/L1.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto sd = TensorAccessor(dst_args, dst_addr);

    constexpr uint32_t cb_out = 16;
    const uint32_t tile = get_tile_size(cb_out);

    for (uint32_t ri = 0; ri < num_rows; ++ri) {
        const uint32_t row_base = (first_row + ri) * WT;
        for (uint32_t c0 = 0; c0 < WT; c0 += GRAN) {
            const uint32_t n = (WT - c0 < GRAN) ? (WT - c0) : GRAN;
            cb_wait_front(cb_out, n);
            uint32_t rp = get_read_ptr(cb_out);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write(rp, sd.get_noc_addr(row_base + c0 + j), tile);
                rp += tile;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, n);
        }
    }
}
