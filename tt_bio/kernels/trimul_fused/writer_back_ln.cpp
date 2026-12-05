// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused move_back + out_norm writer (P=2, R=16 rows/unit).
// Streams Ct normalized tiles per row to [B, N, N, C] with noc_async_writes_flushed().
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t R = 16;
    constexpr uint32_t N = Nt * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t cb_out = 16;

    constexpr auto d_args = TensorAccessorArgs<2>();
    const auto sd = TensorAccessor(d_args, dst_addr);
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t i_base = b * N + it * 32 + part * R;

        for (uint32_t il = 0; il < R; ++il) {
            const uint32_t page = ((i_base + il) * Nt + jt) * Ct;
            cb_wait_front(cb_out, Ct);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < Ct; ++t) {
                noc_async_write_page(page + t, sd, rd);
                rd += tb;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Ct);
        }
    }
    noc_async_write_barrier();
}
