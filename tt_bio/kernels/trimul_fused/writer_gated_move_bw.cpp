// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move BACKWARD writer (multi-core, write-only NOC1).
// Writes dp and dg directly into grad_slab (PACKED_GRAD) or standalone [B, N, N, C] outputs.
// Uses noc_async_writes_flushed() per group and a single noc_async_write_barrier() at exit.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_off = get_common_arg_val<uint32_t>(0);
    const uint32_t g_off = get_common_arg_val<uint32_t>(1);
    const uint32_t dp_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t dg_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t Ctw = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_dp = get_compile_time_arg_val(0);
    constexpr uint32_t cb_dg = get_compile_time_arg_val(1);
    constexpr uint32_t TILE_HEIGHT = 32;
    constexpr auto dp_args = TensorAccessorArgs<2>();
    constexpr auto dg_args = TensorAccessorArgs<dp_args.next_compile_time_args_offset()>();
    const auto dp = TensorAccessor(dp_args, dp_addr);
    const auto dg = TensorAccessor(dg_args, dg_addr);

    const uint32_t tile_bytes = get_tile_size(cb_dp);
    const uint32_t N = Nt * TILE_HEIGHT;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t row_in = Nt * Ctw;
    const uint32_t groups_per_b = Nt * NtCt;

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        cb_wait_front(cb_dp, TILE_HEIGHT);
        cb_wait_front(cb_dg, TILE_HEIGHT);
        uint32_t ldp = get_read_ptr(cb_dp);
        uint32_t ldg = get_read_ptr(cb_dg);
#ifdef PACKED_GRAD
        const uint32_t base_in = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ctw;
        uint32_t op = base_in + p_off + ct;
        uint32_t og = base_in + g_off + ct;
        for (uint32_t il = 0; il < TILE_HEIGHT; ++il) {
            noc_async_write_page(op, dp, ldp);
            noc_async_write_page(og, dg, ldg);
            ldp += tile_bytes;
            ldg += tile_bytes;
            op += row_in;
            og += row_in;
        }
#else
        uint32_t op = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ct + ct;
        for (uint32_t il = 0; il < TILE_HEIGHT; ++il) {
            noc_async_write_page(op, dp, ldp);
            noc_async_write_page(op, dg, ldg);
            ldp += tile_bytes;
            ldg += tile_bytes;
            op += NtCt;
        }
#endif
        noc_async_writes_flushed();
        cb_pop_front(cb_dp, TILE_HEIGHT);
        cb_pop_front(cb_dg, TILE_HEIGHT);
    }
    noc_async_write_barrier();
}
