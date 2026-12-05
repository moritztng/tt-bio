// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move reader (multi-core).
// Reads value slice `p` and gate slice `g` from wide fused projection xw [B, N, N, Cw]
// (N, C, Cw multiples of 32) in (b, it, jt, ct) groups, 4 tiles per DRAM barrier.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_off = get_common_arg_val<uint32_t>(1);
    const uint32_t g_off = get_common_arg_val<uint32_t>(2);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t Ctw = get_arg_val<uint32_t>(4);
    const uint32_t group_stride = get_arg_val<uint32_t>(5);
    const uint32_t group_wrap_hi = get_arg_val<uint32_t>(6);
    const uint32_t group_wrap_lo = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t TILE_HEIGHT = 32;
    constexpr uint32_t GRAN = 4;

    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(src_args, src_addr);
    const uint32_t tile_bytes = get_tile_size(cb_p);

    const uint32_t N = Nt * TILE_HEIGHT;
    const uint32_t row_stride = Nt * Ctw;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    uint32_t group = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        const uint32_t first_page = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ctw;
        uint32_t p_page = first_page + p_off + ct;
        uint32_t g_page = first_page + g_off + ct;

        for (uint32_t il = 0; il < TILE_HEIGHT; il += GRAN) {
            cb_reserve_back(cb_p, GRAN);
            cb_reserve_back(cb_g, GRAN);
            uint32_t lp = get_write_ptr(cb_p);
            uint32_t lg = get_write_ptr(cb_g);
            for (uint32_t k = 0; k < GRAN; ++k) {
                noc_async_read_page(p_page, s, lp);
                noc_async_read_page(g_page, s, lg);
                lp += tile_bytes;
                lg += tile_bytes;
                p_page += row_stride;
                g_page += row_stride;
            }
            noc_async_read_barrier();
            cb_push_back(cb_p, GRAN);
            cb_push_back(cb_g, GRAN);
        }

        group += group_stride;
        if (group == group_wrap_hi) {
            group = group_wrap_lo;
        }
    }
}
