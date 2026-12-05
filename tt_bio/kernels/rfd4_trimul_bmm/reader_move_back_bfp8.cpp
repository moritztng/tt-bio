// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move reader (tt_bio/rfd4/trimul_bmm_fused.py).
// Reads 32 channel tiles per (b, it, jt, ct) group from x [B, C, N, N] (Bfp8_b or Float16_b)
// into cb_raw (c_0, depth 64 = double-buffered) in one DRAM burst per group.
//
// Common runtime args: src_addr.
// Per-core runtime args: first_group, num_groups, Nt, Ct.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_raw = 0;
    constexpr uint32_t TILE_H = 32;

    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(src_args, src_addr);
    const uint32_t tile_bytes = get_tile_size(cb_raw);

    const uint32_t C = Ct * TILE_H;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        cb_reserve_back(cb_raw, TILE_H);
        uint32_t dst = get_write_ptr(cb_raw);
        uint32_t page = (b * C + ct * TILE_H) * NtNt + it * Nt + jt;
        for (uint32_t cl = 0; cl < TILE_H; ++cl, dst += tile_bytes, page += NtNt) {
            noc_async_read_page(page, s, dst);
        }
        noc_async_read_barrier();
        cb_push_back(cb_raw, TILE_H);
    }
}
