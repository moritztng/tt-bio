// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication inverse channel-move writer (multi-core).
// Writes output [B, N, N, C] (N, C multiples of 32) from c_16, with optional RPB_SPLIT dual-NOC staging.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t Ct_out = get_common_arg_val<uint32_t>(1);
    const uint32_t ct_off = get_common_arg_val<uint32_t>(2);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t group_stride = get_arg_val<uint32_t>(4);
    const uint32_t group_wrap_hi = get_arg_val<uint32_t>(5);
    const uint32_t group_wrap_lo = get_arg_val<uint32_t>(6);

    constexpr uint32_t element_size = get_compile_time_arg_val(0);
    constexpr uint32_t cb_id_out = get_compile_time_arg_val(1);    // c_16
    constexpr uint32_t TILE_HEIGHT = get_compile_time_arg_val(2);  // 32
    constexpr uint32_t TILE_WIDTH = get_compile_time_arg_val(3);   // 32
    constexpr auto dst_args = TensorAccessorArgs<4>();

    constexpr uint32_t tile_bytes = TILE_HEIGHT * TILE_WIDTH * element_size;

    const auto s = TensorAccessor(dst_args, dst_addr);

    const uint32_t N = Nt * TILE_HEIGHT;
    const uint32_t C = Ct * TILE_HEIGHT;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t NtCt_out = Nt * Ct_out;
    const uint32_t groups_per_b = Nt * NtCt;

#ifdef RPB_SPLIT
    constexpr uint32_t stage_cb = get_compile_time_arg_val(dst_args.next_compile_time_args_offset());
    constexpr auto src_args = TensorAccessorArgs<dst_args.next_compile_time_args_offset() + 1>();
    const auto src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(3));
    auto stage = [&](uint32_t g) {
        const uint32_t b = g / groups_per_b;
        const uint32_t rem0 = g - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;
        cb_reserve_back(stage_cb, TILE_HEIGHT);
        uint32_t page = (b * C + ct * TILE_HEIGHT) * NtNt + it * Nt + jt;
        uint32_t dst = get_write_ptr(stage_cb);
        for (uint32_t cl = 0; cl < TILE_HEIGHT; ++cl) {
            noc_async_read_page(page, src, dst);
            page += NtNt;
            dst += tile_bytes;
        }
    };
    auto next_group = [&](uint32_t g) {
        g += group_stride;
        return g == group_wrap_hi ? group_wrap_lo : g;
    };
    uint32_t ahead = first_group;
    if (num_groups) {
        stage(ahead);
        noc_async_read_barrier();
        cb_push_back(stage_cb, TILE_HEIGHT);
    }
#endif

    uint32_t group = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

#ifdef RPB_SPLIT
        if (gi + 1 < num_groups) {
            ahead = next_group(ahead);
            stage(ahead);
            noc_async_read_barrier();
            cb_push_back(stage_cb, TILE_HEIGHT);
        }
#endif
        cb_wait_front(cb_id_out, TILE_HEIGHT);
        uint32_t l1_read_addr = get_read_ptr(cb_id_out);
        uint32_t out_page = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ct_out + ct + ct_off;
        for (uint32_t il = 0; il < TILE_HEIGHT; ++il) {
            noc_async_write(l1_read_addr, s.get_noc_addr(out_page), tile_bytes);
            l1_read_addr += tile_bytes;
            out_page += NtCt_out;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_id_out, TILE_HEIGHT);

        group += group_stride;
        if (group == group_wrap_hi) {
            group = group_wrap_lo;
        }
    }
    noc_async_write_barrier();
}
