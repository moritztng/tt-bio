// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer reader (tt_bio/rfd4/nontrunk_fused.py):
//   Parallelized across 3 * Wt cores (one core per (output_which, tile_col j)).
//   Streams `group_sz` fp32 tiles per group in batches of RED_BATCH=3 per barrier with
//   bank-staggered starting row index.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_bl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_gl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t p_lnw_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t which = get_arg_val<uint32_t>(0);       // 0=bl, 1=gl, 2=lnw
    const uint32_t col_j = get_arg_val<uint32_t>(1);       // 0..Wt-1
    const uint32_t num_groups = get_arg_val<uint32_t>(2);  // B for bl/gl, 1 for lnw
    const uint32_t group_sz = get_arg_val<uint32_t>(3);    // cpb for bl/gl, B*cpb for lnw
    const uint32_t cid = get_arg_val<uint32_t>(4);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t RED_BATCH = 3;
    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr auto p_args = TensorAccessorArgs<1>();
    const uint32_t addr = (which == 0) ? p_bl_addr : ((which == 1) ? p_gl_addr : p_lnw_addr);
    const auto sp = TensorAccessor(p_args, addr);
    const uint32_t tb = get_tile_size(cb_in);

    for (uint32_t g = 0; g < num_groups; ++g) {
        const uint32_t g_base = g * group_sz;
        uint32_t r_idx = (cid & 7u) % group_sz;
        for (uint32_t r0 = 0; r0 < group_sz; r0 += RED_BATCH) {
            const uint32_t rem = group_sz - r0;
            const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
            cb_reserve_back(cb_in, RED_BATCH);
            uint32_t w = get_write_ptr(cb_in);
            for (uint32_t k = 0; k < cnt; ++k, w += tb) {
                noc_async_read_page((g_base + r_idx) * Wt + col_j, sp, w);
                if (++r_idx == group_sz) {
                    r_idx = 0;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, RED_BATCH);
        }
    }
}
