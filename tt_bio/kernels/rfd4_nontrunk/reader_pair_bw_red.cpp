// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer reader (tt_bio/rfd4/nontrunk_fused.py):
//   Up to 3 cores run in parallel:
//     which=0: dBl — reads B groups of `cpb` rows from p_dBl -> outputs [B, C]
//     which=1: dGl — reads B groups of `cpb` rows from p_dGl -> outputs [B, C]
//     which=2: d_lnw — reads 1 group of `B * cpb` rows from p_dlnw -> outputs [1, C]
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_bl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_gl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t p_lnw_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t which = get_arg_val<uint32_t>(0);       // 0=bl, 1=gl, 2=lnw
    const uint32_t num_groups = get_arg_val<uint32_t>(1);  // B for bl/gl, 1 for lnw
    const uint32_t group_sz = get_arg_val<uint32_t>(2);    // cpb for bl/gl, B*cpb for lnw

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr auto p_args = TensorAccessorArgs<1>();
    const uint32_t addr = (which == 0) ? p_bl_addr : ((which == 1) ? p_gl_addr : p_lnw_addr);
    const auto sp = TensorAccessor(p_args, addr);
    const uint32_t tb = get_tile_size(cb_in);

    const uint32_t total_rows = num_groups * group_sz;
    for (uint32_t r = 0; r < total_rows; ++r) {
        const uint32_t base = r * Wt;
        cb_reserve_back(cb_in, Wt);
        uint32_t w = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < Wt; ++j, w += tb) {
            noc_async_read_page(base + j, sp, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, Wt);
    }
}
