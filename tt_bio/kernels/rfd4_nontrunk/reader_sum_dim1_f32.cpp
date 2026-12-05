// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE-754 fp32 dim-1 sum of [K, M, N] -> [K, 1, N] TILE_LAYOUT reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Replaces the 19-op _sum_dim1_batch3d_exact_f32 in DeviceFolds.tape_backward with 1 op.
//   Each core processes a contiguous range of output tiles out_idx = k * Wt + j,
//   streaming the Mt tiles along dim 1 into cb_in for exact UnpackToDestFp32 SFPU sum.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_out = get_arg_val<uint32_t>(0);
    const uint32_t num_out = get_arg_val<uint32_t>(1);

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);
    if (num_out == 0) {
        return;
    }

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr auto src_args = TensorAccessorArgs<2>();
    const auto ssrc = TensorAccessor(src_args, src_addr);

    for (uint32_t t = 0; t < num_out; ++t) {
        const uint32_t out_idx = first_out + t;
        const uint32_t k = out_idx / Wt;
        const uint32_t j = out_idx - k * Wt;
        const uint32_t k_base = k * Mt * Wt + j;
        for (uint32_t m = 0; m < Mt; ++m) {
            cb_reserve_back(cb_in, 1);
            noc_async_read_page(k_base + m * Wt, ssrc, get_write_ptr(cb_in));
            noc_async_read_barrier();
            cb_push_back(cb_in, 1);
        }
    }
}
