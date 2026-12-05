// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE-754 fp32 dim-1 sum of [K, M, N] -> [K, 1, N] TILE_LAYOUT reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Batches RED_BATCH=3 tile reads per DRAM barrier with bank-staggered m_idx.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_out = get_arg_val<uint32_t>(0);
    const uint32_t num_out = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);

    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);
    constexpr uint32_t RED_BATCH = 3;
    if (num_out == 0) {
        return;
    }

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr auto src_args = TensorAccessorArgs<2>();
    const auto ssrc = TensorAccessor(src_args, src_addr);
    const uint32_t tb = get_tile_size(cb_in);
    const uint32_t m_shift = (cid & 7u) % Mt;

    for (uint32_t t = 0; t < num_out; ++t) {
        const uint32_t out_idx = first_out + t;
        const uint32_t k = out_idx / Wt;
        const uint32_t j = out_idx - k * Wt;
        const uint32_t k_base = k * Mt * Wt + j;
        uint32_t m_idx = m_shift;
        for (uint32_t m0 = 0; m0 < Mt; m0 += RED_BATCH) {
            const uint32_t rem = Mt - m0;
            const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
            cb_reserve_back(cb_in, RED_BATCH);
            uint32_t w = get_write_ptr(cb_in);
            for (uint32_t c = 0; c < cnt; ++c, w += tb) {
                noc_async_read_page(k_base + m_idx * Wt, ssrc, w);
                if (++m_idx == Mt) {
                    m_idx = 0;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, RED_BATCH);
        }
    }
}
