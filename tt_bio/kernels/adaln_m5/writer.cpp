// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// adaln_m5 writer (tt_bio/adaln_m5.py): streams BLK-tile chunks from c_16 into output DRAM pages
// (s * RH + r) * KT + k, flushing only the local NOC TX FIFO per chunk and waiting for DRAM barrier once at exit.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t RH = get_compile_time_arg_val(1);
    constexpr uint32_t M_LOOP = get_compile_time_arg_val(2);
    constexpr uint32_t BLK = get_compile_time_arg_val(3);
    constexpr auto o_args = TensorAccessorArgs<4>();

    const auto o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t s0 = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        for (uint32_t s = 0; s < M_LOOP; ++s) {
            const uint32_t row_base = ((s0 + s) * RH + r) * KT;
            for (uint32_t k0 = 0; k0 < KT; k0 += BLK) {
                const uint32_t n = (KT - k0 < BLK) ? (KT - k0) : BLK;
                cb_wait_front(cb_out, n);
                uint32_t rp = get_read_ptr(cb_out);
                for (uint32_t j = 0; j < n; ++j, rp += tb) {
                    noc_async_write_page(row_base + k0 + j, o, rp);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, n);
            }
        }
    }
    noc_async_write_barrier();
}
