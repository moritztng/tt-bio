// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln forward writer (tt_bio/rms_adaln.py): writes BLK-tile chunks from cb_out to DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr auto o_args = TensorAccessorArgs<2>();

    const auto o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT;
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
    noc_async_write_barrier();
}
