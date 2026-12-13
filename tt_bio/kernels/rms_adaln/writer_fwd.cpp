// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln forward writer (tt_bio/rms_adaln.py): bank-staggered BLK-tile writes to DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KT_LOCAL = get_compile_time_arg_val(1);
    constexpr uint32_t BLK = get_compile_time_arg_val(2);
    constexpr auto o_args = TensorAccessorArgs<3>();

    const auto o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t k_start = get_arg_val<uint32_t>(2);
    const uint32_t bshift = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT + k_start;
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK) {
            const uint32_t n = (KT_LOCAL - k0 < BLK) ? (KT_LOCAL - k0) : BLK;
            cb_wait_front(cb_out, n);
            const uint32_t rp = get_read_ptr(cb_out);
            uint32_t j = bshift % n;
            for (uint32_t t = 0; t < n; ++t) {
                noc_async_write_page(row_base + k0 + j, o, rp + j * tb);
                if (++j == n) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
}
