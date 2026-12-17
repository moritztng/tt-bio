// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 z-gate writer: writes this core's updated z rows in place, one Mb x Nt block at a time.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Mb = get_compile_time_arg_val(1);
    constexpr bool NOWRITE = (get_compile_time_arg_val(2) & 32) != 0;
    constexpr auto o0_args = TensorAccessorArgs<3>();
    const auto o0 = TensorAccessor(o0_args, get_common_arg_val<uint32_t>(0));

    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t out_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(out_cb);
    constexpr uint32_t MN = Mb * Nt;

    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = m0 + b * Mb;
#if defined(T2Z_ROW_WRITE) && T2Z_ROW_WRITE
        for (uint32_t mi = 0; mi < Mb; ++mi) {
            cb_wait_front(out_cb, Nt);
            if constexpr (!NOWRITE) {
                uint32_t r = get_read_ptr(out_cb);
                const uint32_t p0 = (m + mi) * Nt;
                for (uint32_t t = 0; t < Nt; ++t, r += tb) noc_async_write_page(p0 + t, o0, r);
                noc_async_writes_flushed();
            }
            cb_pop_front(out_cb, Nt);
        }
#else
        cb_wait_front(out_cb, MN);
        if constexpr (!NOWRITE) {
            uint32_t r = get_read_ptr(out_cb);
            for (uint32_t t = 0; t < MN; ++t, r += tb) {
                noc_async_write_page(m * Nt + t, o0, r);
#if defined(T2Z_WPACE) && T2Z_WPACE > 0
                if (((t + 1) % T2Z_WPACE) == 0 && (t + 1) < MN) noc_async_writes_flushed();
#endif
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(out_cb, MN);
#endif
    }
    noc_async_write_barrier();
}
