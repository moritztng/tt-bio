// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln backward writer (tt_bio/rms_adaln.py):
// Bank-staggered DRAM writes for dg_pre (BLK2 chunks) then dx (BLK chunks).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KT_LOCAL = get_compile_time_arg_val(1);
    constexpr uint32_t BLK = get_compile_time_arg_val(2);
    constexpr uint32_t BLK2 = get_compile_time_arg_val(3);
    constexpr auto dx_args = TensorAccessorArgs<4>();
    constexpr auto dg_args = TensorAccessorArgs<dx_args.next_compile_time_args_offset()>();

    const auto dx = TensorAccessor(dx_args, get_common_arg_val<uint32_t>(0));
    const auto dg = TensorAccessor(dg_args, get_common_arg_val<uint32_t>(1));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t k_start = get_arg_val<uint32_t>(2);
    const uint32_t bshift = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_dx = tt::CBIndex::c_16;
    constexpr uint32_t cb_dg = tt::CBIndex::c_17;
    const uint32_t tb_dx = get_tile_size(cb_dx);
    const uint32_t tb_dg = get_tile_size(cb_dg);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT + k_start;
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK2) {
            const uint32_t n = (KT_LOCAL - k0 < BLK2) ? (KT_LOCAL - k0) : BLK2;
            cb_wait_front(cb_dg, n);
            const uint32_t rp = get_read_ptr(cb_dg);
            uint32_t j = bshift % n;
            for (uint32_t t = 0; t < n; ++t) {
                noc_async_write_page(row_base + k0 + j, dg, rp + j * tb_dg);
                if (++j == n) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dg, n);
        }
        for (uint32_t k0 = 0; k0 < KT_LOCAL; k0 += BLK) {
            const uint32_t n = (KT_LOCAL - k0 < BLK) ? (KT_LOCAL - k0) : BLK;
            cb_wait_front(cb_dx, n);
            const uint32_t rp = get_read_ptr(cb_dx);
            uint32_t j = bshift % n;
            for (uint32_t t = 0; t < n; ++t) {
                noc_async_write_page(row_base + k0 + j, dx, rp + j * tb_dx);
                if (++j == n) j = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dx, n);
        }
    }
    noc_async_write_barrier();
}
