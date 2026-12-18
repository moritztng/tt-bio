// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);      // 4
    constexpr uint32_t K_WIN = get_compile_time_arg_val(1);   // K windows per sample
    constexpr uint32_t LEAD_T = get_compile_time_arg_val(2);  // 2 (64 zero rows)
    constexpr auto qkv_args = TensorAccessorArgs<3>();
    constexpr auto g_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();

    const auto oqkv = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto og = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t z_start = get_arg_val<uint32_t>(2); // start index into the B * 2 * LEAD_T zero rows
    const uint32_t z_count = get_arg_val<uint32_t>(3); // count of zero frame rows this core writes

    constexpr uint32_t cb_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_g = tt::CBIndex::c_17;
    constexpr uint32_t cb_zero = tt::CBIndex::c_26;
    constexpr uint32_t TB = 2048;
    constexpr uint32_t QKV_T = 3 * KT;
    constexpr uint32_t F_T = K_WIN + 2 * LEAD_T;

    // Write assigned zero-padding rows of qkv_frame (lead and trail) using one zeroed L1 tile.
    if (z_count > 0) {
        cb_reserve_back(cb_zero, 1);
        const uint32_t zp = get_write_ptr(cb_zero);
        uint32_t* p = reinterpret_cast<uint32_t*>(zp);
        for (uint32_t i = 0; i < TB / 4; ++i) p[i] = 0;
        for (uint32_t zi = z_start; zi < z_start + z_count; ++zi) {
            const uint32_t b = zi / (2 * LEAD_T);
            const uint32_t rem = zi % (2 * LEAD_T);
            const uint32_t frow = (rem < LEAD_T) ? rem : (LEAD_T + K_WIN + (rem - LEAD_T));
            const uint32_t page_base = (b * F_T + frow) * QKV_T;
            for (uint32_t c = 0; c < QKV_T; ++c) {
                noc_async_write_page(page_base + c, oqkv, zp);
            }
        }
        noc_async_writes_flushed();
        cb_push_back(cb_zero, 1);
    }

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t b = r / K_WIN;
        const uint32_t k = r % K_WIN;
        const uint32_t qkv_base = (b * F_T + LEAD_T + k) * QKV_T;
        cb_wait_front(cb_qkv, QKV_T);
        uint32_t pq = get_read_ptr(cb_qkv);
        for (uint32_t c = 0; c < QKV_T; ++c, pq += TB) {
            noc_async_write_page(qkv_base + c, oqkv, pq);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_qkv, QKV_T);

        const uint32_t g_base = r * KT;
        cb_wait_front(cb_g, KT);
        uint32_t pg = get_read_ptr(cb_g);
        for (uint32_t c = 0; c < KT; ++c, pg += TB) {
            noc_async_write_page(g_base + c, og, pg);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_g, KT);
    }
    noc_async_write_barrier();
}
