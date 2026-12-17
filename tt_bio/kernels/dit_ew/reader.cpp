// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0); // 0=SIG, 1=SIG_MUL, 2=SILU_MUL3
    constexpr uint32_t BLK = get_compile_time_arg_val(1);
    constexpr uint32_t STRIDE = get_compile_time_arg_val(2);
    constexpr auto a0 = TensorAccessorArgs<3>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();
    const uint32_t addr0 = get_common_arg_val<uint32_t>(0);
    const uint32_t addr1 = get_common_arg_val<uint32_t>(1);
    const uint32_t addr2 = get_common_arg_val<uint32_t>(2);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const auto s0 = TensorAccessor(a0, addr0);
    const auto s1 = TensorAccessor(a1, addr1);
    const auto s2 = TensorAccessor(a2, addr2);
    constexpr uint32_t cb0 = tt::CBIndex::c_0, cb1 = tt::CBIndex::c_1, cb2 = tt::CBIndex::c_2;
    const uint32_t ts = get_tile_size(cb0);
    uint32_t idx = start;
    for (uint32_t i = 0; i < nt; i += BLK) {
        const uint32_t n = (nt - i < BLK) ? (nt - i) : BLK;
        cb_reserve_back(cb0, n);
        if constexpr (MODE >= 1) cb_reserve_back(cb1, n);
        if constexpr (MODE >= 2) cb_reserve_back(cb2, n);
        uint32_t p0 = get_write_ptr(cb0);
        uint32_t p1 = (MODE >= 1) ? get_write_ptr(cb1) : 0;
        uint32_t p2 = (MODE >= 2) ? get_write_ptr(cb2) : 0;
        for (uint32_t j = 0; j < n; ++j, idx += STRIDE) {
            noc_async_read_page(idx, s0, p0); p0 += ts;
            if constexpr (MODE >= 1) { noc_async_read_page(idx, s1, p1); p1 += ts; }
            if constexpr (MODE >= 2) { noc_async_read_page(idx, s2, p2); p2 += ts; }
        }
        noc_async_read_barrier();
        cb_push_back(cb0, n);
        if constexpr (MODE >= 1) cb_push_back(cb1, n);
        if constexpr (MODE >= 2) cb_push_back(cb2, n);
    }
}
