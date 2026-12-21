// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// esmc_comb_acc reader: streams one or more full row tiles [r0, r0+nr) of x into c_0 (kept in L1
// for two-pass LN stats + scale), and when !FIRST streams the matching row tiles of acc into c_1
// in chunks of BLK tiles so reader/compute/writer overlap cleanly (and write-back to acc is safe).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);  // packed bf16 pair, 1/K
    constexpr uint32_t EPS = get_compile_time_arg_val(2);     // fp32 bits
    constexpr uint32_t FIRST = get_compile_time_arg_val(3);
    constexpr uint32_t BLK = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto a_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    if (nr == 0) return;

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto a = TensorAccessor(a_args, get_common_arg_val<uint32_t>(1));

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_acc_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_eps = tt::CBIndex::c_3;

    const uint32_t x_tb = get_tile_size(cb_x);
    const uint32_t a_tb = get_tile_size(cb_acc_in);

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        cb_reserve_back(cb_x, KT);
        uint32_t wp = get_write_ptr(cb_x);
        const uint32_t row_base = r * KT;
        for (uint32_t t = 0; t < KT; ++t, wp += x_tb) {
            noc_async_read_page(row_base + t, x, wp);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);

        if constexpr (!FIRST) {
            for (uint32_t t0 = 0; t0 < KT; t0 += BLK) {
                const uint32_t n = (KT - t0 < BLK) ? (KT - t0) : BLK;
                cb_reserve_back(cb_acc_in, n);
                uint32_t ap = get_write_ptr(cb_acc_in);
                for (uint32_t j = 0; j < n; ++j, ap += a_tb) {
                    noc_async_read_page(row_base + t0 + j, a, ap);
                }
                noc_async_read_barrier();
                cb_push_back(cb_acc_in, n);
            }
        }
    }
}
