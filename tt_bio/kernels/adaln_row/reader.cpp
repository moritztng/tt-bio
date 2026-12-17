// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);
    constexpr uint32_t EPS = get_compile_time_arg_val(2);
    constexpr uint32_t S_W = get_compile_time_arg_val(3);
    constexpr uint32_t RH_W = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto sc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(1));
    const uint32_t sc_off = get_common_arg_val<uint32_t>(2);
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t x_cb = tt::CBIndex::c_7;
    constexpr uint32_t sc_cb = tt::CBIndex::c_8;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(x_cb);

    generate_reduce_scaler(scaler_cb, SCALER);
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }

    for (uint32_t k = 0; k < nr; ++k) {
        const uint32_t r = r0 + k;
        cb_reserve_back(x_cb, KT);
        uint32_t w = get_write_ptr(x_cb);
        for (uint32_t t = 0; t < KT; ++t, w += tb) noc_async_read_page(r * KT + t, x, w);
        noc_async_read_barrier();
        cb_push_back(x_cb, KT);

        cb_reserve_back(sc_cb, KT);
        w = get_write_ptr(sc_cb);
        const uint32_t p0 = (r % RH_W) * S_W + sc_off;
        for (uint32_t t = 0; t < KT; ++t, w += tb) noc_async_read_page(p0 + t, sc, w);
        noc_async_read_barrier();
        cb_push_back(sc_cb, KT);
    }
}
