// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// adaln32 reader (tt_bio/adaln32.py): the two constant tiles (1/K, eps) once into c_4 / c_5, then for each of this
// core's row tiles r: its KT x tiles into c_1 (copied to DEST at fp32) and the same bytes into c_0 by a local L1 copy
// (the statistics matmul reads x through SrcB), and the scale / shift windows' KT tiles of token row tile r % RH
// (page (r % RH) * S + off + k) into c_2 / c_3.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t S_W = get_compile_time_arg_val(1), RH_W = get_compile_time_arg_val(2);
    constexpr uint32_t S_B = get_compile_time_arg_val(3), RH_B = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto sc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sh_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(1));
    const auto sh = TensorAccessor(sh_args, get_common_arg_val<uint32_t>(2));
    const auto kk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(3));
    const uint32_t off_w = get_common_arg_val<uint32_t>(4), off_b = get_common_arg_val<uint32_t>(5);
    const uint32_t r0 = get_arg_val<uint32_t>(0), nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t xm_cb = 0, x_cb = 1, sc_cb = 2, sh_cb = 3, inv_cb = 4, eps_cb = 5;
    const uint32_t tb = get_tile_size(x_cb), tw = get_tile_size(sc_cb), tsh = get_tile_size(sh_cb);

    cb_reserve_back(inv_cb, 1);
    cb_reserve_back(eps_cb, 1);
    noc_async_read_page(0, kk, get_write_ptr(inv_cb));
    noc_async_read_page(1, kk, get_write_ptr(eps_cb));
    noc_async_read_barrier();
    cb_push_back(inv_cb, 1);
    cb_push_back(eps_cb, 1);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        cb_reserve_back(x_cb, KT);
        uint32_t w = get_write_ptr(x_cb);
        for (uint32_t t = 0; t < KT; ++t, w += tb) noc_async_read_page(r * KT + t, x, w);
        cb_reserve_back(sc_cb, KT);
        cb_reserve_back(sh_cb, KT);
        uint32_t ws = get_write_ptr(sc_cb), wb = get_write_ptr(sh_cb);
        const uint32_t pw = (r % RH_W) * S_W + off_w, pb = (r % RH_B) * S_B + off_b;
        for (uint32_t t = 0; t < KT; ++t, ws += tw, wb += tsh) {
            noc_async_read_page(pw + t, sc, ws);
            noc_async_read_page(pb + t, sh, wb);
        }
        noc_async_read_barrier();
        cb_reserve_back(xm_cb, KT);
        noc_async_read(get_noc_addr(get_read_ptr(x_cb)), get_write_ptr(xm_cb), KT * tb);
        noc_async_read_barrier();
        cb_push_back(xm_cb, KT);
        cb_push_back(x_cb, KT);
        cb_push_back(sc_cb, KT);
        cb_push_back(sh_cb, KT);
    }
}
