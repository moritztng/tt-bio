// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_recycle reader. W' ([C, C], KT * KT tiles) is read once into c_0 and a tile of bf16 ones written to c_2; both
// stay. Unit u is one row tile of the pair tensors [B, n, n, C]: row b * n + i, 32 columns j, pages u * KT ..
// u * KT + KT - 1. Per unit the KT tiles of z go to c_1 and the KT of init to c_3.
// Common runtime args: z, init, W' addresses. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);   // c_pair / 32
    constexpr auto z_args = TensorAccessorArgs<1>();
    constexpr auto i_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto si = TensorAccessor(i_args, get_common_arg_val<uint32_t>(1));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2));
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_w = 0, cb_z = 1, cb_one = 2, cb_i = 3;
    const uint32_t zs = get_tile_size(cb_z), is = get_tile_size(cb_i), ws = get_tile_size(cb_w);

    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t w = 0; w < ws / 4; ++w) {
        one[w] = 0x3F803F80u;   // two bf16 1.0
    }
    cb_push_back(cb_one, 1);
    cb_reserve_back(cb_w, KT * KT);
    uint32_t wp = get_write_ptr(cb_w);
    for (uint32_t p = 0; p < KT * KT; ++p, wp += ws) {
        noc_async_read_page(p, sw, wp);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, KT * KT);

    for (uint32_t u = u0; u < u0 + nunits; ++u) {
        cb_reserve_back(cb_z, KT);
        cb_reserve_back(cb_i, KT);
        uint32_t zp = get_write_ptr(cb_z), ip = get_write_ptr(cb_i);
        for (uint32_t c = 0; c < KT; ++c, zp += zs, ip += is) {
            noc_async_read_page(u * KT + c, sz, zp);
            noc_async_read_page(u * KT + c, si, ip);
        }
        noc_async_read_barrier();
        cb_push_back(cb_z, KT);
        cb_push_back(cb_i, KT);
    }
}
