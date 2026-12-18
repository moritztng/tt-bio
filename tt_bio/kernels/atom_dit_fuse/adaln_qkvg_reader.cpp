// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);      // 4 (D=128)
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);  // packed bf16 1/D
    constexpr uint32_t EPS = get_compile_time_arg_val(2);     // fp32 1e-5
    constexpr bool MCAST = get_compile_time_arg_val(3);
    constexpr uint32_t COND_ROWS = get_compile_time_arg_val(4); // K (for B-broadcast of cond when B > 1)

    constexpr auto a_args = TensorAccessorArgs<5>();
    constexpr auto sc_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto sh_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto qb_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    // Common args: 0=a, 1=scale_sig, 2=shift, 3=w_qkvg, 4=q_bias_rep, 5..10=weight_mcast
    const auto aa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto asc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(1));
    const auto ash = TensorAccessor(sh_args, get_common_arg_val<uint32_t>(2));
    const auto aw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3));
    const auto aqb = TensorAccessor(qb_args, get_common_arg_val<uint32_t>(4));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;       // KT * 4*KT tiles (64 tiles = 128 KB)
    constexpr uint32_t cb_qb = tt::CBIndex::c_1;      // KT tiles (4 tiles = 8 KB)
    constexpr uint32_t cb_x = tt::CBIndex::c_2;       // 2 * KT tiles
    constexpr uint32_t cb_sc = tt::CBIndex::c_3;      // 2 * KT tiles
    constexpr uint32_t cb_sh = tt::CBIndex::c_4;      // 2 * KT tiles
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10; // 1 bf16 tile
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;    // 1 fp32 tile
    constexpr uint32_t TB = 2048;
    constexpr uint32_t W_TILES = KT * 4 * KT;         // 4 * 16 = 64

    // Load and multicast weights + q_bias once
    cb_reserve_back(cb_w, W_TILES);
    cb_reserve_back(cb_qb, KT);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    const uint32_t qb_ptr = get_write_ptr(cb_qb);
    if constexpr (MCAST) {
        if (is_sender) {
            for (uint32_t t = 0; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * TB);
            for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, aqb, qb_ptr + t * TB);
            noc_async_read_barrier();
            const uint32_t addrs[2] = {w_ptr, qb_ptr};
            const uint32_t bytes[2] = {W_TILES * TB, KT * TB};
            weight_mcast::send<5>(addrs, bytes, 2);
        } else {
            weight_mcast::receive<5>();
        }
    } else {
        for (uint32_t t = 0; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * TB);
        for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, aqb, qb_ptr + t * TB);
        noc_async_read_barrier();
    }
    cb_push_back(cb_w, W_TILES);
    cb_push_back(cb_qb, KT);

    if (nr == 0) return;

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t rc = (COND_ROWS > 0) ? (r % COND_ROWS) : r;
        cb_reserve_back(cb_x, KT);
        cb_reserve_back(cb_sc, KT);
        cb_reserve_back(cb_sh, KT);
        uint32_t px = get_write_ptr(cb_x);
        uint32_t psc = get_write_ptr(cb_sc);
        uint32_t psh = get_write_ptr(cb_sh);
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(r * KT + t, aa, px + t * TB);
            noc_async_read_page(rc * KT + t, asc, psc + t * TB);
            noc_async_read_page(rc * KT + t, ash, psh + t * TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        cb_push_back(cb_sc, KT);
        cb_push_back(cb_sh, KT);
    }
}
