// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused parcae pair injection reader: znew = a * zt + LayerNorm(base + refined) @ b_t.
// Once: resident b_t [Kt, Nt] into c_0, ln_w [Kt] into c_8, ln_b [Kt] into c_9, a [Nt] into c_18,
// 1/K reduce scaler into c_10 and fp32 eps into c_11 (with optional 2D weight multicast across the grid).
// Per block of Mb row tiles: Mb * Kt tiles of base into c_1 and Mb * Kt tiles of refined into c_3.
// zt is read and written in place by writer.cpp (T2_ZW pattern).

#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#if PI_MCAST
#include "../common/weight_mcast.hpp"
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Mb = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t EPS = get_compile_time_arg_val(4);
    constexpr auto b_args = TensorAccessorArgs<5>();
    constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();

    const auto sb = TensorAccessor(b_args, get_common_arg_val<uint32_t>(0));
    const auto sr = TensorAccessor(r_args, get_common_arg_val<uint32_t>(1));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(3));
    const auto sbt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(4));
    const auto sa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(5));

    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_1;
    constexpr uint32_t cb_ref = tt::CBIndex::c_3;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
    constexpr uint32_t cb_beta = tt::CBIndex::c_9;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;
    constexpr uint32_t cb_a = tt::CBIndex::c_18;

    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    auto* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS;
    cb_push_back(cb_eps, 1);

    const uint32_t tb = get_tile_size(cb_w);
    cb_reserve_back(cb_w, Kt * Nt);
    cb_reserve_back(cb_gamma, Kt);
    cb_reserve_back(cb_beta, Kt);
    cb_reserve_back(cb_a, Nt);
    const uint32_t w_addr = get_write_ptr(cb_w);
    const uint32_t g_addr = get_write_ptr(cb_gamma);
    const uint32_t bt_addr = get_write_ptr(cb_beta);
    const uint32_t a_addr = get_write_ptr(cb_a);

    auto read_weights = [&]() {
        uint32_t p = w_addr;
        for (uint32_t t = 0; t < Kt * Nt; ++t, p += tb) noc_async_read_page(t, sw, p);
        p = g_addr;
        for (uint32_t t = 0; t < Kt; ++t, p += tb) noc_async_read_page(t, sg, p);
        p = bt_addr;
        for (uint32_t t = 0; t < Kt; ++t, p += tb) noc_async_read_page(t, sbt, p);
        p = a_addr;
        for (uint32_t t = 0; t < Nt; ++t, p += tb) noc_async_read_page(t, sa, p);
        noc_async_read_barrier();
    };
#if PI_MCAST
    if (get_arg_val<uint32_t>(2)) {
        read_weights();
        const uint32_t addrs[4] = {w_addr, g_addr, bt_addr, a_addr};
        const uint32_t bytes[4] = {Kt * Nt * tb, Kt * tb, Kt * tb, Nt * tb};
        weight_mcast::send<6>(addrs, bytes, 4);
    } else {
        weight_mcast::receive<6>();
    }
#else
    read_weights();
#endif
    cb_push_back(cb_w, Kt * Nt);
    cb_push_back(cb_gamma, Kt);
    cb_push_back(cb_beta, Kt);
    cb_push_back(cb_a, Nt);

    constexpr uint32_t MK = Mb * Kt;
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t base_page = (m0 + b * Mb) * Kt;
        cb_reserve_back(cb_b, MK);
        cb_reserve_back(cb_ref, MK);
        uint32_t pb = get_write_ptr(cb_b);
        uint32_t pr = get_write_ptr(cb_ref);
        for (uint32_t t = 0; t < MK; ++t, pb += tb, pr += tb) {
            noc_async_read_page(base_page + t, sb, pb);
            noc_async_read_page(base_page + t, sr, pr);
        }
        noc_async_read_barrier();
        cb_push_back(cb_b, MK);
        cb_push_back(cb_ref, MK);
    }
}
