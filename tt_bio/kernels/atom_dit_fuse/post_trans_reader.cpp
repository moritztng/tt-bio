// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);
    constexpr uint32_t EPS = get_compile_time_arg_val(2);
    constexpr bool MCAST = get_compile_time_arg_val(3);
    constexpr uint32_t COND_ROWS = get_compile_time_arg_val(4);

    constexpr auto o_args = TensorAccessorArgs<5>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto aso_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto tsc_args = TensorAccessorArgs<aso_args.next_compile_time_args_offset()>();
    constexpr auto tsh_args = TensorAccessorArgs<tsc_args.next_compile_time_args_offset()>();
    constexpr auto tso_args = TensorAccessorArgs<tsh_args.next_compile_time_args_offset()>();
    constexpr auto wo_args = TensorAccessorArgs<tso_args.next_compile_time_args_offset()>();

    // Common args: 0=o, 1=g, 2=a, 3=attn_so, 4=t_sc, 5=t_sh, 6=t_so, 7=wo, 8..13=mcast
    const auto ao = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto ag = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto aa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(2));
    const auto aaso = TensorAccessor(aso_args, get_common_arg_val<uint32_t>(3));
    const auto atsc = TensorAccessor(tsc_args, get_common_arg_val<uint32_t>(4));
    const auto atsh = TensorAccessor(tsh_args, get_common_arg_val<uint32_t>(5));
    const auto atso = TensorAccessor(tso_args, get_common_arg_val<uint32_t>(6));
    const auto awo = TensorAccessor(wo_args, get_common_arg_val<uint32_t>(7));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_wo = tt::CBIndex::c_0;
    constexpr uint32_t cb_o = tt::CBIndex::c_3;
    constexpr uint32_t cb_g = tt::CBIndex::c_4;
    constexpr uint32_t cb_a = tt::CBIndex::c_5;
    constexpr uint32_t cb_aso = tt::CBIndex::c_6;
    constexpr uint32_t cb_tsc = tt::CBIndex::c_7;
    constexpr uint32_t cb_tsh = tt::CBIndex::c_8;
    constexpr uint32_t cb_tso = tt::CBIndex::c_9;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;
    constexpr uint32_t TB = 2048;
#ifndef W_TB
#define W_TB 2048
#endif
    constexpr uint32_t WT_B = W_TB;
    constexpr uint32_t WO_T = KT * KT; // 16

    // Step 1: immediately push row 0 (o, g) so Compute begins o*sigmoid(g) while wo (32 KB) is read+mcast.
    if (nr > 0) {
        cb_reserve_back(cb_o, KT);
        cb_reserve_back(cb_g, KT);
        uint32_t po = get_write_ptr(cb_o);
        uint32_t pg = get_write_ptr(cb_g);
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(r0 * KT + t, ao, po + t * TB);
            noc_async_read_page(r0 * KT + t, ag, pg + t * TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, KT);
        cb_push_back(cb_g, KT);
    }

    // Step 2: load & multicast wo (32 KB) on NOC 0 while Compute executes o*sigmoid(g) on row 0.
    cb_reserve_back(cb_wo, WO_T);
    const uint32_t p_wo = get_write_ptr(cb_wo);
    if constexpr (MCAST) {
        if (is_sender) {
            for (uint32_t t = 0; t < WO_T; ++t) noc_async_read_page(t, awo, p_wo + t * WT_B);
            noc_async_read_barrier();
            const uint32_t addrs[1] = {p_wo};
            const uint32_t bytes[1] = {WO_T * WT_B};
            weight_mcast::send<8>(addrs, bytes, 1);
        } else {
            weight_mcast::receive<8>();
        }
    } else {
        for (uint32_t t = 0; t < WO_T; ++t) noc_async_read_page(t, awo, p_wo + t * WT_B);
        noc_async_read_barrier();
    }
    cb_push_back(cb_wo, WO_T);

    if (nr == 0) return;

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }

    auto read_rest = [&](uint32_t r) {
        const uint32_t rc = (COND_ROWS > 0) ? (r % COND_ROWS) : r;
        cb_reserve_back(cb_a, KT);
        cb_reserve_back(cb_aso, KT);
        cb_reserve_back(cb_tsc, KT);
        cb_reserve_back(cb_tsh, KT);
        cb_reserve_back(cb_tso, KT);
        uint32_t pa = get_write_ptr(cb_a);
        uint32_t paso = get_write_ptr(cb_aso);
        uint32_t ptsc = get_write_ptr(cb_tsc);
        uint32_t ptsh = get_write_ptr(cb_tsh);
        uint32_t ptso = get_write_ptr(cb_tso);
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(r * KT + t, aa, pa + t * TB);
            noc_async_read_page(rc * KT + t, aaso, paso + t * TB);
            noc_async_read_page(rc * KT + t, atsc, ptsc + t * TB);
            noc_async_read_page(rc * KT + t, atsh, ptsh + t * TB);
            noc_async_read_page(rc * KT + t, atso, ptso + t * TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, KT);
        cb_push_back(cb_aso, KT);
        cb_push_back(cb_tsc, KT);
        cb_push_back(cb_tsh, KT);
        cb_push_back(cb_tso, KT);
    };

    read_rest(r0);

    for (uint32_t r = r0 + 1; r < r0 + nr; ++r) {
        cb_reserve_back(cb_o, KT);
        cb_reserve_back(cb_g, KT);
        uint32_t po = get_write_ptr(cb_o);
        uint32_t pg = get_write_ptr(cb_g);
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(r * KT + t, ao, po + t * TB);
            noc_async_read_page(r * KT + t, ag, pg + t * TB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, KT);
        cb_push_back(cb_g, KT);
        read_rest(r);
    }
}
