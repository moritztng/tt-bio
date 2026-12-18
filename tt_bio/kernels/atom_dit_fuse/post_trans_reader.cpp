// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 4
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);   // packed bf16 1/D
    constexpr uint32_t EPS = get_compile_time_arg_val(2);      // fp32 1e-5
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
    constexpr auto w123_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto wb2a_args = TensorAccessorArgs<w123_args.next_compile_time_args_offset()>();

    // Common args: 0=o, 1=g, 2=a, 3=attn_so, 4=t_sc, 5=t_sh, 6=t_so, 7=wo, 8=w123, 9=wb2a, 10..15=mcast
    const auto ao = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto ag = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto aa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(2));
    const auto aaso = TensorAccessor(aso_args, get_common_arg_val<uint32_t>(3));
    const auto atsc = TensorAccessor(tsc_args, get_common_arg_val<uint32_t>(4));
    const auto atsh = TensorAccessor(tsh_args, get_common_arg_val<uint32_t>(5));
    const auto atso = TensorAccessor(tso_args, get_common_arg_val<uint32_t>(6));
    const auto awo = TensorAccessor(wo_args, get_common_arg_val<uint32_t>(7));
    const auto aw123 = TensorAccessor(w123_args, get_common_arg_val<uint32_t>(8));
    const auto awb2a = TensorAccessor(wb2a_args, get_common_arg_val<uint32_t>(9));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_wo = tt::CBIndex::c_0;      // 16 tiles (32 KB)
    constexpr uint32_t cb_w123 = tt::CBIndex::c_1;    // 96 tiles (192 KB)
    constexpr uint32_t cb_wb2a = tt::CBIndex::c_2;    // 32 tiles (64 KB)
    constexpr uint32_t cb_o = tt::CBIndex::c_3;       // 2*KT
    constexpr uint32_t cb_g = tt::CBIndex::c_4;       // 2*KT
    constexpr uint32_t cb_a = tt::CBIndex::c_5;       // 2*KT
    constexpr uint32_t cb_aso = tt::CBIndex::c_6;     // 2*KT
    constexpr uint32_t cb_tsc = tt::CBIndex::c_7;     // 2*KT
    constexpr uint32_t cb_tsh = tt::CBIndex::c_8;     // 2*KT
    constexpr uint32_t cb_tso = tt::CBIndex::c_9;     // 2*KT
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10; // 1 bf16
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;    // 1 fp32
    constexpr uint32_t TB = 2048;
    constexpr uint32_t WO_T = KT * KT;                // 16
    constexpr uint32_t W123_T = KT * 6 * KT;          // 96
    constexpr uint32_t WB2A_T = 2 * KT * KT;          // 32

    cb_reserve_back(cb_wo, WO_T);
    cb_reserve_back(cb_w123, W123_T);
    cb_reserve_back(cb_wb2a, WB2A_T);
    const uint32_t p_wo = get_write_ptr(cb_wo);
    const uint32_t p_w123 = get_write_ptr(cb_w123);
    const uint32_t p_wb2a = get_write_ptr(cb_wb2a);

    if constexpr (MCAST) {
        if (is_sender) {
            for (uint32_t t = 0; t < WO_T; ++t) noc_async_read_page(t, awo, p_wo + t * TB);
            for (uint32_t t = 0; t < W123_T; ++t) noc_async_read_page(t, aw123, p_w123 + t * TB);
            for (uint32_t t = 0; t < WB2A_T; ++t) noc_async_read_page(t, awb2a, p_wb2a + t * TB);
            noc_async_read_barrier();
            const uint32_t addrs[3] = {p_wo, p_w123, p_wb2a};
            const uint32_t bytes[3] = {WO_T * TB, W123_T * TB, WB2A_T * TB};
            weight_mcast::send<10>(addrs, bytes, 3);
        } else {
            weight_mcast::receive<10>();
        }
    } else {
        for (uint32_t t = 0; t < WO_T; ++t) noc_async_read_page(t, awo, p_wo + t * TB);
        for (uint32_t t = 0; t < W123_T; ++t) noc_async_read_page(t, aw123, p_w123 + t * TB);
        for (uint32_t t = 0; t < WB2A_T; ++t) noc_async_read_page(t, awb2a, p_wb2a + t * TB);
        noc_async_read_barrier();
    }
    cb_push_back(cb_wo, WO_T);
    cb_push_back(cb_w123, W123_T);
    cb_push_back(cb_wb2a, WB2A_T);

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
        // First push o, g so Compute starts og = o * sigmoid(g) while we fetch a and cond terms!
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
    }
}
