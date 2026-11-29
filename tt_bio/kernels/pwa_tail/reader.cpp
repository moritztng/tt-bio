// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_tail reader (tt_bio/pwa_tail.py). The two weights go to L1 once: wg [HT, KM] tiles into c_2, wo [KM, HT] into
// c_3, both in page order. A work unit is (MSA row r, token tile t), u = r*TT + t: m^T's KM tiles (pages
// (r*KM + k)*TT + t) into c_0 and the head contraction's HT tiles, read from its head-major layout
// [heads, rows*32, T] (pages (h*ROWS + r)*TT + t), into c_1.
//
// Common runtime args: m, o, wg, wo addresses. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t ROWS = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t KM = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t cb_m = 0, cb_o = 1, cb_wg = 2, cb_wo = 3;
    constexpr auto m_args = TensorAccessorArgs<4>();
    constexpr auto o_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(0));
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3));
    const uint32_t tile = get_tile_size(cb_m);
    if (count == 0) {
        return;
    }
    cb_reserve_back(cb_wg, HT * KM);
    cb_reserve_back(cb_wo, HT * KM);
    uint32_t wg = get_write_ptr(cb_wg), wo = get_write_ptr(cb_wo);
    for (uint32_t i = 0; i < HT * KM; ++i, wg += tile, wo += tile) {
        noc_async_read_page(i, sg, wg);
        noc_async_read_page(i, sw, wo);
    }
    noc_async_read_barrier();
    cb_push_back(cb_wg, HT * KM);
    cb_push_back(cb_wo, HT * KM);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t r = u / TT, t = u % TT;
        cb_reserve_back(cb_m, KM);
        cb_reserve_back(cb_o, HT);
        uint32_t w = get_write_ptr(cb_m);
        for (uint32_t k = 0; k < KM; ++k, w += tile) {
            noc_async_read_page((r * KM + k) * TT + t, sm, w);
        }
        w = get_write_ptr(cb_o);
        for (uint32_t h = 0; h < HT; ++h, w += tile) {
            noc_async_read_page((h * ROWS + r) * TT + t, so, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_m, KM);
        cb_push_back(cb_o, HT);
    }
}
