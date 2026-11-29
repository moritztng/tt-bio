// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_heads reader (tt_bio/pwa_heads.py). The weights go to L1 once, in page order: c_2 (value or gate weight,
// [HT, RK] tiles) and, for the tail, c_3 (output weight, [RK, HT] tiles). A work unit is (row group q, token tile t),
// u = q*TT + t, RG MSA rows to a group and RK = RG*KM: m's tiles of those rows (m is [rows, T, c_m], pages
// ((q*RG + i)*TT + t)*KM + k, in (i, k) order; zeros for the rows a ragged last group lacks, which then stay zero
// through value, gate and product) into c_0 and, for the tail, the head contraction's HT tiles from its
// head-major layout [heads, QR*32, T] (pages (h*QR + q)*TT + t) into c_1.
//
// Common runtime args: m, w0, then o, w1 for the tail. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t QR = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t KM = get_compile_time_arg_val(2);
    constexpr uint32_t HT = get_compile_time_arg_val(3);
    constexpr uint32_t RG = get_compile_time_arg_val(4);
    constexpr bool TAIL = get_compile_time_arg_val(5);
    constexpr uint32_t ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t RK = RG * KM;
    constexpr uint32_t cb_m = 0, cb_o = 1, cb_w0 = 2, cb_w1 = 3;
    constexpr auto m_args = TensorAccessorArgs<7>();
    constexpr auto w0_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<w0_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(0));
    const auto s0 = TensorAccessor(w0_args, get_common_arg_val<uint32_t>(1));
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2));
    const auto s1 = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(3));
    const uint32_t tile = get_tile_size(cb_m);
    if (count == 0) {
        return;
    }
    cb_reserve_back(cb_w0, HT * RK);
    uint32_t w = get_write_ptr(cb_w0);
    for (uint32_t i = 0; i < HT * RK; ++i, w += tile) {
        noc_async_read_page(i, s0, w);
    }
    if constexpr (TAIL) {
        cb_reserve_back(cb_w1, HT * RK);
        w = get_write_ptr(cb_w1);
        for (uint32_t i = 0; i < HT * RK; ++i, w += tile) {
            noc_async_read_page(i, s1, w);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_w0, HT * RK);
    if constexpr (TAIL) {
        cb_push_back(cb_w1, HT * RK);
    }
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t q = u / TT, t = u % TT;
        cb_reserve_back(cb_m, RK);
        w = get_write_ptr(cb_m);
        for (uint32_t i = 0; i < RG; ++i) {
            if (q * RG + i >= ROWS) {
                volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w);
                for (uint32_t b = 0; b < KM * tile / 4; ++b) {
                    z[b] = 0;
                }
                w += KM * tile;
                continue;
            }
            for (uint32_t k = 0; k < KM; ++k, w += tile) {
                noc_async_read_page(((q * RG + i) * TT + t) * KM + k, sm, w);
            }
        }
        if constexpr (TAIL) {
            cb_reserve_back(cb_o, HT);
            w = get_write_ptr(cb_o);
            for (uint32_t h = 0; h < HT; ++h, w += tile) {
                noc_async_read_page((h * QR + q) * TT + t, so, w);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_m, RK);
        if constexpr (TAIL) {
            cb_push_back(cb_o, HT);
        }
    }
}
