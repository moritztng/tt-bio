// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pwa_heads writer (tt_bio/pwa_heads.py). Unit u = q*TT + t leaves c_16 as
//   head: HT tiles, pages (h*QR + q)*TT + t of the head-major [heads, QR*32, T] value;
//   tail: RK = RG*KM tiles in (i, c) order, pages ((q*RG + i)*KM + c)*TT + t of the [rows, c_m, T] output (rows
//         past ROWS, a ragged last group, are dropped).
// Drained W tiles at a time, compute's dest pass.
//
// Common runtime args: out address. Per-core runtime args: first unit, unit count.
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
    constexpr uint32_t W = get_compile_time_arg_val(7);
    constexpr uint32_t N = TAIL ? RG * KM : HT;
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<8>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const uint32_t tile = get_tile_size(cb_out);
    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t q = u / TT, t = u % TT;
        for (uint32_t n = 0; n < N; n += W) {
            cb_wait_front(cb_out, W);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t j = n; j < n + W; ++j, rd += tile) {
                if (TAIL && q * RG + j / KM >= ROWS) {
                    continue;  // a ragged last group's missing rows
                }
                noc_async_write_page(TAIL ? (q * RG * KM + j) * TT + t : (j * QR + q) * TT + t, so, rd);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, W);
        }
    }
}
