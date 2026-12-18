// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// keep_mul reader: work unit u = (word row g, tile q of a row) reads its word tile ONCE into c_1, then the pair
// tile q of every row r = g + W * i (i = 0, 1, ..., r < N) into c_0. A word tile feeds up to 32 pair tiles, so
// reading it per pair tile would be twice the pair's own bytes in int32 words.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t t_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t num = get_arg_val<uint32_t>(1);
    constexpr uint32_t TP = get_compile_time_arg_val(0);  // tiles per pair row
    constexpr uint32_t W = get_compile_time_arg_val(1);   // word rows
    constexpr uint32_t N = get_compile_time_arg_val(3);   // pair rows
    constexpr auto t_args = TensorAccessorArgs<4>();
    constexpr auto w_args = TensorAccessorArgs<t_args.next_compile_time_args_offset()>();
    const auto ts = TensorAccessor(t_args, t_addr);
    const auto ws = TensorAccessor(w_args, w_addr);
    constexpr uint32_t cb_t = 0, cb_w = 1;

    for (uint32_t u = first; u < first + num; ++u) {
        const uint32_t g = u / TP, q = u - (u / TP) * TP;
        cb_reserve_back(cb_w, 1);
        noc_async_read_page(u, ws, get_write_ptr(cb_w));
        noc_async_read_barrier();
        cb_push_back(cb_w, 1);
        for (uint32_t r = g; r < N; r += W) {
            cb_reserve_back(cb_t, 1);
            noc_async_read_page(r * TP + q, ts, get_write_ptr(cb_t));
            noc_async_read_barrier();
            cb_push_back(cb_t, 1);
        }
    }
}
