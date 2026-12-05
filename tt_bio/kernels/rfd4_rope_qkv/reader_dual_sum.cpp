// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual leading-axis reduction reader: reduces pq [mq, 1, C] -> dq_g [1, C]
// and pk [mk, 1, C] -> dk_g [1, C] in a single kernel launch.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t MQ = get_compile_time_arg_val(1);
    constexpr uint32_t MK = get_compile_time_arg_val(2);
    constexpr uint32_t BLK = get_compile_time_arg_val(3);
    constexpr uint32_t cb_in = 0;

    constexpr auto pq_args = TensorAccessorArgs<4>();
    constexpr auto pk_args = TensorAccessorArgs<pq_args.next_compile_time_args_offset()>();
    const auto spq = TensorAccessor(pq_args, get_common_arg_val<uint32_t>(0));
    const auto spk = TensorAccessor(pk_args, get_common_arg_val<uint32_t>(1));
    const uint32_t ts = get_tile_size(cb_in);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t u = first_tile + i;
        const bool is_k = u >= Kt;
        const uint32_t col = is_k ? (u - Kt) : u;
        const uint32_t G = is_k ? MK : MQ;
        for (uint32_t s0 = 0; s0 < G; s0 += BLK) {
            const uint32_t n = (G - s0 < BLK) ? (G - s0) : BLK;
            cb_reserve_back(cb_in, n);
            uint32_t w = get_write_ptr(cb_in);
            if (!is_k) {
                for (uint32_t j = 0; j < n; ++j, w += ts) {
                    noc_async_read_page((s0 + j) * Kt + col, spq, w);
                }
            } else {
                for (uint32_t j = 0; j < n; ++j, w += ts) {
                    noc_async_read_page((s0 + j) * Kt + col, spk, w);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, n);
        }
    }
}
