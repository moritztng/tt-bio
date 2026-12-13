// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge + Sigmoid-Gate backward reader (v2).
// Eliminates 6 RISC-V software divisions per tile via incremental (b, lt, h, s) counters.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t LT = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t cb_d = 0, cb_o = 1, cb_g = 2;

    constexpr auto d_args = TensorAccessorArgs<4>();
    constexpr auto o_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sd = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));

    const uint32_t td = get_tile_size(cb_d);
    const uint32_t to = get_tile_size(cb_o);
    const uint32_t tg = get_tile_size(cb_g);

    uint32_t p = first_tile;
    uint32_t r = p / Kt;
    uint32_t c = p - r * Kt;
    uint32_t b = r / LT;
    uint32_t lt = r - b * LT;
    uint32_t h = c / DT;
    uint32_t s = c - h * DT;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_d, n);
        cb_reserve_back(cb_o, n);
        cb_reserve_back(cb_g, n);
        uint32_t wd = get_write_ptr(cb_d);
        uint32_t wo = get_write_ptr(cb_o);
        uint32_t wg = get_write_ptr(cb_g);
        for (uint32_t j = 0; j < n; ++j, ++p) {
            const uint32_t op = ((b * H + h) * LT + lt) * DT + s;
            noc_async_read_page(p, sd, wd);
            noc_async_read_page(op, so, wo);
            noc_async_read_page(p, sg, wg);
            wd += td;
            wo += to;
            wg += tg;
            if (++s == DT) {
                s = 0;
                if (++h == H) {
                    h = 0;
                    if (++lt == LT) {
                        lt = 0;
                        ++b;
                    }
                }
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_d, n);
        cb_push_back(cb_o, n);
        cb_push_back(cb_g, n);
    }
}
