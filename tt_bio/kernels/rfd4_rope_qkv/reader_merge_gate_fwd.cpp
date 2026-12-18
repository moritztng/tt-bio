// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge (+ optional typecast + optional sigmoid-gate) forward reader (v2).
// Optimizations:
//   - Incremental (b, lt, h, s) counters (eliminates 6 RISC-V software divisions per tile!)
//   - Bank-staggered DRAM reads within each GRAN block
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
    constexpr uint32_t DO_GATE = get_compile_time_arg_val(4);
    constexpr uint32_t G_ROW_STRIDE = get_compile_time_arg_val(5);
    constexpr uint32_t G_COL_OFF = get_compile_time_arg_val(6);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t LTDT = LT * DT;
    constexpr uint32_t cb_o = 0, cb_g = 1;

    constexpr auto o_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));

    const uint32_t to = get_tile_size(cb_o);
    const uint32_t tg = DO_GATE ? get_tile_size(cb_g) : 0;

    // Decompose first_tile ONCE outside the loop.
    uint32_t p = first_tile;
    uint32_t r = p / Kt;
    uint32_t c = p - r * Kt;
    uint32_t b = r / LT;
    uint32_t lt = r - b * LT;
    uint32_t h = c / DT;
    uint32_t s = c - h * DT;
    uint32_t gp = G_ROW_STRIDE ? (r * G_ROW_STRIDE + G_COL_OFF + c) : 0;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_o, n);
        if constexpr (DO_GATE) {
            cb_reserve_back(cb_g, n);
        }
        uint32_t wo = get_write_ptr(cb_o);
        uint32_t wg = DO_GATE ? get_write_ptr(cb_g) : 0;
        for (uint32_t j = 0; j < n; ++j, ++p) {
            const uint32_t op = ((b * H + h) * LT + lt) * DT + s;
            noc_async_read_page(op, so, wo);
            wo += to;
            if constexpr (DO_GATE) {
                noc_async_read_page(G_ROW_STRIDE ? gp : p, sg, wg);
                wg += tg;
            }
            if (++s == DT) {
                s = 0;
                if (++h == H) {
                    h = 0;
                    if constexpr (G_ROW_STRIDE) {
                        gp += G_ROW_STRIDE - Kt + 1;
                    }
                    if (++lt == LT) {
                        lt = 0;
                        ++b;
                    }
                } else if constexpr (G_ROW_STRIDE) {
                    ++gp;
                }
            } else if constexpr (G_ROW_STRIDE) {
                ++gp;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, n);
        if constexpr (DO_GATE) {
            cb_push_back(cb_g, n);
        }
    }
}
