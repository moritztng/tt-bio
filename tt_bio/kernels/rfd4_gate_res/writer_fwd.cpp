// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res forward writer (tt_bio/rfd4/gate_res_fused.py):
// Drains cb_y (and optional cb_lo under DUAL=1) page-for-page to DRAM.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lo_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t cb_y = 16;
    constexpr uint32_t cb_lo = 17;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t DUAL = get_compile_time_arg_val(1);
    constexpr uint32_t ROW_CLAMP = get_compile_time_arg_val(2);
    constexpr uint32_t Wt = get_compile_time_arg_val(3);

    constexpr auto y_args = TensorAccessorArgs<4>();
    constexpr auto lo_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    const auto sy = TensorAccessor(y_args, y_addr);
    const auto slo = TensorAccessor(lo_args, lo_addr);

    constexpr uint32_t G = lo_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_tile, num_tiles;
    if constexpr (COMPACT) {
        const auto s = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                   get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                   get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                   get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_tile = s.first;
        num_tiles = s.num;
    } else {
        first_tile = get_arg_val<uint32_t>(0);
        num_tiles = get_arg_val<uint32_t>(1);
    }

    const uint32_t tile_y = get_tile_size(cb_y);
    const uint32_t tile_lo = DUAL ? get_tile_size(cb_lo) : 0;

    uint32_t page = first_tile;
    uint32_t col = ROW_CLAMP ? (first_tile % Wt) : 0;
    uint32_t cb_pos = 0;

    for (uint32_t i = 0; i < num_tiles; ) {
        uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        if constexpr (ROW_CLAMP) {
            const uint32_t row_rem = Wt - col;
            if (n > row_rem) {
                n = row_rem;
            }
            const uint32_t ring_rem = (2 * GRAN) - cb_pos;
            if (n > ring_rem) {
                n = ring_rem;
            }
        }

        cb_wait_front(cb_y, n);
        uint32_t ry = get_read_ptr(cb_y);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write(ry, sy.get_noc_addr(page + j), tile_y);
            ry += tile_y;
        }
        if constexpr (DUAL) {
            cb_wait_front(cb_lo, n);
            uint32_t rlo = get_read_ptr(cb_lo);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write(rlo, slo.get_noc_addr(page + j), tile_lo);
                rlo += tile_lo;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_y, n);
        if constexpr (DUAL) {
            cb_pop_front(cb_lo, n);
        }

        page += n;
        i += n;
        if constexpr (ROW_CLAMP) {
            cb_pos += n;
            if (cb_pos == 2 * GRAN) {
                cb_pos = 0;
            }
            col += n;
            if (col == Wt) {
                col = 0;
            }
        }
    }
    noc_async_write_barrier();
}
