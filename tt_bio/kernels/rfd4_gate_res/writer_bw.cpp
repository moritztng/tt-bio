// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res backward writer (tt_bio/rfd4/gate_res_fused.py):
// Drains cb_dh, cb_dg, and optional cb_dx (WRITE_DX=1) to DRAM.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    const uint32_t dh_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t dx_addr = get_common_arg_val<uint32_t>(2);

    constexpr uint32_t cb_dh = 16;
    constexpr uint32_t cb_dg = 17;
    constexpr uint32_t cb_dx = 18;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_DX = get_compile_time_arg_val(1);
    constexpr uint32_t MASKED = get_compile_time_arg_val(2);
    constexpr uint32_t BCAST_G = get_compile_time_arg_val(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(5);

    constexpr auto dh_args = TensorAccessorArgs<6>();
    constexpr auto dg_args = TensorAccessorArgs<dh_args.next_compile_time_args_offset()>();
    constexpr auto dx_args = TensorAccessorArgs<dg_args.next_compile_time_args_offset()>();
    const auto sdh = TensorAccessor(dh_args, dh_addr);
    const auto sdg = TensorAccessor(dg_args, dg_addr);
    const auto sdx = TensorAccessor(dx_args, dx_addr);

    constexpr uint32_t G = dx_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_unit, num_units;
    if constexpr (COMPACT) {
        const auto s = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                   get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                   get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                   get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_unit = s.first;
        num_units = s.num;
    } else {
        first_unit = get_arg_val<uint32_t>(0);
        num_units = get_arg_val<uint32_t>(1);
    }

    const uint32_t tile_dh = get_tile_size(cb_dh);
    const uint32_t tile_dg = get_tile_size(cb_dg);
    const uint32_t tile_dx = WRITE_DX ? get_tile_size(cb_dx) : 0;

    if constexpr (BCAST_G) {
        uint32_t b = first_unit / Wt;
        uint32_t wt = first_unit % Wt;
        for (uint32_t c = 0; c < num_units; ++c) {
            for (uint32_t nt = 0; nt < Nt; ++nt) {
                const uint32_t page = (b * Nt + nt) * Wt + wt;
                cb_wait_front(cb_dh, 1);
                noc_async_write(get_read_ptr(cb_dh), sdh.get_noc_addr(page), tile_dh);
                if constexpr (WRITE_DX) {
                    cb_wait_front(cb_dx, 1);
                    noc_async_write(get_read_ptr(cb_dx), sdx.get_noc_addr(page), tile_dx);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_dh, 1);
                if constexpr (WRITE_DX) {
                    cb_pop_front(cb_dx, 1);
                }
            }
            cb_wait_front(cb_dg, 1);
            noc_async_write(get_read_ptr(cb_dg), sdg.get_noc_addr(first_unit + c), tile_dg);
            noc_async_writes_flushed();
            cb_pop_front(cb_dg, 1);
            if (++wt == Wt) {
                wt = 0;
                ++b;
            }
        }
    } else {
        uint32_t page = first_unit;
        uint32_t col = MASKED ? (first_unit % Wt) : 0;
        uint32_t cb_pos = 0;
        for (uint32_t i = 0; i < num_units; ) {
            uint32_t n = (num_units - i < GRAN) ? (num_units - i) : GRAN;
            if constexpr (MASKED) {
                const uint32_t row_rem = Wt - col;
                if (n > row_rem) {
                    n = row_rem;
                }
                const uint32_t ring_rem = (2 * GRAN) - cb_pos;
                if (n > ring_rem) {
                    n = ring_rem;
                }
            }

            if constexpr (WRITE_DX) {
                cb_wait_front(cb_dx, n);
                uint32_t rdx = get_read_ptr(cb_dx);
                for (uint32_t j = 0; j < n; ++j) {
                    noc_async_write(rdx, sdx.get_noc_addr(page + j), tile_dx);
                    rdx += tile_dx;
                }
            }
            cb_wait_front(cb_dh, n);
            cb_wait_front(cb_dg, n);
            uint32_t rdh = get_read_ptr(cb_dh);
            uint32_t rdg = get_read_ptr(cb_dg);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write(rdh, sdh.get_noc_addr(page + j), tile_dh);
                noc_async_write(rdg, sdg.get_noc_addr(page + j), tile_dg);
                rdh += tile_dh;
                rdg += tile_dg;
            }
            noc_async_writes_flushed();
            if constexpr (WRITE_DX) {
                cb_pop_front(cb_dx, n);
            }
            cb_pop_front(cb_dh, n);
            cb_pop_front(cb_dg, n);

            page += n;
            i += n;
            if constexpr (MASKED) {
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
    }
    noc_async_write_barrier();
}
