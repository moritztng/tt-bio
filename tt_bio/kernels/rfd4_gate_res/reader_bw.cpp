// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res backward reader (tt_bio/rfd4/gate_res_fused.py):
// BCAST_G=0: tile-parallel across all B*Nt*Wt tiles with GRAN-tile double-buffering and row-cached mask.
// BCAST_G=1: column-parallel across B*Wt columns; reads g[b, 0, wt] once per column, streams Nt vertical
//            tiles of (gy, h, optional glo, optional mask) so compute reduces dg over N in-kernel.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

static inline void fill_ones_bf16_tile(uint32_t cb_id) {
    cb_reserve_back(cb_id, 1);
    auto* ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_id));
    for (uint32_t k = 0; k < 512; ++k) {
        ptr[k] = 0x3f803f80u;
    }
    cb_push_back(cb_id, 1);
}

void kernel_main() {
    const uint32_t gy_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t h_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t glo_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_gy = 0;
    constexpr uint32_t cb_h = 1;
    constexpr uint32_t cb_g = 2;
    constexpr uint32_t cb_glo = 3;
    constexpr uint32_t cb_m = 4;
    constexpr uint32_t cb_ones = 5;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t DUAL_IN = get_compile_time_arg_val(1);
    constexpr uint32_t MASKED = get_compile_time_arg_val(2);
    constexpr uint32_t BCAST_G = get_compile_time_arg_val(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(5);

    constexpr auto gy_args = TensorAccessorArgs<6>();
    constexpr auto h_args = TensorAccessorArgs<gy_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto glo_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<glo_args.next_compile_time_args_offset()>();
    const auto sgy = TensorAccessor(gy_args, gy_addr);
    const auto sh = TensorAccessor(h_args, h_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto sglo = TensorAccessor(glo_args, glo_addr);
    const auto sm = TensorAccessor(m_args, m_addr);

    constexpr uint32_t G = m_args.next_compile_time_args_offset();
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

    if constexpr (MASKED || BCAST_G) {
        fill_ones_bf16_tile(cb_ones);
    }

    const uint32_t tile_gy = get_tile_size(cb_gy);
    const uint32_t tile_h = get_tile_size(cb_h);
    const uint32_t tile_g = get_tile_size(cb_g);
    const uint32_t tile_glo = DUAL_IN ? get_tile_size(cb_glo) : 0;

    if constexpr (BCAST_G) {
        // Each unit is one (b, wt) column of Nt vertical tiles.
        uint32_t b = first_unit / Wt;
        uint32_t wt = first_unit % Wt;
        for (uint32_t c = 0; c < num_units; ++c) {
            cb_reserve_back(cb_g, 1);
            noc_async_read_page(first_unit + c, sg, get_write_ptr(cb_g));
            noc_async_read_barrier();
            cb_push_back(cb_g, 1);

            for (uint32_t nt = 0; nt < Nt; ++nt) {
                const uint32_t row = b * Nt + nt;
                const uint32_t page = row * Wt + wt;
                cb_reserve_back(cb_gy, 1);
                cb_reserve_back(cb_h, 1);
                if constexpr (DUAL_IN) {
                    cb_reserve_back(cb_glo, 1);
                }
                if constexpr (MASKED) {
                    cb_reserve_back(cb_m, 1);
                }
                noc_async_read_page(page, sgy, get_write_ptr(cb_gy));
                noc_async_read_page(page, sh, get_write_ptr(cb_h));
                if constexpr (DUAL_IN) {
                    noc_async_read_page(page, sglo, get_write_ptr(cb_glo));
                }
                if constexpr (MASKED) {
                    noc_async_read_page(row, sm, get_write_ptr(cb_m));
                }
                noc_async_read_barrier();
                cb_push_back(cb_gy, 1);
                cb_push_back(cb_h, 1);
                if constexpr (DUAL_IN) {
                    cb_push_back(cb_glo, 1);
                }
                if constexpr (MASKED) {
                    cb_push_back(cb_m, 1);
                }
            }
            if (++wt == Wt) {
                wt = 0;
                ++b;
            }
        }
    } else {
        uint32_t page = first_unit;
        uint32_t row = MASKED ? (first_unit / Wt) : 0;
        uint32_t col = MASKED ? (first_unit % Wt) : 0;
        uint32_t cb_pos = 0;
        bool need_mask = (MASKED != 0);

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

            bool loaded_mask = false;
            if constexpr (MASKED) {
                if (need_mask) {
                    cb_reserve_back(cb_m, 1);
                    noc_async_read_page(row, sm, get_write_ptr(cb_m));
                    need_mask = false;
                    loaded_mask = true;
                }
            }

            cb_reserve_back(cb_gy, n);
            cb_reserve_back(cb_h, n);
            cb_reserve_back(cb_g, n);
            if constexpr (DUAL_IN) {
                cb_reserve_back(cb_glo, n);
            }
            uint32_t wgy = get_write_ptr(cb_gy);
            uint32_t wh = get_write_ptr(cb_h);
            uint32_t wg = get_write_ptr(cb_g);
            uint32_t wglo = DUAL_IN ? get_write_ptr(cb_glo) : 0;

            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read_page(page + j, sgy, wgy);
                noc_async_read_page(page + j, sh, wh);
                noc_async_read_page(page + j, sg, wg);
                wgy += tile_gy;
                wh += tile_h;
                wg += tile_g;
                if constexpr (DUAL_IN) {
                    noc_async_read_page(page + j, sglo, wglo);
                    wglo += tile_glo;
                }
            }
            noc_async_read_barrier();
            if constexpr (MASKED) {
                if (loaded_mask) {
                    cb_push_back(cb_m, 1);
                }
            }
            cb_push_back(cb_gy, n);
            cb_push_back(cb_h, n);
            cb_push_back(cb_g, n);
            if constexpr (DUAL_IN) {
                cb_push_back(cb_glo, n);
            }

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
                    ++row;
                    need_mask = true;
                }
            }
        }
    }
}
