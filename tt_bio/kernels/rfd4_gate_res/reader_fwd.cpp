// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_gate_res forward reader (tt_bio/rfd4/gate_res_fused.py):
// Streams h, g (full [B, N, D] or row-broadcast [B, 1, D]), optional residual x, and optional
// per-token mask [B, N, 1] into L1 CBs with GRAN-tile double-buffering and compact genq split.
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
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(3);

    constexpr uint32_t cb_h = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_x = 2;
    constexpr uint32_t cb_m = 3;
    constexpr uint32_t cb_ones = 4;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_RES = get_compile_time_arg_val(1);
    constexpr uint32_t MASKED = get_compile_time_arg_val(2);
    constexpr uint32_t BCAST_G = get_compile_time_arg_val(3);
    constexpr uint32_t Wt = get_compile_time_arg_val(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(5);
    static_assert(!(BCAST_G == 2 && MASKED), "BCAST_G==2 requires MASKED==0");

    const uint32_t g_row_base = (BCAST_G == 2) ? get_common_arg_val<uint32_t>(4) : 0;
    const uint32_t g_row_stride = (BCAST_G == 2) ? get_common_arg_val<uint32_t>(5) : 1;
    const uint32_t g_total_wt = (BCAST_G == 2) ? get_common_arg_val<uint32_t>(6) : Wt;
    const uint32_t g_col_off = (BCAST_G == 2) ? get_common_arg_val<uint32_t>(7) : 0;

    constexpr auto h_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto sh = TensorAccessor(h_args, h_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sm = TensorAccessor(m_args, m_addr);

    constexpr uint32_t G = m_args.next_compile_time_args_offset();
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

    if constexpr (BCAST_G == 1) {
        fill_ones_bf16_tile(cb_ones);
    }

    const uint32_t tile_h = get_tile_size(cb_h);
    const uint32_t tile_g = get_tile_size(cb_g);
    const uint32_t tile_x = HAS_RES ? get_tile_size(cb_x) : 0;

    uint32_t page = first_tile;
    uint32_t row = (MASKED || BCAST_G != 0) ? (first_tile / Wt) : 0;
    uint32_t col = (MASKED || BCAST_G != 0) ? (first_tile % Wt) : 0;
    uint32_t b = (BCAST_G != 0) ? (row / Nt) : 0;
    uint32_t nt = (BCAST_G != 0) ? (row % Nt) : 0;
    uint32_t cb_pos = 0;
    bool need_mask = (MASKED != 0);

    for (uint32_t i = 0; i < num_tiles; ) {
        uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        if constexpr (MASKED || BCAST_G == 1) {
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

        cb_reserve_back(cb_h, n);
        cb_reserve_back(cb_g, n);
        if constexpr (HAS_RES) {
            cb_reserve_back(cb_x, n);
        }
        uint32_t wh = get_write_ptr(cb_h);
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wx = HAS_RES ? get_write_ptr(cb_x) : 0;

        for (uint32_t j = 0; j < n; ++j) {
            noc_async_read_page(page + j, sh, wh);
            wh += tile_h;
            if constexpr (BCAST_G == 2) {
                noc_async_read_page((g_row_base + b * g_row_stride) * g_total_wt + g_col_off + col, sg, wg);
                if (++col == Wt) {
                    col = 0;
                    if (++nt == Nt) {
                        nt = 0;
                        ++b;
                    }
                }
            } else if constexpr (BCAST_G == 1) {
                noc_async_read_page(b * Wt + col + j, sg, wg);
            } else {
                noc_async_read_page(page + j, sg, wg);
            }
            wg += tile_g;
            if constexpr (HAS_RES) {
                noc_async_read_page(page + j, sx, wx);
                wx += tile_x;
            }
        }

        noc_async_read_barrier();
        if constexpr (MASKED) {
            if (loaded_mask) {
                cb_push_back(cb_m, 1);
            }
        }
        cb_push_back(cb_h, n);
        cb_push_back(cb_g, n);
        if constexpr (HAS_RES) {
            cb_push_back(cb_x, n);
        }

        page += n;
        i += n;
        if constexpr (MASKED || BCAST_G == 1) {
            cb_pos += n;
            if (cb_pos == 2 * GRAN) {
                cb_pos = 0;
            }
            col += n;
            if (col == Wt) {
                col = 0;
                ++row;
                if constexpr (MASKED) {
                    need_mask = true;
                }
                if constexpr (BCAST_G == 1) {
                    if (++nt == Nt) {
                        nt = 0;
                        ++b;
                    }
                }
            }
        }
    }
}
