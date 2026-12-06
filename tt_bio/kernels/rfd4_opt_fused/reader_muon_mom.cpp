// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Muon momentum + Nesterov reader: streams fp32 tiles of (g, m) in GRAN-tile bursts.
// Optionally reads 1 dynamic per-step fp32 scalar (clip_muon) from a device [S, 1, 1] TILE tensor.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_g = 0;
    constexpr uint32_t cb_m = 1;
    constexpr uint32_t cb_sc = 2;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t USE_SCALAR_TENSOR = get_compile_time_arg_val(1);
    constexpr uint32_t SC_CLIP_IDX = get_compile_time_arg_val(2);

    constexpr auto g_args = TensorAccessorArgs<3>();
    constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(0));
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(1));
    const auto ssc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(2));

    constexpr uint32_t G = sc_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_tile, num_tiles;
    if constexpr (COMPACT) {
        const auto sl = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                    get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                    get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                    get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_tile = sl.first;
        num_tiles = sl.num;
    } else {
        first_tile = get_arg_val<uint32_t>(0);
        num_tiles = get_arg_val<uint32_t>(1);
    }

    if constexpr (USE_SCALAR_TENSOR) {
        cb_reserve_back(cb_sc, 1);
        const uint32_t base = get_write_ptr(cb_sc);
        noc_async_read(ssc.get_noc_addr(SC_CLIP_IDX), base, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
        const uint32_t bits = w[0];
        for (uint32_t k = 1; k < 1024; ++k) {
            w[k] = bits;
        }
        cb_push_back(cb_sc, 1);
    }

    const uint32_t tile_bytes = get_tile_size(cb_g);
    uint32_t page = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_g, n);
        cb_reserve_back(cb_m, n);
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wm = get_write_ptr(cb_m);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t pg = page + j;
            noc_async_read_page(pg, sg, wg);
            noc_async_read_page(pg, sm, wm);
            wg += tile_bytes;
            wm += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, n);
        cb_push_back(cb_m, n);
        page += n;
    }
}
