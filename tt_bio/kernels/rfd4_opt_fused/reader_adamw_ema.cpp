// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused AdamW + EMA reader: streams fp32 tiles of (p, g, m, v[, ema]) in GRAN-tile bursts.
// Optionally reads 4 dynamic per-step fp32 scalars (grad_scale, inv_bc1, inv_bc2, lr) from
// a device [S, 1, 1] TILE tensor once at startup into cb_sc for MeshTrace replay compatibility.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_m = 2;
    constexpr uint32_t cb_v = 3;
    constexpr uint32_t cb_ema = 4;
    constexpr uint32_t cb_sc = 5;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_EMA = get_compile_time_arg_val(1);
    constexpr uint32_t USE_SCALAR_TENSOR = get_compile_time_arg_val(2);
    constexpr uint32_t SC_CLIP_IDX = get_compile_time_arg_val(3);
    constexpr uint32_t SC_INV_BC1_IDX = get_compile_time_arg_val(4);
    constexpr uint32_t SC_INV_BC2_IDX = get_compile_time_arg_val(5);
    constexpr uint32_t SC_LR_IDX = get_compile_time_arg_val(6);

    constexpr auto p_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto ema_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<ema_args.next_compile_time_args_offset()>();

    const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(2));
    const auto sv = TensorAccessor(v_args, get_common_arg_val<uint32_t>(3));
    const auto sema = TensorAccessor(ema_args, get_common_arg_val<uint32_t>(4));
    const auto ssc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(5));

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
        cb_reserve_back(cb_sc, 4);
        const uint32_t base = get_write_ptr(cb_sc);
        const uint32_t tile_bytes = get_tile_size(cb_sc);
        // 64-byte aligned reads of element (0, 0) from each scalar page into each tile's word 0.
        noc_async_read(ssc.get_noc_addr(SC_CLIP_IDX), base + 0 * tile_bytes, 64);
        noc_async_read(ssc.get_noc_addr(SC_INV_BC1_IDX), base + 1 * tile_bytes, 64);
        noc_async_read(ssc.get_noc_addr(SC_INV_BC2_IDX), base + 2 * tile_bytes, 64);
        noc_async_read(ssc.get_noc_addr(SC_LR_IDX), base + 3 * tile_bytes, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t s = 0; s < 4; ++s) {
            volatile tt_l1_ptr uint32_t* w =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + s * tile_bytes);
            const uint32_t bits = w[0];
            for (uint32_t k = 1; k < 1024; ++k) {
                w[k] = bits;
            }
        }
        cb_push_back(cb_sc, 4);
    }

    const uint32_t tile_bytes = get_tile_size(cb_p);
    uint32_t page = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_p, n);
        cb_reserve_back(cb_g, n);
        cb_reserve_back(cb_m, n);
        cb_reserve_back(cb_v, n);
        if constexpr (HAS_EMA) {
            cb_reserve_back(cb_ema, n);
        }

        uint32_t wp = get_write_ptr(cb_p);
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wm = get_write_ptr(cb_m);
        uint32_t wv = get_write_ptr(cb_v);
        uint32_t we = HAS_EMA ? get_write_ptr(cb_ema) : 0;

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t pg = page + j;
            noc_async_read_page(pg, sp, wp);
            noc_async_read_page(pg, sg, wg);
            noc_async_read_page(pg, sm, wm);
            noc_async_read_page(pg, sv, wv);
            if constexpr (HAS_EMA) {
                noc_async_read_page(pg, sema, we);
                we += tile_bytes;
            }
            wp += tile_bytes;
            wg += tile_bytes;
            wm += tile_bytes;
            wv += tile_bytes;
        }
        noc_async_read_barrier();

        cb_push_back(cb_p, n);
        cb_push_back(cb_g, n);
        cb_push_back(cb_m, n);
        cb_push_back(cb_v, n);
        if constexpr (HAS_EMA) {
            cb_push_back(cb_ema, n);
        }
        page += n;
    }
}
