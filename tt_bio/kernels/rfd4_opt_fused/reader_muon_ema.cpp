// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Muon + EMA reader: streams fp32 tiles of (p, u[, ema]) in GRAN-tile bursts.
// Optionally reads 2 dynamic per-step fp32 scalars (decay_scale, step_scale) from
// a device [S, 1, 1] TILE tensor once at startup into cb_sc for MeshTrace replay compatibility.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_u = 1;
    constexpr uint32_t cb_ema = 2;
    constexpr uint32_t cb_sc = 3;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_EMA = get_compile_time_arg_val(1);
    constexpr uint32_t USE_SCALAR_TENSOR = get_compile_time_arg_val(2);
    constexpr uint32_t SC_DECAY_IDX = get_compile_time_arg_val(3);
    constexpr uint32_t SC_STEP_IDX = get_compile_time_arg_val(4);

    constexpr auto p_args = TensorAccessorArgs<5>();
    constexpr auto u_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto ema_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<ema_args.next_compile_time_args_offset()>();

    const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0));
    const auto su = TensorAccessor(u_args, get_common_arg_val<uint32_t>(1));
    const auto sema = TensorAccessor(ema_args, get_common_arg_val<uint32_t>(2));
    const auto ssc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(3));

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
        cb_reserve_back(cb_sc, 2);
        const uint32_t base = get_write_ptr(cb_sc);
        const uint32_t tile_bytes = get_tile_size(cb_sc);
        noc_async_read(ssc.get_noc_addr(SC_DECAY_IDX), base + 0 * tile_bytes, 64);
        noc_async_read(ssc.get_noc_addr(SC_STEP_IDX), base + 1 * tile_bytes, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t s = 0; s < 2; ++s) {
            volatile tt_l1_ptr uint32_t* w =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + s * tile_bytes);
            const uint32_t bits = w[0];
            for (uint32_t k = 1; k < 1024; ++k) {
                w[k] = bits;
            }
        }
        cb_push_back(cb_sc, 2);
    }

    const uint32_t tile_bytes = get_tile_size(cb_p);
    uint32_t page = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_p, n);
        cb_reserve_back(cb_u, n);
        if constexpr (HAS_EMA) {
            cb_reserve_back(cb_ema, n);
        }

        uint32_t wp = get_write_ptr(cb_p);
        uint32_t wu = get_write_ptr(cb_u);
        uint32_t we = HAS_EMA ? get_write_ptr(cb_ema) : 0;

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t pg = page + j;
            noc_async_read_page(pg, sp, wp);
            noc_async_read_page(pg, su, wu);
            if constexpr (HAS_EMA) {
                noc_async_read_page(pg, sema, we);
                we += tile_bytes;
            }
            wp += tile_bytes;
            wu += tile_bytes;
        }
        noc_async_read_barrier();

        cb_push_back(cb_p, n);
        cb_push_back(cb_u, n);
        if constexpr (HAS_EMA) {
            cb_push_back(cb_ema, n);
        }
        page += n;
    }
}
