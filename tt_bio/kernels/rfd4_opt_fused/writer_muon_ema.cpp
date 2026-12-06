// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Muon + EMA writer: writes updated fp32 tiles (p[, ema]) and optional bf16 shadow.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_p_out = 16;
    constexpr uint32_t cb_ema_out = 17;
    constexpr uint32_t cb_bf16_out = 18;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HAS_EMA = get_compile_time_arg_val(1);
    constexpr uint32_t HAS_BF16 = get_compile_time_arg_val(2);

    constexpr auto p_args = TensorAccessorArgs<3>();
    constexpr auto ema_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto bf16_args = TensorAccessorArgs<ema_args.next_compile_time_args_offset()>();

    const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(0));
    const auto sema = TensorAccessor(ema_args, get_common_arg_val<uint32_t>(1));
    const auto sbf = TensorAccessor(bf16_args, get_common_arg_val<uint32_t>(2));

    constexpr uint32_t G = bf16_args.next_compile_time_args_offset();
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

    const uint32_t tile_bytes = get_tile_size(cb_p_out);
    const uint32_t bf16_bytes = HAS_BF16 ? get_tile_size(cb_bf16_out) : 0;

    uint32_t page = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_p_out, n);
        if constexpr (HAS_EMA) {
            cb_wait_front(cb_ema_out, n);
        }
        if constexpr (HAS_BF16) {
            cb_wait_front(cb_bf16_out, n);
        }

        uint32_t rp = get_read_ptr(cb_p_out);
        uint32_t re = HAS_EMA ? get_read_ptr(cb_ema_out) : 0;
        uint32_t rb = HAS_BF16 ? get_read_ptr(cb_bf16_out) : 0;

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t pg = page + j;
            noc_async_write(rp, sp.get_noc_addr(pg), tile_bytes);
            if constexpr (HAS_EMA) {
                noc_async_write(re, sema.get_noc_addr(pg), tile_bytes);
                re += tile_bytes;
            }
            if constexpr (HAS_BF16) {
                noc_async_write(rb, sbf.get_noc_addr(pg), bf16_bytes);
                rb += bf16_bytes;
            }
            rp += tile_bytes;
        }
        noc_async_writes_flushed();

        cb_pop_front(cb_p_out, n);
        if constexpr (HAS_EMA) {
            cb_pop_front(cb_ema_out, n);
        }
        if constexpr (HAS_BF16) {
            cb_pop_front(cb_bf16_out, n);
        }
        page += n;
    }
    noc_async_write_barrier();
}
