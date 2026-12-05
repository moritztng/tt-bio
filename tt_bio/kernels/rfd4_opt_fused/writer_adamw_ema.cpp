// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pipelined writer for fused AdamW + optional EMA + optional bf16 shadow.
// Issues DRAM writes for (p, m, v) immediately as Subpass 1 completes, overlapping with Subpass 2
// (EMA + bf16 compute) before issuing DRAM writes for (ema, bf16).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr bool HAS_EMA = get_compile_time_arg_val(1) != 0;
    constexpr bool HAS_BF16 = get_compile_time_arg_val(2) != 0;

    constexpr auto p_args = TensorAccessorArgs<3>();
    constexpr auto m_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto ema_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto bf16_args = TensorAccessorArgs<ema_args.next_compile_time_args_offset()>();
    constexpr uint32_t G = bf16_args.next_compile_time_args_offset();
    uint32_t first_tile, total_tiles;
    if constexpr (get_compile_time_arg_val(G) != 0) {
        const auto sl = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                    get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                    get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                    get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_tile = sl.first;
        total_tiles = sl.num;
    } else {
        first_tile = get_arg_val<uint32_t>(0);
        total_tiles = get_arg_val<uint32_t>(1);
    }
    if (total_tiles == 0) {
        return;
    }

    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t ema_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t bf16_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_p_out = 16;
    constexpr uint32_t cb_m_out = 17;
    constexpr uint32_t cb_v_out = 18;
    constexpr uint32_t cb_ema_out = 19;
    constexpr uint32_t cb_bf16_out = 20;

    const uint32_t f32_bytes = get_tile_size(cb_p_out);
    const uint32_t bf16_bytes = HAS_BF16 ? get_tile_size(cb_bf16_out) : 0;

    const auto sp = TensorAccessor(p_args, p_addr);
    const auto sm = TensorAccessor(m_args, m_addr);
    const auto sv = TensorAccessor(v_args, v_addr);
    const auto sema = TensorAccessor(ema_args, ema_addr);
    const auto sbf16 = TensorAccessor(bf16_args, bf16_addr);

    for (uint32_t done = 0; done < total_tiles; done += GRAN) {
        const uint32_t n = (done + GRAN <= total_tiles) ? GRAN : (total_tiles - done);
        const uint32_t base = first_tile + done;

        // Stage 1: write (p, m, v) immediately while Subpass 2 computes EMA / bf16
        cb_wait_front(cb_p_out, n);
        cb_wait_front(cb_m_out, n);
        cb_wait_front(cb_v_out, n);

        uint32_t rp = get_read_ptr(cb_p_out);
        uint32_t rm = get_read_ptr(cb_m_out);
        uint32_t rv = get_read_ptr(cb_v_out);

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t page = base + j;
            noc_async_write(rp, sp.get_noc_addr(page), f32_bytes);
            noc_async_write(rm, sm.get_noc_addr(page), f32_bytes);
            noc_async_write(rv, sv.get_noc_addr(page), f32_bytes);
            rp += f32_bytes;
            rm += f32_bytes;
            rv += f32_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_p_out, n);
        cb_pop_front(cb_m_out, n);
        cb_pop_front(cb_v_out, n);

        // Stage 2: write (ema, bf16)
        if constexpr (HAS_EMA || HAS_BF16) {
            if constexpr (HAS_EMA) {
                cb_wait_front(cb_ema_out, n);
            }
            if constexpr (HAS_BF16) {
                cb_wait_front(cb_bf16_out, n);
            }
            uint32_t rema = HAS_EMA ? get_read_ptr(cb_ema_out) : 0;
            uint32_t rbf16 = HAS_BF16 ? get_read_ptr(cb_bf16_out) : 0;
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t page = base + j;
                if constexpr (HAS_EMA) {
                    noc_async_write(rema, sema.get_noc_addr(page), f32_bytes);
                    rema += f32_bytes;
                }
                if constexpr (HAS_BF16) {
                    noc_async_write(rbf16, sbf16.get_noc_addr(page), bf16_bytes);
                    rbf16 += bf16_bytes;
                }
            }
            noc_async_writes_flushed();
            if constexpr (HAS_EMA) {
                cb_pop_front(cb_ema_out, n);
            }
            if constexpr (HAS_BF16) {
                cb_pop_front(cb_bf16_out, n);
            }
        }
    }
    noc_async_write_barrier();
}
