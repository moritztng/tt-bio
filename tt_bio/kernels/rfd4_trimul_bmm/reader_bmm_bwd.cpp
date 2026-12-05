// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused single-pass TriMul backward BMM reader (tt_bio/rfd4/trimul_bmm_fused.py).
// Reads dC[c] ONCE into cb_dc (c_0, double-buffered across channels), then loads B[c] followed by A[c]
// into cb_ab (c_1, double-buffered so A[c] prefetches while compute produces dA[c] from dC[c] and B[c]).
// Eliminates 100% of the second DRAM read of dC across all 14 backward TriMul contractions per micro-step.
//
// Common runtime args: dc_addr, a_addr, b_addr.
// Per-core runtime args: first_ch, num_ch.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dc_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);

    constexpr uint32_t NT = get_compile_time_arg_val(0);  // square N/32 (MT=KT=NT)
    constexpr uint32_t CH_TILES = NT * NT;

    constexpr uint32_t cb_dc = 0;
    constexpr uint32_t cb_ab = 1;

    constexpr auto dc_args = TensorAccessorArgs<1>();
    constexpr auto a_args = TensorAccessorArgs<dc_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sdc = TensorAccessor(dc_args, dc_addr);
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);

    const uint32_t tb_dc = get_tile_size(cb_dc);
    const uint32_t tb_ab = get_tile_size(cb_ab);

    for (uint32_t c = first_ch; c < first_ch + num_ch; ++c) {
        const uint32_t base = c * CH_TILES;

        // Burst 1: load dC[c] and B[c] together (1 barrier) so compute starts dA[c] immediately.
        cb_reserve_back(cb_dc, CH_TILES);
        cb_reserve_back(cb_ab, CH_TILES);
        uint32_t wdc = get_write_ptr(cb_dc);
        uint32_t wb = get_write_ptr(cb_ab);
        for (uint32_t i = 0; i < CH_TILES; ++i, wdc += tb_dc, wb += tb_ab) {
            noc_async_read_page(base + i, sdc, wdc);
            noc_async_read_page(base + i, sb, wb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dc, CH_TILES);
        cb_push_back(cb_ab, CH_TILES);

        // Burst 2: load A[c] into the second half of cb_ab while compute runs dA[c].
        cb_reserve_back(cb_ab, CH_TILES);
        uint32_t wa = get_write_ptr(cb_ab);
        for (uint32_t i = 0; i < CH_TILES; ++i, wa += tb_ab) {
            noc_async_read_page(base + i, sa, wa);
        }
        noc_async_read_barrier();
        cb_push_back(cb_ab, CH_TILES);
    }
}
