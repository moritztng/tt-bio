// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 dim-1 binary-tree reduction reader.
// Input tensor shape: [1, N, R, C] fp32 TILE INTERLEAVED (N in {2, 4, 8}).
// For each assigned output tile t, reads N tiles x[0, 0..N-1, t] into cb_in.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_in = 0;

    constexpr uint32_t N_SLICES = get_compile_time_arg_val(0);
    constexpr uint32_t TILES_PER_SLICE = get_compile_time_arg_val(1);
    constexpr auto in_args = TensorAccessorArgs<2>();
    const auto s_in = TensorAccessor(in_args, get_common_arg_val<uint32_t>(0));

    constexpr uint32_t G = in_args.next_compile_time_args_offset();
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

    const uint32_t tile_bytes = get_tile_size(cb_in);
    for (uint32_t i = 0; i < num_tiles; ++i) {
        const uint32_t t = first_tile + i;
        cb_reserve_back(cb_in, N_SLICES);
        uint32_t wp = get_write_ptr(cb_in);
        for (uint32_t s = 0; s < N_SLICES; ++s) {
            noc_async_read_page(s * TILES_PER_SLICE + t, s_in, wp);
            wp += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, N_SLICES);
    }
}
