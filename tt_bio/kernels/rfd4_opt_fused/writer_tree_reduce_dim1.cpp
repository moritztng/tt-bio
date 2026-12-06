// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 dim-1 binary-tree reduction writer.
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto s_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));

    constexpr uint32_t G = out_args.next_compile_time_args_offset();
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

    const uint32_t tile_bytes = get_tile_size(cb_out);
    uint32_t page = first_tile;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_out, n);
        uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write(rp, s_out.get_noc_addr(page + j), tile_bytes);
            rp += tile_bytes;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n);
        page += n;
    }
    noc_async_write_barrier();
}
