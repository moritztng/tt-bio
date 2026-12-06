// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard forward writer:
// Writes sequential pages of out [B, N, N, C] bf16 TILE.
// Common args: [out_addr].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t GRAN = get_compile_time_arg_val(2);
    constexpr auto o_args = TensorAccessorArgs<3>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t ROW_TILES = NT * KT;
    const uint32_t os = get_tile_size(cb_out);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * ROW_TILES;
        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
            cb_wait_front(cb_out, GRAN);
            uint32_t ro = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < GRAN; ++k, ro += os) {
                noc_async_write_page(base + t0 + k, so, ro);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, GRAN);
        }
    }
    noc_async_write_barrier();
}
