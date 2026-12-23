// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gca_attn writer: writes O [BT, 1, Q<=32, H*32] (bfloat16 TILE_LAYOUT).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    if (nt == 0) {
        return;
    }

    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    constexpr uint32_t cb_o = 16;
    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    const auto s_o = TensorAccessor(o_args, o_addr);

    const uint32_t end_t = t0 + nt;
    for (uint32_t t = t0; t < end_t; ++t) {
        cb_wait_front(cb_o, H);
        const uint32_t o_ptr = get_read_ptr(cb_o);
        const uint32_t o_base = t * H;
        for (uint32_t h = 0; h < H; ++h) {
            noc_async_write_tile(o_base + h, s_o, o_ptr + h * TILE_BYTES);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_o, H);
    }
    noc_async_write_barrier();
}
