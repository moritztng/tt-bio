// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed forward writer: writes y [B, N, C] bf16 TILE sequentially.
// Common args: [y_addr].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto y_args = TensorAccessorArgs<1>();
    const auto sy = TensorAccessor(y_args, get_common_arg_val<uint32_t>(0));

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_y = 16;
    const uint32_t ys = get_tile_size(cb_y);

    for (uint32_t i = 0; i < nrows; ++i) {
        cb_wait_front(cb_y, KT);
        uint32_t ry = get_read_ptr(cb_y);
        const uint32_t base = (row0 + i) * KT;
        for (uint32_t c = 0; c < KT; ++c, ry += ys) {
            noc_async_write_page(base + c, sy, ry);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_y, KT);
    }
    noc_async_write_barrier();
}
