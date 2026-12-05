// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RFD4 SwiGLU forward writer: drains c_16 (h = a * silu(g)) contiguously in GRAN-tile chunks.
#include "api/dataflow/dataflow_api.h"

#include "work_slice.hpp"

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr auto h_args = TensorAccessorArgs<1>();
    const auto s_h = TensorAccessor(h_args, get_common_arg_val<uint32_t>(0));

    constexpr uint32_t G = h_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

    constexpr uint32_t cb_h = 16;
    const uint32_t tb = get_tile_size(cb_h);

    uint32_t page = s.first;
    for (uint32_t i = 0; i < s.num; i += GRAN) {
        const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
        cb_wait_front(cb_h, n);
        uint32_t rp = get_read_ptr(cb_h);
        for (uint32_t j = 0; j < n; ++j, rp += tb) {
            noc_async_write_page(page + j, s_h, rp);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_h, n);
        page += n;
    }
    noc_async_write_barrier();
}
