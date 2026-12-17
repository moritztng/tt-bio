// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dit_ew_f32 writer: drains c_16 contiguously in GRAN-tile chunks (in-place or out-of-place).
#include "api/dataflow/dataflow_api.h"

#include "../rfd4_swiglu/work_slice.hpp"

void kernel_main() {
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto s_o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));

    constexpr uint32_t G = o_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

    constexpr uint32_t cb_o = 16;
    const uint32_t tb = get_tile_size(cb_o);

    uint32_t page = s.first;
    for (uint32_t i = 0; i < s.num; i += GRAN) {
        const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
        cb_wait_front(cb_o, n);
        uint32_t rp = get_read_ptr(cb_o);
        for (uint32_t j = 0; j < n; ++j, rp += tb) {
            noc_async_write_page(page + j, s_o, rp);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_o, n);
        page += n;
    }
    noc_async_write_barrier();
}
