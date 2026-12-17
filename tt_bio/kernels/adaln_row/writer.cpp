// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t S_B = get_compile_time_arg_val(1);
    constexpr uint32_t RH_B = get_compile_time_arg_val(2);
    constexpr auto sh_args = TensorAccessorArgs<3>();
    constexpr auto o_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();

    const auto sh = TensorAccessor(sh_args, get_common_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
    const uint32_t sh_off = get_common_arg_val<uint32_t>(2);
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);

    constexpr uint32_t sh_cb = tt::CBIndex::c_9;
    constexpr uint32_t o_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(o_cb);

    for (uint32_t k = 0; k < nr; ++k) {
        const uint32_t r = r0 + k;
        cb_reserve_back(sh_cb, KT);
        uint32_t w = get_write_ptr(sh_cb);
        const uint32_t p0 = (r % RH_B) * S_B + sh_off;
        for (uint32_t t = 0; t < KT; ++t, w += tb) noc_async_read_page(p0 + t, sh, w);
        noc_async_read_barrier();
        cb_push_back(sh_cb, KT);

        cb_wait_front(o_cb, KT);
        uint32_t rd = get_read_ptr(o_cb);
        for (uint32_t t = 0; t < KT; ++t, rd += tb) noc_async_write_page(r * KT + t, out, rd);
        noc_async_write_barrier();
        cb_pop_front(o_cb, KT);
    }
}
