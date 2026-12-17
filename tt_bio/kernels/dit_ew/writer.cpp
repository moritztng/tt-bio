// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    constexpr uint32_t STRIDE = get_compile_time_arg_val(1);
    constexpr auto ao = TensorAccessorArgs<2>();
    const uint32_t addr = get_common_arg_val<uint32_t>(0);
    const uint32_t start = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    const auto so = TensorAccessor(ao, addr);
    constexpr uint32_t cbo = tt::CBIndex::c_16;
    const uint32_t ts = get_tile_size(cbo);
    uint32_t idx = start;
    for (uint32_t i = 0; i < nt; i += BLK) {
        const uint32_t n = (nt - i < BLK) ? (nt - i) : BLK;
        cb_wait_front(cbo, n);
        uint32_t po = get_read_ptr(cbo);
        for (uint32_t j = 0; j < n; ++j, idx += STRIDE) {
            noc_async_write_page(idx, so, po); po += ts;
        }
        noc_async_write_barrier();
        cb_pop_front(cbo, n);
    }
}
