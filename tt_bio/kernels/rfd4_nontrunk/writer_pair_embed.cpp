// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused RFD4 PairBuilder index-to-TILE_LAYOUT bf16 embedding packer writer
// (tt_bio/rfd4/nontrunk_fused.py).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_trs = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    if (num_trs == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto out_args = TensorAccessorArgs<1>();
    const auto sout = TensorAccessor(out_args, out_addr);
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t tr = 0; tr < num_trs; ++tr) {
        const uint32_t page = (first_tr + tr) * Wt;
        cb_wait_front(cb_out, Wt);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < Wt; ++j, rd += tb) {
            noc_async_write_page(page + j, sout, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Wt);
    }
    noc_async_write_barrier();
}
