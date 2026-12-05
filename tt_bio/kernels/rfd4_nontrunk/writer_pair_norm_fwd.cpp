// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN forward writer
// (tt_bio/rfd4/nontrunk_fused.py): writes bank-staggered tiles back to canonical DRAM pages.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t z_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto z_args = TensorAccessorArgs<1>();
    const auto sz = TensorAccessor(z_args, z_addr);
    const uint32_t tb = get_tile_size(cb_out);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_wait_front(cb_out, Wt);
        uint32_t rd = get_read_ptr(cb_out);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k, rd += tb) {
            noc_async_write_page(page + j, sz, rd);
            if (++j == Wt) {
                j = 0;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Wt);
    }
    noc_async_write_barrier();
}
