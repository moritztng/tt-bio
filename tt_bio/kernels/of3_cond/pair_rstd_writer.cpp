// SPDX-License-Identifier: Apache-2.0
// RISCV_0: write rstd [1, N, N, 1] (padded [1, N, N, 32]) bf16 tiles to DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t N_ROWS  = get_compile_time_arg_val(0);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(1);
    constexpr auto o_args = TensorAccessorArgs<2>();

    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cid    = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_out = tt::CBIndex::c_3;
    const uint32_t ts = get_tile_size(cb_out);
    const auto o_acc = TensorAccessor(o_args, o_addr, ts);

    const uint32_t rows_base = N_ROWS / N_CORES;
    const uint32_t rows_rem  = N_ROWS % N_CORES;
    const uint32_t my_rows   = rows_base + (cid < rows_rem ? 1 : 0);
    const uint32_t row0      = cid * rows_base + (cid < rows_rem ? cid : rows_rem);

    for (uint32_t ri = 0; ri < my_rows; ++ri) {
        cb_wait_front(cb_out, 1);
        noc_async_write_tile(row0 + ri, o_acc, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    }
}
