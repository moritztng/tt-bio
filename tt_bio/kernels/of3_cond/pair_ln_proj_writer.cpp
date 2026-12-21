// SPDX-License-Identifier: Apache-2.0
// RISCV_0: write fused LN+proj output [1, N1, N2, 128] (4 bf16 tiles/row) to DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t NT_O    = get_compile_time_arg_val(0); // 4
    constexpr uint32_t N_ROWS  = get_compile_time_arg_val(1);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(2);
    constexpr auto o_args = TensorAccessorArgs<3>();

    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t cid    = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_out = tt::CBIndex::c_6;
    const uint32_t ts = get_tile_size(cb_out);
    const auto o_acc = TensorAccessor(o_args, o_addr, ts);

    const uint32_t rows_base = N_ROWS / N_CORES;
    const uint32_t rows_rem  = N_ROWS % N_CORES;
    const uint32_t my_rows   = rows_base + (cid < rows_rem ? 1 : 0);
    const uint32_t row0      = cid * rows_base + (cid < rows_rem ? cid : rows_rem);

    for (uint32_t ri = 0; ri < my_rows; ++ri) {
        cb_wait_front(cb_out, NT_O);
        const uint32_t op = get_read_ptr(cb_out);
        const uint32_t base = (row0 + ri) * NT_O;
        for (uint32_t j = 0; j < NT_O; ++j) {
            noc_async_write_tile(base + j, o_acc, op + j * ts);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, NT_O);
    }
    noc_async_write_barrier();
}
