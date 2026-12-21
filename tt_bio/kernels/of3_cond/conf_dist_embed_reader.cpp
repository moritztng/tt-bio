// SPDX-License-Identifier: Apache-2.0
// RISCV_1: stream z0 [1, N, N, 128], li [1, N, 1, 128], lj [1, 1, N, 128]
// (4 tiles/group along C=128) across N_CORES cores.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t N       = get_compile_time_arg_val(0); // 512
    constexpr uint32_t NT_J    = get_compile_time_arg_val(1); // N/32 = 16
    constexpr uint32_t NT_C    = get_compile_time_arg_val(2); // 4
    constexpr uint32_t N_CORES = get_compile_time_arg_val(3);
    constexpr auto z0_args = TensorAccessorArgs<4>();
    constexpr auto li_args = TensorAccessorArgs<z0_args.next_compile_time_args_offset()>();
    constexpr auto lj_args = TensorAccessorArgs<li_args.next_compile_time_args_offset()>();

    const uint32_t z0_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t li_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t lj_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cid     = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_z0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_li = tt::CBIndex::c_1;
    constexpr uint32_t cb_lj = tt::CBIndex::c_2;

    const uint32_t ts = get_tile_size(cb_z0);
    const auto z0_acc = TensorAccessor(z0_args, z0_addr, ts);
    const auto li_acc = TensorAccessor(li_args, li_addr, ts);
    const auto lj_acc = TensorAccessor(lj_args, lj_addr, ts);

    const uint32_t n_groups = N * NT_J;
    const uint32_t g_base = n_groups / N_CORES;
    const uint32_t g_rem  = n_groups % N_CORES;
    const uint32_t my_g   = g_base + (cid < g_rem ? 1 : 0);
    const uint32_t g0     = cid * g_base + (cid < g_rem ? cid : g_rem);

    for (uint32_t gi = 0; gi < my_g; ++gi) {
        const uint32_t g = g0 + gi;
        const uint32_t i_row = g / NT_J;
        const uint32_t j_blk = g % NT_J;
        const uint32_t z_off = g * NT_C;
        const uint32_t li_off = i_row * NT_C;
        const uint32_t lj_off = j_blk * NT_C;

        cb_reserve_back(cb_z0, NT_C);
        cb_reserve_back(cb_li, NT_C);
        cb_reserve_back(cb_lj, NT_C);
        const uint32_t pz = get_write_ptr(cb_z0);
        const uint32_t pi = get_write_ptr(cb_li);
        const uint32_t pj = get_write_ptr(cb_lj);
        for (uint32_t c = 0; c < NT_C; ++c) {
            noc_async_read_tile(z_off + c, z0_acc, pz + c * ts);
            noc_async_read_tile(li_off + c, li_acc, pi + c * ts);
            noc_async_read_tile(lj_off + c, lj_acc, pj + c * ts);
        }
        noc_async_read_barrier();
        cb_push_back(cb_z0, NT_C);
        cb_push_back(cb_li, NT_C);
        cb_push_back(cb_lj, NT_C);
    }
}
