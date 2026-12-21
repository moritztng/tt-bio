// SPDX-License-Identifier: Apache-2.0
// TRISC: out[c] = z0[c] + e[c] + li_bcast_row[c] + lj[c] in bf16 (fp32 DST accum).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    constexpr uint32_t N       = get_compile_time_arg_val(0);
    constexpr uint32_t NT_J    = get_compile_time_arg_val(1);
    constexpr uint32_t NT_C    = get_compile_time_arg_val(2); // 4
    constexpr uint32_t N_CORES = get_compile_time_arg_val(3);
    const uint32_t cid = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_z0  = tt::CBIndex::c_0;
    constexpr uint32_t cb_li  = tt::CBIndex::c_1;
    constexpr uint32_t cb_lj  = tt::CBIndex::c_2;
    constexpr uint32_t cb_e   = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;

    const uint32_t n_groups = N * NT_J;
    const uint32_t g_base = n_groups / N_CORES;
    const uint32_t g_rem  = n_groups % N_CORES;
    const uint32_t my_g   = g_base + (cid < g_rem ? 1 : 0);

    binary_op_init_common(cb_z0, cb_e, cb_out);

    for (uint32_t gi = 0; gi < my_g; ++gi) {
        cb_wait_front(cb_z0, NT_C);
        cb_wait_front(cb_li, NT_C);
        cb_wait_front(cb_lj, NT_C);
        cb_wait_front(cb_e, NT_C);
        cb_reserve_back(cb_out, NT_C);

        tile_regs_acquire();
        // Match original order: (z0 + li) + lj + e in DST 0..3.
        add_bcast_rows_init_short(cb_z0, cb_li);
        for (uint32_t c = 0; c < NT_C; ++c) {
            add_tiles_bcast_rows(cb_z0, cb_li, c, c, c);
        }
        // Accumulate lj and e directly into DST 0..3 via acc_to_dest=true.
        add_tiles_init(cb_lj, cb_e, true);
        for (uint32_t c = 0; c < NT_C; ++c) {
            add_tiles(cb_lj, cb_e, c, c, c);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < NT_C; ++c) {
            pack_tile(c, cb_out);
        }
        tile_regs_release();

        cb_push_back(cb_out, NT_C);
        cb_pop_front(cb_z0, NT_C);
        cb_pop_front(cb_li, NT_C);
        cb_pop_front(cb_lj, NT_C);
        cb_pop_front(cb_e, NT_C);
    }
}
