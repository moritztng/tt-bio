// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm forward writer:
// Writes bank-staggered pages of z_out (cb_out=16) and, when !OPM_BF16, zb (cb_lo=17),
// pipelining CB releases via noc_async_writes_flushed() with one final barrier.
#ifndef OPM_BF16
#define OPM_BF16 0
#endif

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
#if !OPM_BF16
    constexpr auto l_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sl = TensorAccessor(l_args, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_lo = 17;
    const uint32_t ls = get_tile_size(cb_lo);
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t ROW_TILES = NT * KT;
    const uint32_t os = get_tile_size(cb_out);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t base = (row0 + r) * ROW_TILES;
        uint32_t t = bank_shift;
        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
            cb_wait_front(cb_out, GRAN);
            uint32_t ro = get_read_ptr(cb_out);
#if !OPM_BF16
            cb_wait_front(cb_lo, GRAN);
            uint32_t rl = get_read_ptr(cb_lo);
#endif
            for (uint32_t k = 0; k < GRAN; ++k, ro += os) {
                const uint32_t page = base + t;
                noc_async_write_page(page, so, ro);
#if !OPM_BF16
                noc_async_write_page(page, sl, rl);
                rl += ls;
#endif
                if (++t == ROW_TILES) {
                    t = 0;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, GRAN);
#if !OPM_BF16
            cb_pop_front(cb_lo, GRAN);
#endif
        }
    }
    noc_async_write_barrier();
}
