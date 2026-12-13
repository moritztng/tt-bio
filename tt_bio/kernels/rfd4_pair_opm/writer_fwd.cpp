// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm forward writer:
// Writes bank-staggered pages of z_out (cb_out=16) and, when !OPM_BF16, zb (cb_lo=17)
// per (bi, chunk) work unit, pipelining CB releases via noc_async_writes_flushed().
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

    const uint32_t chunk0 = get_arg_val<uint32_t>(0);
    const uint32_t nchunks_core = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = 16;
    const uint32_t os = get_tile_size(cb_out);

    for (uint32_t s = 0; s < nchunks_core; ++s) {
        const uint32_t chunk_page_base = (chunk0 + s) * GRAN;
        cb_wait_front(cb_out, GRAN);
        uint32_t ro = get_read_ptr(cb_out);
#if !OPM_BF16
        cb_wait_front(cb_lo, GRAN);
        uint32_t rl = get_read_ptr(cb_lo);
#endif
        uint32_t lk = bank_shift;
        for (uint32_t k = 0; k < GRAN; ++k, ro += os) {
            const uint32_t page = chunk_page_base + lk;
            noc_async_write_page(page, so, ro);
#if !OPM_BF16
            noc_async_write_page(page, sl, rl);
            rl += ls;
#endif
            if (++lk == GRAN) {
                lk = 0;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, GRAN);
#if !OPM_BF16
        cb_pop_front(cb_lo, GRAN);
#endif
    }
    noc_async_write_barrier();
}
