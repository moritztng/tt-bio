// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_bmm writer: writes NB output tiles per work unit (bm, n_blk * NB) to Out[B,Mt,Nt].
#include "api/dataflow/dataflow_api.h"

#include "../rfd4_swiglu/work_slice.hpp"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t NB = get_compile_time_arg_val(1);
    constexpr uint32_t NB_COUNT = NT / NB;

    constexpr auto o_args = TensorAccessorArgs<2>();
    constexpr uint32_t G = o_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);

    const auto s_o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto slice = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

    constexpr uint32_t cb_o = 16;
    const uint32_t tb = get_tile_size(cb_o);

    uint32_t bm = slice.first / NB_COUNT;
    uint32_t n_blk = slice.first - bm * NB_COUNT;

    for (uint32_t u = 0; u < slice.num; ++u) {
        cb_wait_front(cb_o, NB);
        uint32_t rp = get_read_ptr(cb_o);
        const uint32_t out_base = bm * NT + n_blk * NB;
        for (uint32_t j = 0; j < NB; ++j, rp += tb) {
            noc_async_write_page(out_base + j, s_o, rp);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_o, NB);

        if (++n_blk == NB_COUNT) {
            n_blk = 0;
            ++bm;
        }
    }
    noc_async_write_barrier();
}
