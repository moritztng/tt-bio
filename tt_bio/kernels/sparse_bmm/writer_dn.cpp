// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC sparse_bmm writer (NOC1): reads the upper NB_HI columns of X while compute runs, then writes Out.
#include "api/dataflow/dataflow_api.h"

#include "../rfd4_swiglu/work_slice.hpp"

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t W_B = get_compile_time_arg_val(4);
    constexpr uint32_t NB_LO = NB / 2;
    constexpr uint32_t NB_HI = NB - NB_LO;
    constexpr uint32_t NB_COUNT = NT / NB;
    constexpr uint32_t K_CHUNK = get_compile_time_arg_val(5);

    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto st_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<st_args.next_compile_time_args_offset()>();
    constexpr uint32_t G = o_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t st_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_span = get_common_arg_val<uint32_t>(3);

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_st = TensorAccessor(st_args, st_addr);
    const auto s_o = TensorAccessor(o_args, o_addr);
    const auto slice = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

    constexpr uint32_t cb_x1 = 2;
    constexpr uint32_t cb_st = 4;
    constexpr uint32_t cb_o = 16;
    const uint32_t tb = get_tile_size(cb_x1);

    cb_reserve_back(cb_st, 1);
    const uint32_t st_ptr = get_write_ptr(cb_st);
    noc_async_read_page(0, s_st, st_ptr);
    noc_async_read_barrier();
    const volatile uint32_t *starts = reinterpret_cast<const volatile uint32_t *>(st_ptr);

    uint32_t bm = slice.first / NB_COUNT;
    uint32_t n_blk = slice.first - bm * NB_COUNT;
    uint32_t b = bm / MT;
    uint32_t m = bm - b * MT;

    for (uint32_t u = 0; u < slice.num; ++u) {
        const uint32_t bm_w = (W_B == 1) ? m : bm;
        const uint32_t k0 = starts[bm_w];
        const uint32_t x_base = (b * KT + k0) * NT + n_blk * NB + NB_LO;

        for (uint32_t k = 0; k < k_span; k += K_CHUNK) {
            cb_reserve_back(cb_x1, K_CHUNK * NB_HI);
            uint32_t px = get_write_ptr(cb_x1);
            for (uint32_t c = 0; c < K_CHUNK; ++c) {
                const uint32_t x_row = x_base + (k + c) * NT;
                for (uint32_t j = 0; j < NB_HI; ++j, px += tb) {
                    noc_async_read_page(x_row + j, s_x, px);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x1, K_CHUNK * NB_HI);
        }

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
            if (++m == MT) {
                m = 0;
                ++b;
            }
        }
    }
    noc_async_write_barrier();
}
