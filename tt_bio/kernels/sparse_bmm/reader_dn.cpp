// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-NoC sparse_bmm reader (NOC0): streams W and the first NB_LO columns of X.
#include "api/dataflow/dataflow_api.h"

#include "../rfd4_swiglu/work_slice.hpp"

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NB = get_compile_time_arg_val(3);
    constexpr uint32_t W_B = get_compile_time_arg_val(4);
    constexpr uint32_t NB_LO = NB / 2;
    constexpr uint32_t NB_COUNT = NT / NB;
    constexpr uint32_t K_CHUNK = get_compile_time_arg_val(5);

    constexpr auto w_args = TensorAccessorArgs<6>();
    constexpr auto x_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto st_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr uint32_t G = st_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    constexpr uint32_t COMPACT_W = get_compile_time_arg_val(G + 8);

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t st_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t k_span = get_common_arg_val<uint32_t>(3);

    const auto s_w = TensorAccessor(w_args, w_addr);
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_st = TensorAccessor(st_args, st_addr);
    const auto slice = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

    constexpr uint32_t cb_w = 0;
    constexpr uint32_t cb_x0 = 1;
    constexpr uint32_t cb_st = 3;
    const uint32_t tb = get_tile_size(cb_w);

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
        const uint32_t w_base = COMPACT_W ? (bm_w * k_span) : (bm_w * KT + k0);
        const uint32_t x_base = (b * KT + k0) * NT + n_blk * NB;

        for (uint32_t k = 0; k < k_span; k += K_CHUNK) {
            cb_reserve_back(cb_w, K_CHUNK);
            cb_reserve_back(cb_x0, K_CHUNK * NB_LO);
            uint32_t pw = get_write_ptr(cb_w);
            uint32_t px = get_write_ptr(cb_x0);
            for (uint32_t c = 0; c < K_CHUNK; ++c, pw += tb) {
                noc_async_read_page(w_base + k + c, s_w, pw);
                const uint32_t x_row = x_base + (k + c) * NT;
                for (uint32_t j = 0; j < NB_LO; ++j, px += tb) {
                    noc_async_read_page(x_row + j, s_x, px);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, K_CHUNK);
            cb_push_back(cb_x0, K_CHUNK * NB_LO);
        }

        if (++n_blk == NB_COUNT) {
            n_blk = 0;
            ++bm;
            if (++m == MT) {
                m = 0;
                ++b;
            }
        }
    }
}
