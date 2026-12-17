// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dit_ew_f32 reader: reads 1, 2, or 3 interleaved TILE tensors across all cores in GRAN-tile chunks.
#include "api/dataflow/dataflow_api.h"

#include "../rfd4_swiglu/work_slice.hpp"

template <uint32_t GRAN, uint32_t N_IN>
inline void run_reader() {
    constexpr uint32_t cb_0 = 0;
    constexpr uint32_t cb_1 = 1;
    constexpr uint32_t cb_2 = 2;
    const uint32_t tb = get_tile_size(cb_0);

    if constexpr (N_IN == 1) {
        constexpr auto a_args = TensorAccessorArgs<2>();
        const auto s_a = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
        constexpr uint32_t G = a_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        uint32_t page = s.first;
        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_reserve_back(cb_0, n);
            uint32_t wa = get_write_ptr(cb_0);
            for (uint32_t j = 0; j < n; ++j, wa += tb) {
                noc_async_read_page(page + j, s_a, wa);
            }
            noc_async_read_barrier();
            cb_push_back(cb_0, n);
            page += n;
        }
    } else if constexpr (N_IN == 2) {
        constexpr auto a_args = TensorAccessorArgs<2>();
        constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto s_a = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
        const auto s_g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
        constexpr uint32_t G = g_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        uint32_t page = s.first;
        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_reserve_back(cb_0, n);
            cb_reserve_back(cb_1, n);
            uint32_t wa = get_write_ptr(cb_0);
            uint32_t wg = get_write_ptr(cb_1);
            for (uint32_t j = 0; j < n; ++j, wa += tb, wg += tb) {
                noc_async_read_page(page + j, s_a, wa);
                noc_async_read_page(page + j, s_g, wg);
            }
            noc_async_read_barrier();
            cb_push_back(cb_0, n);
            cb_push_back(cb_1, n);
            page += n;
        }
    } else {
        constexpr auto a_args = TensorAccessorArgs<2>();
        constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
        const auto s_a = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
        const auto s_b = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
        const auto s_g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
        constexpr uint32_t G = g_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        uint32_t page = s.first;
        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_reserve_back(cb_0, n);
            cb_reserve_back(cb_1, n);
            cb_reserve_back(cb_2, n);
            uint32_t wa = get_write_ptr(cb_0);
            uint32_t wb = get_write_ptr(cb_1);
            uint32_t wg = get_write_ptr(cb_2);
            for (uint32_t j = 0; j < n; ++j, wa += tb, wb += tb, wg += tb) {
                noc_async_read_page(page + j, s_a, wa);
                noc_async_read_page(page + j, s_b, wb);
                noc_async_read_page(page + j, s_g, wg);
            }
            noc_async_read_barrier();
            cb_push_back(cb_0, n);
            cb_push_back(cb_1, n);
            cb_push_back(cb_2, n);
            page += n;
        }
    }
}

void kernel_main() {
    run_reader<get_compile_time_arg_val(0), get_compile_time_arg_val(1)>();
}
