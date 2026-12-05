// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RFD4 SwiGLU backward reader: streams cotangent d (c_0), linear half a (c_1), gate half g (c_2).
//   PACKED=1: reads d [..., H] and xg [..., 2*H] (splitting a/g on the fly).
//   PACKED=0: reads separate d [..., H], a [..., H], g [..., H].
#include "api/dataflow/dataflow_api.h"

#include "work_slice.hpp"

template <uint32_t GRAN, uint32_t PACKED, uint32_t KT>
inline void run_reader_bw() {
    constexpr uint32_t cb_d = 0;
    constexpr uint32_t cb_a = 1;
    constexpr uint32_t cb_g = 2;
    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_g = get_tile_size(cb_g);

    if constexpr (PACKED != 0) {
        constexpr auto d_args = TensorAccessorArgs<3>();
        constexpr auto xg_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
        const auto s_d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));
        const auto s_xg = TensorAccessor(xg_args, get_common_arg_val<uint32_t>(1));

        constexpr uint32_t G = xg_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        const uint32_t two_kt = 2 * KT;
        uint32_t page = s.first;
        uint32_t row = s.first / KT;
        uint32_t col = s.first - row * KT;
        uint32_t xg_row_base = row * two_kt;

        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_a, n);
            cb_reserve_back(cb_g, n);
            uint32_t wd = get_write_ptr(cb_d);
            uint32_t wa = get_write_ptr(cb_a);
            uint32_t wg = get_write_ptr(cb_g);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read_page(page + j, s_d, wd);
                noc_async_read_page(xg_row_base + col, s_xg, wa);
                noc_async_read_page(xg_row_base + KT + col, s_xg, wg);
                wd += tb_d;
                wa += tb_a;
                wg += tb_g;
                if (++col == KT) {
                    col = 0;
                    xg_row_base += two_kt;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_d, n);
            cb_push_back(cb_a, n);
            cb_push_back(cb_g, n);
            page += n;
        }
    } else {
        constexpr auto d_args = TensorAccessorArgs<3>();
        constexpr auto a_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
        constexpr auto g_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
        const auto s_d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));
        const auto s_a = TensorAccessor(a_args, get_common_arg_val<uint32_t>(1));
        const auto s_g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));

        constexpr uint32_t G = g_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        uint32_t page = s.first;
        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_reserve_back(cb_d, n);
            cb_reserve_back(cb_a, n);
            cb_reserve_back(cb_g, n);
            uint32_t wd = get_write_ptr(cb_d);
            uint32_t wa = get_write_ptr(cb_a);
            uint32_t wg = get_write_ptr(cb_g);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read_page(page + j, s_d, wd);
                noc_async_read_page(page + j, s_a, wa);
                noc_async_read_page(page + j, s_g, wg);
                wd += tb_d;
                wa += tb_a;
                wg += tb_g;
            }
            noc_async_read_barrier();
            cb_push_back(cb_d, n);
            cb_push_back(cb_a, n);
            cb_push_back(cb_g, n);
            page += n;
        }
    }
}

void kernel_main() {
    run_reader_bw<get_compile_time_arg_val(0), get_compile_time_arg_val(1), get_compile_time_arg_val(2)>();
}
