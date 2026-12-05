// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RFD4 SwiGLU backward writer: drains c_16 (da) and c_17 (dg).
//   PACKED=1: writes concatenated dxg [..., 2*H] = [da | dg] directly for a single W12 dX/dW matmul.
//   PACKED=0: writes separate da [..., H] and dg [..., H].
#include "api/dataflow/dataflow_api.h"

#include "work_slice.hpp"

template <uint32_t GRAN, uint32_t PACKED, uint32_t KT>
inline void run_writer_bw() {
    constexpr uint32_t cb_da = 16;
    constexpr uint32_t cb_dg = 17;
    const uint32_t tb_da = get_tile_size(cb_da);
    const uint32_t tb_dg = get_tile_size(cb_dg);

    if constexpr (PACKED != 0) {
        constexpr auto dxg_args = TensorAccessorArgs<3>();
        const auto s_dxg = TensorAccessor(dxg_args, get_common_arg_val<uint32_t>(0));

        constexpr uint32_t G = dxg_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        const uint32_t two_kt = 2 * KT;
        uint32_t row = s.first / KT;
        uint32_t col = s.first - row * KT;
        uint32_t dxg_row_base = row * two_kt;

        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_wait_front(cb_da, n);
            cb_wait_front(cb_dg, n);
            uint32_t r_da = get_read_ptr(cb_da);
            uint32_t r_dg = get_read_ptr(cb_dg);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write_page(dxg_row_base + col, s_dxg, r_da);
                noc_async_write_page(dxg_row_base + KT + col, s_dxg, r_dg);
                r_da += tb_da;
                r_dg += tb_dg;
                if (++col == KT) {
                    col = 0;
                    dxg_row_base += two_kt;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_da, n);
            cb_pop_front(cb_dg, n);
        }
    } else {
        constexpr auto da_args = TensorAccessorArgs<3>();
        constexpr auto dg_args = TensorAccessorArgs<da_args.next_compile_time_args_offset()>();
        const auto s_da = TensorAccessor(da_args, get_common_arg_val<uint32_t>(0));
        const auto s_dg = TensorAccessor(dg_args, get_common_arg_val<uint32_t>(1));

        constexpr uint32_t G = dg_args.next_compile_time_args_offset();
        constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
        const auto s = rfd4_swiglu::load_work_slice<G, COMPACT>(0, 1);

        uint32_t page = s.first;
        for (uint32_t i = 0; i < s.num; i += GRAN) {
            const uint32_t n = (s.num - i < GRAN) ? (s.num - i) : GRAN;
            cb_wait_front(cb_da, n);
            cb_wait_front(cb_dg, n);
            uint32_t r_da = get_read_ptr(cb_da);
            uint32_t r_dg = get_read_ptr(cb_dg);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_write_page(page + j, s_da, r_da);
                noc_async_write_page(page + j, s_dg, r_dg);
                r_da += tb_da;
                r_dg += tb_dg;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_da, n);
            cb_pop_front(cb_dg, n);
            page += n;
        }
    }
    noc_async_write_barrier();
}

void kernel_main() {
    run_writer_bw<get_compile_time_arg_val(0), get_compile_time_arg_val(1), get_compile_time_arg_val(2)>();
}
