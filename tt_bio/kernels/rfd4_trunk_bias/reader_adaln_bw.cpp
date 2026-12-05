// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed backward reader:
//   Inputs: dy [B, N, C], x [B, N, C], gb [B, N, 2*C], gamma_b [C], optional mask [B, N, 1].
//   Note: only the first half of gb (g = gb[..., :C]) is needed for backward!
// Common args: [dy_addr, x_addr, gb_addr, gbias_addr, (m_addr if MASKED)].
// Per-core args: [row0, nrows, ...].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto dy_args = TensorAccessorArgs<1>();
    constexpr auto x_args = TensorAccessorArgs<dy_args.next_compile_time_args_offset()>();
    constexpr auto gb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gbias_args = TensorAccessorArgs<gb_args.next_compile_time_args_offset()>();
    const auto sdy = TensorAccessor(dy_args, get_common_arg_val<uint32_t>(0));
    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(1));
    const auto sgb = TensorAccessor(gb_args, get_common_arg_val<uint32_t>(2));
    const auto sgbias = TensorAccessor(gbias_args, get_common_arg_val<uint32_t>(3));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<gbias_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(4));
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_dy = 0;
    constexpr uint32_t cb_x = 1;
    constexpr uint32_t cb_g = 2;
    constexpr uint32_t cb_gbias = 3;
    constexpr uint32_t cb_one = 4;
    constexpr uint32_t cb_m = 5;

    const uint32_t bs = get_tile_size(cb_x);

    // 1. Load gamma_b (KT tiles) ONCE + fill cb_one.
    cb_reserve_back(cb_gbias, KT);
    uint32_t wgb = get_write_ptr(cb_gbias);
    for (uint32_t c = 0; c < KT; ++c, wgb += bs) {
        noc_async_read_page(c, sgbias, wgb);
    }
    cb_reserve_back(cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_gbias, KT);
    cb_push_back(cb_one, 1);

    // 2. Stream tile-rows r = row0 .. row0 + nrows - 1.
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = row0 + i;
        const uint32_t x_base = r * KT;
        const uint32_t g_base = r * (2 * KT);

        cb_reserve_back(cb_dy, KT);
        cb_reserve_back(cb_x, KT);
        cb_reserve_back(cb_g, KT);
        uint32_t wdy = get_write_ptr(cb_dy);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wg = get_write_ptr(cb_g);
#if MASKED
        cb_reserve_back(cb_m, 1);
        noc_async_read_page(r, sm, get_write_ptr(cb_m));
#endif
        for (uint32_t c = 0; c < KT; ++c, wdy += bs, wx += bs, wg += bs) {
            noc_async_read_page(x_base + c, sdy, wdy);
            noc_async_read_page(x_base + c, sx, wx);
            noc_async_read_page(g_base + c, sgb, wg);
        }
        noc_async_read_barrier();
#if MASKED
        cb_push_back(cb_m, 1);
#endif
        cb_push_back(cb_dy, KT);
        cb_push_back(cb_x, KT);
        cb_push_back(cb_g, KT);
    }
}
