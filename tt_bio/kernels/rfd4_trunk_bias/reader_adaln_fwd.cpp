// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed forward reader:
//   y = (rms_norm(x, eps) * sigmoid(gb[..., :C] + gamma_b) + gb[..., C:]) * (MASKED ? col0(mask) : 1)
// Loads gamma_b [C] (KT tiles) ONCE + fills cb_one (1 bf16 tile of 1.0f).
// Per tile-row r: loads x[r, 0..KT-1], gb_g[r, 0..KT-1], gb_b[r, KT..2*KT-1], and optional mask[r].
// Common args: [x_addr, gb_addr, gbias_addr, (m_addr if MASKED)].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto gb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gbias_args = TensorAccessorArgs<gb_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sgb = TensorAccessor(gb_args, get_common_arg_val<uint32_t>(1));
    const auto sgbias = TensorAccessor(gbias_args, get_common_arg_val<uint32_t>(2));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<gbias_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_b = 2;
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

    // 2. Stream each tile-row r.
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = row0 + i;
        const uint32_t x_base = r * KT;
        const uint32_t g_base = r * (2 * KT);
        const uint32_t b_base = g_base + KT;

        cb_reserve_back(cb_x, KT);
        cb_reserve_back(cb_g, KT);
        cb_reserve_back(cb_b, KT);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wb = get_write_ptr(cb_b);
#if MASKED
        cb_reserve_back(cb_m, 1);
        noc_async_read_page(r, sm, get_write_ptr(cb_m));
#endif
        for (uint32_t c = 0; c < KT; ++c, wx += bs, wg += bs, wb += bs) {
            noc_async_read_page(x_base + c, sx, wx);
            noc_async_read_page(g_base + c, sgb, wg);
            noc_async_read_page(b_base + c, sgb, wb);
        }
        noc_async_read_barrier();
#if MASKED
        cb_push_back(cb_m, 1);
#endif
        cb_push_back(cb_x, KT);
        cb_push_back(cb_g, KT);
        cb_push_back(cb_b, KT);
    }
}
