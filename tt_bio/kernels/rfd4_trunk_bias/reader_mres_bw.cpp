// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// masked_residual_dual backward reader:
//   d  = gy + glo          (when DUAL_IN=1; else d = gy)
//   dx = d                 (written when WRITE_DX=1)
//   du = rne_bf16(d * col0(mask))
// Common args: [gy_addr, m_addr, (glo_addr when DUAL_IN=1)].
// Per-core args: [row0, nrows].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t GRAN = get_compile_time_arg_val(1);
    constexpr auto gy_args = TensorAccessorArgs<2>();
    constexpr auto m_args = TensorAccessorArgs<gy_args.next_compile_time_args_offset()>();
    const auto sgy = TensorAccessor(gy_args, get_common_arg_val<uint32_t>(0));
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(1));
#if DUAL_IN
    constexpr auto glo_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    const auto sglo = TensorAccessor(glo_args, get_common_arg_val<uint32_t>(2));
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_gy = 0;
    constexpr uint32_t cb_glo = 1;
    constexpr uint32_t cb_m = 2;
    constexpr uint32_t cb_ones = 3;

#if NEED_ONES
    {
        cb_reserve_back(cb_ones, 1);
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;  // 1.0f in bf16 x 2
        }
        cb_push_back(cb_ones, 1);
    }
#endif

    const uint32_t gys = get_tile_size(cb_gy);
#if DUAL_IN
    const uint32_t glos = get_tile_size(cb_glo);
#endif

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row = row0 + r;
        cb_reserve_back(cb_m, 1);
        noc_async_read_page(row, sm, get_write_ptr(cb_m));

        const uint32_t base = row * WT;
        for (uint32_t c = 0; c < WT; c += GRAN) {
            cb_reserve_back(cb_gy, GRAN);
            uint32_t wgy = get_write_ptr(cb_gy);
#if DUAL_IN
            cb_reserve_back(cb_glo, GRAN);
            uint32_t wglo = get_write_ptr(cb_glo);
#endif
            for (uint32_t k = 0; k < GRAN; ++k, wgy += gys) {
                const uint32_t p = base + c + k;
                noc_async_read_page(p, sgy, wgy);
#if DUAL_IN
                noc_async_read_page(p, sglo, wglo);
                wglo += glos;
#endif
            }
            noc_async_read_barrier();
            if (c == 0) {
                cb_push_back(cb_m, 1);
            }
            cb_push_back(cb_gy, GRAN);
#if DUAL_IN
            cb_push_back(cb_glo, GRAN);
#endif
        }
    }
}
