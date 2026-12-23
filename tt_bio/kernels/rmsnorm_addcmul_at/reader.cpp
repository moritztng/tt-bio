// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused rms_norm + addcmul_at reader.
// Each core handles whole rows of WT tiles: loads the full WT-tile row of `a` into CB_A (resident),
// then streams matching WT-tile windows of `x` (shift) and `z` (scale/gate) in GRAN chunks.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t x_off = get_common_arg_val<uint32_t>(2);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t z_off = get_common_arg_val<uint32_t>(4);
    const uint32_t scaler_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t WT = get_compile_time_arg_val(1);
    constexpr uint32_t AS = get_compile_time_arg_val(2);
    constexpr uint32_t XS = get_compile_time_arg_val(3);
    constexpr uint32_t ZS = get_compile_time_arg_val(4);
    constexpr uint32_t AH = get_compile_time_arg_val(5);
    constexpr uint32_t XH = get_compile_time_arg_val(6);
    constexpr uint32_t ZH = get_compile_time_arg_val(7);

    constexpr auto a_args = TensorAccessorArgs<8>();
    constexpr auto x_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();

    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sz = TensorAccessor(z_args, z_addr);
    const auto ss = TensorAccessor(s_args, scaler_addr);

    constexpr uint32_t cb_a = 0, cb_scaler = 1, cb_x = 5, cb_z = 6;
    const uint32_t tile_a = get_tile_size(cb_a);
    const uint32_t tile_x = get_tile_size(cb_x);
    const uint32_t tile_z = get_tile_size(cb_z);

    cb_reserve_back(cb_scaler, 1);
    noc_async_read_page(0, ss, get_write_ptr(cb_scaler));
    noc_async_read_barrier();
    cb_push_back(cb_scaler, 1);

    for (uint32_t ri = 0; ri < num_rows; ++ri) {
        const uint32_t r = first_row + ri;
        cb_reserve_back(cb_a, WT);
        uint32_t wa = get_write_ptr(cb_a);
        const uint32_t a_base = r * AS;
        for (uint32_t c = 0; c < WT; ++c) {
            noc_async_read_page(a_base + c, sa, wa);
            wa += tile_a;
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, WT);

        const uint32_t rx = (XH == AH) ? r : r % XH;
        const uint32_t rz = (ZH == AH) ? r : r % ZH;
        const uint32_t x_base = rx * XS + x_off;
        const uint32_t z_base = rz * ZS + z_off;
        for (uint32_t c0 = 0; c0 < WT; c0 += GRAN) {
            const uint32_t n = (WT - c0 < GRAN) ? (WT - c0) : GRAN;
            cb_reserve_back(cb_x, n);
            cb_reserve_back(cb_z, n);
            uint32_t wx = get_write_ptr(cb_x);
            uint32_t wz = get_write_ptr(cb_z);
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read_page(x_base + c0 + j, sx, wx);
                noc_async_read_page(z_base + c0 + j, sz, wz);
                wx += tile_x;
                wz += tile_z;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, n);
            cb_push_back(cb_z, n);
        }
    }
}
