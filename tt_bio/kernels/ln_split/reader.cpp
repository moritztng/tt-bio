// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ln_split reader (tt_bio/ln_split.py): the 1/K reduce scaler into c_10 and an fp32 eps tile into c_11, then this
// core's column group of gamma / beta (KC tiles from tile k0) into c_8 / c_9 and of its one row tile r of x
// (pages r * KT + k0 ..) into c_7. gamma / beta tile t is page (r % RH) * S + off + k0 + t: a vector has RH 1, S 0,
// off 0 (row 0 carries it); an AdaLN scale / shift is a column window at tile `off` of a tensor S tiles wide whose
// RH row tiles every sample of x reads (`adaln`), off also carrying a stacked step's row block.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KC = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);   // packed bf16 pair, 1/K
    constexpr uint32_t EPS = get_compile_time_arg_val(3);      // fp32 bits
    constexpr uint32_t HAS_W = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_B = get_compile_time_arg_val(5);
    constexpr uint32_t S_W = get_compile_time_arg_val(6), RH_W = get_compile_time_arg_val(7);
    constexpr uint32_t S_B = get_compile_time_arg_val(8), RH_B = get_compile_time_arg_val(9);
    constexpr auto x_args = TensorAccessorArgs<10>();
    constexpr auto gm_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t x_cb = tt::CBIndex::c_7, gamma_cb = tt::CBIndex::c_8, beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10, eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(x_cb);

    if constexpr (KT == KC) {
        // G == 1: single core owns full row tile(s) [r0, r0 + nr).
        const uint32_t r0 = get_arg_val<uint32_t>(0);
        const uint32_t nr = get_arg_val<uint32_t>(1);
        if (nr == 0) return;
        generate_reduce_scaler(scaler_cb, SCALER);
        {
            cb_reserve_back(eps_cb, 1);
            uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(eps_cb));
            for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
            cb_push_back(eps_cb, 1);
        }
        const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(1));
        const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(2));
        const uint32_t off_w = get_common_arg_val<uint32_t>(3);
        const uint32_t off_b = get_common_arg_val<uint32_t>(4);
        for (uint32_t r = r0; r < r0 + nr; ++r) {
            cb_reserve_back(x_cb, KC);
            uint32_t w = get_write_ptr(x_cb);
            for (uint32_t t = 0; t < KC; ++t, w += tb) noc_async_read_page(r * KT + t, x, w);
            noc_async_read_barrier();
            cb_push_back(x_cb, KC);
            if constexpr (HAS_W) {
                cb_reserve_back(gamma_cb, KC);
                w = get_write_ptr(gamma_cb);
                const uint32_t gtb = get_tile_size(gamma_cb);
                const uint32_t p0 = (r % RH_W) * S_W + off_w;
                for (uint32_t t = 0; t < KC; ++t, w += gtb) noc_async_read_page(p0 + t, gm, w);
            }
            if constexpr (HAS_B) {
                cb_reserve_back(beta_cb, KC);
                w = get_write_ptr(beta_cb);
                const uint32_t btb = get_tile_size(beta_cb);
                const uint32_t p0 = (r % RH_B) * S_B + off_b;
                for (uint32_t t = 0; t < KC; ++t, w += btb) noc_async_read_page(p0 + t, bt, w);
            }
            noc_async_read_barrier();
            if constexpr (HAS_W) cb_push_back(gamma_cb, KC);
            if constexpr (HAS_B) cb_push_back(beta_cb, KC);
        }
        return;
    }

    const uint32_t r = get_arg_val<uint32_t>(0);
    const uint32_t k0 = get_arg_val<uint32_t>(1);

    cb_reserve_back(x_cb, KC);
    uint32_t w = get_write_ptr(x_cb);
    for (uint32_t t = 0; t < KC; ++t, w += tb) noc_async_read_page(r * KT + k0 + t, x, w);
    generate_reduce_scaler(scaler_cb, SCALER);
#if !defined(LN_FAST) || !LN_FAST
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
#endif
    noc_async_read_barrier();
    cb_push_back(x_cb, KC);
    if constexpr (HAS_W) {
        const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(1));
        cb_reserve_back(gamma_cb, KC);
        w = get_write_ptr(gamma_cb);
        const uint32_t gtb = get_tile_size(gamma_cb);
        const uint32_t p0 = (r % RH_W) * S_W + get_common_arg_val<uint32_t>(3) + k0;
        for (uint32_t t = 0; t < KC; ++t, w += gtb) noc_async_read_page(p0 + t, gm, w);
    }
    if constexpr (HAS_B) {
        const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(2));
        cb_reserve_back(beta_cb, KC);
        w = get_write_ptr(beta_cb);
        const uint32_t btb = get_tile_size(beta_cb);
        const uint32_t p0 = (r % RH_B) * S_B + get_common_arg_val<uint32_t>(4) + k0;
        for (uint32_t t = 0; t < KC; ++t, w += btb) noc_async_read_page(p0 + t, bt, w);
    }
#if defined(LN_FAST) && LN_FAST
    {
        cb_reserve_back(eps_cb, 1);
        uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
#endif
    noc_async_read_barrier();
    if constexpr (HAS_W) cb_push_back(gamma_cb, KC);
    if constexpr (HAS_B) cb_push_back(beta_cb, KC);
}
