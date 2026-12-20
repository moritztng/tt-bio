// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);
    constexpr uint32_t EPS = get_compile_time_arg_val(2);
    constexpr uint32_t COND_ROWS = get_compile_time_arg_val(3);

    constexpr auto a_args = TensorAccessorArgs<4>();
    constexpr auto sc_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto sh_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();
#if defined(DUAL_ADALN) && DUAL_ADALN
    constexpr auto sck_args = TensorAccessorArgs<sh_args.next_compile_time_args_offset()>();
    constexpr auto shk_args = TensorAccessorArgs<sck_args.next_compile_time_args_offset()>();
#endif

    const auto aa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto asc = TensorAccessor(sc_args, get_common_arg_val<uint32_t>(1));
    const auto ash = TensorAccessor(sh_args, get_common_arg_val<uint32_t>(2));
#if defined(DUAL_ADALN) && DUAL_ADALN
    const auto asck = TensorAccessor(sck_args, get_common_arg_val<uint32_t>(3));
    const auto ashk = TensorAccessor(shk_args, get_common_arg_val<uint32_t>(4));
#endif

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    if (nr == 0) return;

    constexpr uint32_t cb_x = tt::CBIndex::c_2;
    constexpr uint32_t cb_sc = tt::CBIndex::c_3;
    constexpr uint32_t cb_sh = tt::CBIndex::c_4;
#if defined(DUAL_ADALN) && DUAL_ADALN
    constexpr uint32_t cb_sck = tt::CBIndex::c_5;
    constexpr uint32_t cb_shk = tt::CBIndex::c_6;
#endif
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;
    constexpr uint32_t TB = 2048;

    // Push scaler, eps, and row 0 immediately so Compute runs AdaLN while Writer loads+mcasts weights on NOC 1.
    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        uint32_t* p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t rc = (COND_ROWS > 0) ? (r % COND_ROWS) : r;
        cb_reserve_back(cb_x, KT);
        cb_reserve_back(cb_sc, KT);
        cb_reserve_back(cb_sh, KT);
#if defined(DUAL_ADALN) && DUAL_ADALN
        cb_reserve_back(cb_sck, KT);
        cb_reserve_back(cb_shk, KT);
        uint32_t psck = get_write_ptr(cb_sck);
        uint32_t pshk = get_write_ptr(cb_shk);
#endif
        uint32_t px = get_write_ptr(cb_x);
        uint32_t psc = get_write_ptr(cb_sc);
        uint32_t psh = get_write_ptr(cb_sh);
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(r * KT + t, aa, px + t * TB);
            noc_async_read_page(rc * KT + t, asc, psc + t * TB);
            noc_async_read_page(rc * KT + t, ash, psh + t * TB);
#if defined(DUAL_ADALN) && DUAL_ADALN
            noc_async_read_page(rc * KT + t, asck, psck + t * TB);
            noc_async_read_page(rc * KT + t, ashk, pshk + t * TB);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
        cb_push_back(cb_sc, KT);
        cb_push_back(cb_sh, KT);
#if defined(DUAL_ADALN) && DUAL_ADALN
        cb_push_back(cb_sck, KT);
        cb_push_back(cb_shk, KT);
#endif
    }
}
