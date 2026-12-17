// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 z-gate reader (Blackhole, weights resident):
// Fills c_10 (all 1024 bf16 entries = 1/K for matmul row-mean) and c_11 (eps), reads resident
// Wp + Wg into c_1 and folded biases bp + bg into c_4, then per block of Mb row tiles reads
// z (c_7, DRAM) first (plus optional T1 row-stats c_14/c_12 when T2Z_EXT_RSTD > 0), then x (c_0, L1/DRAM).
//
// T2Z_EXT_RSTD:
//   0: self-contained (compute runs LN_in(z) itself)
//   1: read ROW_MAJOR fp32 rstd_z (128 B / row-tile = 32 floats) -> column 0 of c_14 (Mb fp32 tiles)
//   2: read ROW_MAJOR fp32 [mean_z | rstd_z] (256 B / row-tile = 64 floats) -> col 0 of c_12 and c_14
#include "api/dataflow/dataflow_api.h"

#ifndef T2Z_EXT_RSTD
#define T2Z_EXT_RSTD 0
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Mb = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t EPS = get_compile_time_arg_val(4);
    constexpr bool NOREAD = (get_compile_time_arg_val(5) & 64) != 0;
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto z_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wp_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    constexpr auto bp_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto bg_args = TensorAccessorArgs<bp_args.next_compile_time_args_offset()>();
#if T2Z_EXT_RSTD > 0
    constexpr auto st_args = TensorAccessorArgs<bg_args.next_compile_time_args_offset()>();
    const auto st = TensorAccessor(st_args, get_common_arg_val<uint32_t>(6));
#endif

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto z = TensorAccessor(z_args, get_common_arg_val<uint32_t>(1));
    const auto wp = TensorAccessor(wp_args, get_common_arg_val<uint32_t>(2));
    const auto wg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(3));
    const auto bp = TensorAccessor(bp_args, get_common_arg_val<uint32_t>(4));
    const auto bg = TensorAccessor(bg_args, get_common_arg_val<uint32_t>(5));

    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_w = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_z = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;
#if T2Z_EXT_RSTD > 0
    constexpr uint32_t cb_rz = tt::CBIndex::c_18;
    constexpr uint32_t cb_st_stg = tt::CBIndex::c_19;
#endif
#if T2Z_EXT_RSTD == 2
    constexpr uint32_t cb_mz = tt::CBIndex::c_20;
#endif

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tz = get_tile_size(cb_z);
    const uint32_t tw = get_tile_size(cb_w);
    const uint32_t tb = get_tile_size(cb_bias);

    {
        cb_reserve_back(cb_scaler, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) p[i] = SCALER;
        cb_push_back(cb_scaler, 1);
    }
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }

    cb_reserve_back(cb_w, 2 * Kt * Nt);
    cb_reserve_back(cb_bias, 2 * Nt);
    uint32_t ww = get_write_ptr(cb_w);
    for (uint32_t t = 0; t < Kt * Nt; ++t, ww += tw) noc_async_read_page(t, wp, ww);
    for (uint32_t t = 0; t < Kt * Nt; ++t, ww += tw) noc_async_read_page(t, wg, ww);
    uint32_t wb = get_write_ptr(cb_bias);
    for (uint32_t t = 0; t < Nt; ++t, wb += tb) noc_async_read_page(t, bp, wb);
    for (uint32_t t = 0; t < Nt; ++t, wb += tb) noc_async_read_page(t, bg, wb);
    noc_async_read_barrier();
    cb_push_back(cb_w, 2 * Kt * Nt);
    cb_push_back(cb_bias, 2 * Nt);

    constexpr uint32_t MN = Mb * Nt;
    constexpr uint32_t MK = Mb * Kt;
#if T2Z_EXT_RSTD > 0
    constexpr uint32_t ST_PAGE = (T2Z_EXT_RSTD == 2) ? 256 : 128;
    const uint32_t stg_base = get_write_ptr(cb_st_stg);
#endif
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = m0 + b * Mb;

        cb_reserve_back(cb_z, MN);
        uint32_t wz = get_write_ptr(cb_z);
        for (uint32_t t = 0; t < (NOREAD ? 0 : MN); ++t, wz += tz) {
            noc_async_read_page(m * Nt + t, z, wz);
#if defined(T2Z_ZPACE) && T2Z_ZPACE > 0
            if (((t + 1) % T2Z_ZPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
        }
#if T2Z_EXT_RSTD > 0
        if constexpr (!NOREAD) {
            for (uint32_t r = 0; r < Mb; ++r) noc_async_read_page(m + r, st, stg_base + r * ST_PAGE);
        }
#endif
        noc_async_read_barrier();
        cb_push_back(cb_z, MN);
#if T2Z_EXT_RSTD > 0
        cb_reserve_back(cb_rz, Mb);
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg_base);
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rz));
#if T2Z_EXT_RSTD == 2
        cb_reserve_back(cb_mz, Mb);
        volatile tt_l1_ptr uint32_t* mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mz));
        for (uint32_t r = 0; r < Mb; ++r, src += 64, mt += 1024, rt += 1024) {
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t o = i < 16 ? i * 16 : 512 + (i - 16) * 16;
                mt[o] = src[i];
                rt[o] = src[32 + i];
            }
        }
        cb_push_back(cb_mz, Mb);
#else
        for (uint32_t r = 0; r < Mb; ++r, src += 32, rt += 1024) {
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t o = i < 16 ? i * 16 : 512 + (i - 16) * 16;
                rt[o] = src[i];
            }
        }
#endif
        cb_push_back(cb_rz, Mb);
#endif

        cb_reserve_back(cb_x, MK);
        uint32_t wx = get_write_ptr(cb_x);
        for (uint32_t t = 0; t < (NOREAD ? 0 : MK); ++t, wx += tx) {
            noc_async_read_page(m * Kt + t, x, wx);
#if defined(T2Z_XPACE) && T2Z_XPACE > 0
            if (((t + 1) % T2Z_XPACE) == 0 && (t + 1) < MK) noc_async_read_barrier();
#endif
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, MK);
    }
}
