// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 reader, weights resident. Once: Wp into c_1, gamma / beta (Kt tiles each, row 0
// carries the [K] vector) into c_8 / c_9, the 1/K reduce scaler into c_10 and a full fp32 eps tile
// into c_11. Then per block of Mb row tiles, in the order compute consumes them: x_out rows (c_0),
// g_out rows (c_5), z rows (c_7). z of block b is read before the writer writes block b: the
// writer only gets block b after compute popped this read, and other blocks are other rows.
// T2_ZW (trimul_tail.T2_ZW): the writer reads z instead (writer.cpp), so x / g and z stream on two RISCs.
// GATE 1: the g accessor is xb (the trimul's input norm, Kt tiles per row tile) and goes to c_6; Wg
// follows Wp in c_1 (compute_ln.cpp computes g itself).
// T2_GIN (compute_ln.cpp): the g accessor is T1's ROW_MAJOR fp32 z row statistics [.., 64] (32 means, 32 rstd per row
// tile, one 256 B page), staged in c_31 and spread into column 0 of the mean (c_29) and rstd (c_30) tiles; the wg
// accessor is Wg_out, read after Wp into c_1, and two more accessors carry layer_norm_in's gamma / beta (c_27 / c_28).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"
#ifndef T2MCAST
#define T2MCAST 0
#endif
#ifndef T2STATS
#define T2STATS 0
#endif
#ifdef T2_GIN
constexpr bool GIN = true;
#else
constexpr bool GIN = false;
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Mb = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);   // packed bf16 pair
    constexpr uint32_t EPS = get_compile_time_arg_val(4);      // fp32 bits
    constexpr uint32_t GATE = get_compile_time_arg_val(5);
    // T2_ABL bit 64 (bench only): the per-block reads are skipped and the CBs pushed as they are. It was bit 16, which
    // compute_ln.cpp also reads as "no sigmoid", so one mask dropped both and neither could be priced alone.
    constexpr bool NOREAD = get_compile_time_arg_val(6) & 64;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto wp = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
    const auto z = TensorAccessor(z_args, get_common_arg_val<uint32_t>(3));
    const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(4));
    const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(5));
    const auto wg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(6));
#ifdef T2_GIN
    static_assert(!T2MCAST && !T2STATS, "T2_GIN reads its weights per core");
    constexpr auto giw_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto gib_args = TensorAccessorArgs<giw_args.next_compile_time_args_offset()>();
    const auto giw = TensorAccessor(giw_args, get_common_arg_val<uint32_t>(7));
    const auto gib = TensorAccessor(gib_args, get_common_arg_val<uint32_t>(8));
    constexpr uint32_t giw_cb = tt::CBIndex::c_27;
    constexpr uint32_t gib_cb = tt::CBIndex::c_28;
    constexpr uint32_t mz_cb = tt::CBIndex::c_29;
    constexpr uint32_t rz_cb = tt::CBIndex::c_30;
    constexpr uint32_t stg_cb = tt::CBIndex::c_31;
#endif
    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t in0_cb = tt::CBIndex::c_0;
    constexpr uint32_t in1_cb = tt::CBIndex::c_1;
    constexpr uint32_t g_cb = GATE ? tt::CBIndex::c_6 : tt::CBIndex::c_5;
    constexpr uint32_t gt = GATE ? Kt : Nt;                     // g / xb tiles per row tile (T2_GIN: no tiles)
    constexpr uint32_t z_cb = tt::CBIndex::c_7;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_8;
    constexpr uint32_t beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(in0_cb);                  // bf16 x, or bfp8 x (RFD4's pair_x8t)
    const uint32_t tw = get_tile_size(in1_cb);                  // the weights' own pages, whatever x is
    const uint32_t tv = get_tile_size(gamma_cb);
    const uint32_t tg = get_tile_size(g_cb);                    // bf16, or bfp8 g_out (trimul_b8in)
    (void)tg;
    const uint32_t tz = get_tile_size(z_cb);                    // bf16 z, or float32 under T2_RES32

    generate_reduce_scaler(scaler_cb, SCALER);
#if T2STATS
    // T2STATS (compute_ln.cpp): the stats' own reduce scaler, 1/C over the output channels, into c_23.
    generate_reduce_scaler(tt::CBIndex::c_23, get_compile_time_arg_val(wg_args.next_compile_time_args_offset()));
#endif
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
    cb_reserve_back(in1_cb, (1 + (GATE || GIN)) * Kt * Nt);
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    // T2MCAST (trimul_tail.T2_MCAST, not GATE): core 0 reads Wp, gamma, beta and multicasts them
    // (common/weight_mcast.hpp, common args 7..; per-core arg 2 marks the sender).
    static_assert(!T2MCAST || !GATE, "T2MCAST multicasts Wp alone");
    const bool sender = !T2MCAST || get_arg_val<uint32_t>(2);
    uint32_t w = get_write_ptr(in1_cb);
    if (sender) {
        for (uint32_t t = 0; t < Kt * Nt; ++t, w += tw) noc_async_read_page(t, wp, w);
        if constexpr (GATE || GIN) {
            for (uint32_t t = 0; t < Kt * Nt; ++t, w += tw) noc_async_read_page(t, wg, w);
        }
        w = get_write_ptr(gamma_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, gm, w);
        w = get_write_ptr(beta_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, bt, w);
        noc_async_read_barrier();
    }
    if constexpr (T2MCAST) {
        if (sender) {
            const uint32_t addr[] = {get_write_ptr(in1_cb), get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * Nt * tw, Kt * tv, Kt * tv};
            weight_mcast::send<7>(addr, bytes, 3);
        } else {
            weight_mcast::receive<7>();
        }
    }
    cb_push_back(in1_cb, (1 + (GATE || GIN)) * Kt * Nt);
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);
#ifdef T2_GIN
    {
        const uint32_t tgi = get_tile_size(giw_cb);
        cb_reserve_back(giw_cb, Kt);
        cb_reserve_back(gib_cb, Kt);
        w = get_write_ptr(giw_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tgi) noc_async_read_page(t, giw, w);
        w = get_write_ptr(gib_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tgi) noc_async_read_page(t, gib, w);
        noc_async_read_barrier();
        cb_push_back(giw_cb, Kt);
        cb_push_back(gib_cb, Kt);
    }
    const uint32_t stg = get_write_ptr(stg_cb);
#endif

    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = m0 + b * Mb;
        cb_reserve_back(in0_cb, Mb * Kt);
        w = get_write_ptr(in0_cb);
        constexpr uint32_t MK = Mb * Kt;
        for (uint32_t t = 0; t < (NOREAD ? 0 : MK); ++t, w += tb) {
            noc_async_read_page(m * Kt + t, x, w);
#if defined(T2_XPACE) && T2_XPACE > 0
            if (((t + 1) % T2_XPACE) == 0 && (t + 1) < MK) noc_async_read_barrier();
#endif
        }
        noc_async_read_barrier();
        cb_push_back(in0_cb, Mb * Kt);

#ifdef T2_GIN
        for (uint32_t r = 0; r < (NOREAD ? 0 : Mb); ++r) noc_async_read_page(m + r, g, stg + r * 256);
        constexpr uint32_t MG = 0;
#else
        cb_reserve_back(g_cb, Mb * gt);
        w = get_write_ptr(g_cb);
        constexpr uint32_t MG = Mb * gt;
#endif
        for (uint32_t t = 0; t < (NOREAD ? 0 : MG); ++t, w += tg) {
            noc_async_read_page(m * gt + t, g, w);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MG) noc_async_read_barrier();
#endif
        }
#ifndef T2_ZW
#if defined(T2_GPACE) && T2_GPACE > 0
        if constexpr (!NOREAD) noc_async_read_barrier();
#endif
        cb_reserve_back(z_cb, Mb * Nt);
        uint32_t wz = get_write_ptr(z_cb);
        constexpr uint32_t MN = Mb * Nt;
        for (uint32_t t = 0; t < (NOREAD ? 0 : MN); ++t, wz += tz) {
            noc_async_read_page(m * Nt + t, z, wz);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
        }
#endif
        noc_async_read_barrier();
#ifdef T2_GIN
        cb_reserve_back(mz_cb, Mb);
        cb_reserve_back(rz_cb, Mb);
        {
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg);
            volatile tt_l1_ptr uint32_t* mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(mz_cb));
            volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(rz_cb));
            for (uint32_t r = 0; r < Mb; ++r, src += 64, mt += 1024, rt += 1024) {
                for (uint32_t i = 0; i < 32; ++i) {      // row i of the tile, column 0: face 0 rows 0-15, face 2 16-31
                    const uint32_t o = i < 16 ? i * 16 : 512 + (i - 16) * 16;
                    mt[o] = src[i];
                    rt[o] = src[32 + i];
                }
            }
        }
        cb_push_back(mz_cb, Mb);
        cb_push_back(rz_cb, Mb);
#else
        cb_push_back(g_cb, Mb * gt);
#endif
#ifndef T2_ZW
        cb_push_back(z_cb, Mb * Nt);
#endif
    }
}
