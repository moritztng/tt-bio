// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_trans_pb reader (tt_bio/pair_trans_pb.py):
//   Supports bf16 or bfp8 w12/w3, fills cb_scaler (10) as full 32x32 1/C tile (works for both
//   row_mean reduce and matmul_block ones-reduction), and supports PB_FOLD=0 or PB_FOLD=1.
#include "api/dataflow/dataflow_api.h"
#ifndef R_PACE
#define R_PACE 1
#endif
#ifndef HM
#define HM 0
#endif
#ifndef PB_FOLD
#define PB_FOLD 0
#endif
#ifndef LN1P
#define LN1P 0
#endif
#ifndef W_MCAST
#define W_MCAST 1
#endif
#ifndef ABL
#define ABL 0
#endif
#if W_MCAST
#include "../common/weight_mcast.hpp"
#endif

static inline void bcast_row0_tiles(uint32_t base, uint32_t ntiles, uint32_t tile_bytes) {
    for (uint32_t t = 0; t < ntiles; ++t) {
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + t * tile_bytes);
        for (uint32_t r = 1; r < 16; ++r) {
            for (uint32_t w = 0; w < 8; ++w) p[r * 8 + w] = p[w];
        }
        for (uint32_t r = 0; r < 16; ++r) {
            for (uint32_t w = 0; w < 8; ++w) p[256 + r * 8 + w] = p[w];
        }
        for (uint32_t r = 1; r < 16; ++r) {
            for (uint32_t w = 0; w < 8; ++w) p[128 + r * 8 + w] = p[128 + w];
        }
        for (uint32_t r = 0; r < 16; ++r) {
            for (uint32_t w = 0; w < 8; ++w) p[384 + r * 8 + w] = p[128 + w];
        }
    }
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NH = get_compile_time_arg_val(1);
    constexpr uint32_t CT = get_compile_time_arg_val(2);
    constexpr uint32_t MT = get_compile_time_arg_val(3);
    constexpr uint32_t RB = get_compile_time_arg_val(4);
    constexpr uint32_t SCALER = get_compile_time_arg_val(5);
    constexpr uint32_t EPS = get_compile_time_arg_val(6);
    constexpr uint32_t U_STRIDE = get_compile_time_arg_val(7);

    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto w12_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w3_args = TensorAccessorArgs<w12_args.next_compile_time_args_offset()>();
    constexpr auto gz_args = TensorAccessorArgs<w3_args.next_compile_time_args_offset()>();
    constexpr auto bz_args = TensorAccessorArgs<gz_args.next_compile_time_args_offset()>();
#if HM
    constexpr auto wpb_args = TensorAccessorArgs<bz_args.next_compile_time_args_offset()>();
    constexpr auto gpb_args = TensorAccessorArgs<wpb_args.next_compile_time_args_offset()>();
    constexpr auto bpb_args = TensorAccessorArgs<gpb_args.next_compile_time_args_offset()>();
#endif

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sw12 = TensorAccessor(w12_args, get_common_arg_val<uint32_t>(1));
    const auto sw3 = TensorAccessor(w3_args, get_common_arg_val<uint32_t>(2));
    const auto sgz = TensorAccessor(gz_args, get_common_arg_val<uint32_t>(3));
    const auto sbz = TensorAccessor(bz_args, get_common_arg_val<uint32_t>(4));
#if HM
    const auto swpb = TensorAccessor(wpb_args, get_common_arg_val<uint32_t>(5));
    const auto sgpb = TensorAccessor(gpb_args, get_common_arg_val<uint32_t>(6));
    const auto sbpb = TensorAccessor(bpb_args, get_common_arg_val<uint32_t>(7));
#endif

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);
    const bool w_sender = !W_MCAST || get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_w12 = 0, cb_w3 = 1, cb_xraw = 7;
    constexpr uint32_t cb_gamma = 8, cb_beta = 9, cb_scaler = 10, cb_eps = 11;
    constexpr uint32_t cb_wpb = 20, cb_gpb = 21, cb_bpb = 22;

    const uint32_t tx = get_tile_size(cb_xraw);
    const uint32_t t12 = get_tile_size(cb_w12);
    const uint32_t t3 = get_tile_size(cb_w3);
    const uint32_t tg = get_tile_size(cb_gamma);

    // Full 32x32 tile of bf16(1/C): works for BOTH reduce_row AND matmul_block ones-reduction.
    {
        cb_reserve_back(cb_scaler, 1);
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) p[i] = SCALER;
        cb_push_back(cb_scaler, 1);
    }
#ifndef FAST_RSQRT
#define FAST_RSQRT 1
#endif
#if (LN1P == 0) || (FAST_RSQRT == 2) || (HM && !PB_FOLD)
    {
        cb_reserve_back(cb_eps, 1);
        auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(cb_eps, 1);
    }
#endif

    cb_reserve_back(cb_w12, Kt * 2 * NH);
    cb_reserve_back(cb_w3, NH * CT);
    cb_reserve_back(cb_gamma, Kt);
    cb_reserve_back(cb_beta, Kt);
    const uint32_t a12 = get_write_ptr(cb_w12);
    const uint32_t a3 = get_write_ptr(cb_w3);
    const uint32_t agz = get_write_ptr(cb_gamma);
    const uint32_t abz = get_write_ptr(cb_beta);
#if HM
    cb_reserve_back(cb_wpb, Kt);
    const uint32_t awpb = get_write_ptr(cb_wpb);
    const uint32_t twpb = get_tile_size(cb_wpb);
#if PB_FOLD
    cb_reserve_back(cb_bpb, 1);
    const uint32_t abpb = get_write_ptr(cb_bpb);
#else
    cb_reserve_back(cb_gpb, Kt);
    cb_reserve_back(cb_bpb, Kt);
    const uint32_t agpb = get_write_ptr(cb_gpb);
    const uint32_t abpb = get_write_ptr(cb_bpb);
#endif
#endif

    if (w_sender) {
        for (uint32_t p = 0; p < Kt * 2 * NH; ++p) noc_async_read_page(p, sw12, a12 + p * t12);
        for (uint32_t p = 0; p < NH * CT; ++p) noc_async_read_page(p, sw3, a3 + p * t3);
        for (uint32_t p = 0; p < Kt; ++p) noc_async_read_page(p, sgz, agz + p * tg);
        for (uint32_t p = 0; p < Kt; ++p) noc_async_read_page(p, sbz, abz + p * tg);
#if HM
        for (uint32_t p = 0; p < Kt; ++p) noc_async_read_page(p, swpb, awpb + p * twpb);
#if PB_FOLD
        noc_async_read_page(0, sbpb, abpb);
#else
        for (uint32_t p = 0; p < Kt; ++p) noc_async_read_page(p, sgpb, agpb + p * tg);
        for (uint32_t p = 0; p < Kt; ++p) noc_async_read_page(p, sbpb, abpb + p * tg);
#endif
#endif
        noc_async_read_barrier();
        bcast_row0_tiles(agz, Kt, tg);
        bcast_row0_tiles(abz, Kt, tg);
#if HM
#if PB_FOLD
        bcast_row0_tiles(abpb, 1, tg);
#else
        bcast_row0_tiles(agpb, Kt, tg);
        bcast_row0_tiles(abpb, Kt, tg);
#endif
#endif
    }
#if W_MCAST
    if (w_sender) {
#if HM
#if PB_FOLD
        const uint32_t addrs[] = {a12, a3, agz, abz, awpb, abpb};
        const uint32_t bytes[] = {Kt * 2 * NH * t12, NH * CT * t3, Kt * tg, Kt * tg, Kt * twpb, tg};
        weight_mcast::send<8>(addrs, bytes, 6);
#else
        const uint32_t addrs[] = {a12, a3, agz, abz, awpb, agpb, abpb};
        const uint32_t bytes[] = {
            Kt * 2 * NH * t12, NH * CT * t3, Kt * tg, Kt * tg, Kt * twpb, Kt * tg, Kt * tg
        };
        weight_mcast::send<8>(addrs, bytes, 7);
#endif
#else
        const uint32_t addrs[] = {a12, a3, agz, abz};
        const uint32_t bytes[] = {Kt * 2 * NH * t12, NH * CT * t3, Kt * tg, Kt * tg};
        weight_mcast::send<8>(addrs, bytes, 4);
#endif
    } else {
        weight_mcast::receive<8>();
    }
#endif

    cb_push_back(cb_w12, Kt * 2 * NH);
    cb_push_back(cb_w3, NH * CT);
    cb_push_back(cb_gamma, Kt);
    cb_push_back(cb_beta, Kt);
#if HM
    cb_push_back(cb_wpb, Kt);
#if PB_FOLD
    cb_push_back(cb_bpb, 1);
#else
    cb_push_back(cb_gpb, Kt);
    cb_push_back(cb_bpb, Kt);
#endif
#endif

    constexpr uint32_t N_UNITS = 2 * MT * MT;
    uint32_t pace_rem = R_PACE;
    for (uint32_t i = 0; i < nrows; i += RB) {
        const uint32_t b = (nrows - i < RB) ? (nrows - i) : RB;
        cb_reserve_back(cb_xraw, b * Kt);
        uint32_t dst = get_write_ptr(cb_xraw);
        for (uint32_t j = 0; j < b; ++j) {
            uint32_t r;
            if constexpr (HM) {
                const uint32_t t = r0 + i + j;
                const uint32_t u_lin = t >> 4;
                const uint32_t u = (U_STRIDE == 1) ? u_lin : ((u_lin * U_STRIDE) % N_UNITS);
                r = (((u >> 1) / MT) * 32 + (u & 1) * 16 + (t & 15)) * MT + ((u >> 1) % MT);
            } else {
                const uint32_t ir = i + j + stagger;
                r = r0 + (ir >= nrows ? ir - nrows : ir);
            }
            for (uint32_t k = 0; k < Kt; ++k, dst += tx) {
                if constexpr ((ABL & 2) == 0) {
                    noc_async_read_page(r * Kt + k, sx, dst);
                    if constexpr (R_PACE > 0) {
                        if (--pace_rem == 0) {
                            noc_async_read_barrier();
                            pace_rem = R_PACE;
                        }
                    }
                }
            }
        }
        if constexpr ((ABL & 2) == 0) {
            if constexpr (R_PACE == 0) {
                noc_async_read_barrier();
            } else if (pace_rem != R_PACE) {
                noc_async_read_barrier();
                pace_rem = R_PACE;
            }
        }
        cb_push_back(cb_xraw, b * Kt);
    }
}
