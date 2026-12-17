// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_ln reader (tt_bio/pair_ln.py):
//   Mode A (NW == 0): standalone DRAM->L1/DRAM LayerNorm with W_MCAST gamma/beta, STAGGER, R_PACE.
//   Mode B (NW > 0, HM == 0 or 1): fused LayerNorm + narrow projection (+ head-major unit order for HM=1).
#include "api/dataflow/dataflow_api.h"
#ifndef R_PACE
#define R_PACE 0
#endif
#ifndef HM
#define HM 0
#endif
#ifndef W_MCAST
#define W_MCAST 0
#endif
#ifndef ABL
#define ABL 0
#endif
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#if W_MCAST
#include "../common/weight_mcast.hpp"
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NW = get_compile_time_arg_val(1);
    constexpr uint32_t MT = get_compile_time_arg_val(2);
    constexpr uint32_t RB = get_compile_time_arg_val(3);
    constexpr uint32_t SCALER = get_compile_time_arg_val(4);
    constexpr uint32_t EPS = get_compile_time_arg_val(5);
    constexpr uint32_t U_STRIDE = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto wt = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(2));
    const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(3));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t stagger = get_arg_val<uint32_t>(2);
    const bool w_sender = !W_MCAST || get_arg_val<uint32_t>(3);

    constexpr uint32_t w_cb = tt::CBIndex::c_0;
    constexpr uint32_t x_cb = tt::CBIndex::c_7;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_8;
    constexpr uint32_t beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(x_cb);
    const uint32_t wb = get_tile_size(gamma_cb);

    generate_reduce_scaler(scaler_cb, SCALER);
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }

    if constexpr (NW > 0) cb_reserve_back(w_cb, Kt * NW);
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    const uint32_t w_base = NW > 0 ? get_write_ptr(w_cb) : 0;
    const uint32_t g_base = get_write_ptr(gamma_cb);
    const uint32_t b_base = get_write_ptr(beta_cb);

    if (w_sender) {
        if constexpr (NW > 0) {
            for (uint32_t t = 0; t < Kt * NW; ++t) {
                noc_async_read_page(t, wt, w_base + t * wb);
            }
        }
        for (uint32_t t = 0; t < Kt; ++t) noc_async_read_page(t, gm, g_base + t * wb);
        for (uint32_t t = 0; t < Kt; ++t) noc_async_read_page(t, bt, b_base + t * wb);
        noc_async_read_barrier();
    }
#if W_MCAST
    if (w_sender) {
        if constexpr (NW > 0) {
            const uint32_t addr[] = {w_base, g_base, b_base};
            const uint32_t bytes[] = {Kt * NW * wb, Kt * wb, Kt * wb};
            weight_mcast::send<4>(addr, bytes, 3);
        } else {
            const uint32_t addr[] = {g_base, b_base};
            const uint32_t bytes[] = {Kt * wb, Kt * wb};
            weight_mcast::send<4>(addr, bytes, 2);
        }
    } else {
        weight_mcast::receive<4>();
    }
#endif
    if constexpr (NW > 0) cb_push_back(w_cb, Kt * NW);
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);

    constexpr uint32_t N_UNITS = 2 * MT * MT;
    uint32_t pace_rem = R_PACE;
    for (uint32_t i = 0; i < nrows; i += RB) {
        const uint32_t b = (nrows - i < RB) ? nrows - i : RB;
        cb_reserve_back(x_cb, b * Kt);
        uint32_t dst = get_write_ptr(x_cb);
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
            for (uint32_t k = 0; k < Kt; ++k, dst += tb) {
                if constexpr ((ABL & 2) == 0) {
                    noc_async_read_page(r * Kt + k, x, dst);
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
        cb_push_back(x_cb, b * Kt);
    }
}
