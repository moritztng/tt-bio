// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_prologue reader (tt_bio/opm_prologue.py):
//   Once: read resident folded W_ab [Kt x 2] and replicated bias_ab [2] (multicast from (0,0) when W_MCAST=1),
//   generate 1/K reduce scaler (cb_scaler) and fp32 eps tile (cb_eps).
//   Then for each assigned (sb, it) unit u in [u0, u0 + nu):
//     stream s_local = 0 .. valid_s - 1 of x[s, it, 0..Kt-1] into cb_x (and optional mask into cb_mask).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t MASK_MODE = get_compile_time_arg_val(1);  // 0=none, 1=(Sc,1,1), 2=(Sc,I,1)
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);     // packed bf16 pair 1/(32*Kt)
    constexpr uint32_t EPS = get_compile_time_arg_val(3);        // fp32 bits (1e-5f)
    constexpr uint32_t W_MCAST = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
    const auto m_acc = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
    const uint32_t Sc = get_common_arg_val<uint32_t>(4);
    const uint32_t It = get_common_arg_val<uint32_t>(5);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_2;
    constexpr uint32_t cb_eps = tt::CBIndex::c_3;
    constexpr uint32_t cb_x = tt::CBIndex::c_4;
    constexpr uint32_t cb_mask = tt::CBIndex::c_5;

    const uint32_t tb = get_tile_size(cb_x);

    // Weight + bias load (participate in mcast even when nu == 0).
    cb_reserve_back(cb_w, Kt * 2);
    cb_reserve_back(cb_bias, 2);
    const uint32_t w_base = get_write_ptr(cb_w);
    const uint32_t b_base = get_write_ptr(cb_bias);
    const bool do_read = (!W_MCAST) || (is_sender != 0);
    if (do_read) {
        for (uint32_t t = 0; t < Kt * 2; ++t) {
            noc_async_read_page(t, w_acc, w_base + t * tb);
        }
        for (uint32_t t = 0; t < 2; ++t) {
            noc_async_read_page(t, b_acc, b_base + t * tb);
        }
        noc_async_read_barrier();
    }
    if constexpr (W_MCAST) {
        if (is_sender != 0) {
            const uint32_t addrs[2] = {w_base, b_base};
            const uint32_t bytes[2] = {Kt * 2 * tb, 2 * tb};
            weight_mcast::send<7>(addrs, bytes, 2);
        } else {
            weight_mcast::receive<7>();
        }
    }
    cb_push_back(cb_w, Kt * 2);
    cb_push_back(cb_bias, 2);

    if (nu == 0) {
        return;
    }

    generate_reduce_scaler(cb_scaler, SCALER);
    {
        cb_reserve_back(cb_eps, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
        for (uint32_t i = 0; i < 1024; ++i) {
            p[i] = EPS;
        }
        cb_push_back(cb_eps, 1);
    }

    for (uint32_t idx = 0; idx < nu; ++idx) {
        const uint32_t u = u0 + idx;
        const uint32_t sb = u / It;
        const uint32_t it = u % It;
        const uint32_t s_start = sb * 32;
        const uint32_t valid_s = (Sc - s_start < 32) ? (Sc - s_start) : 32;
        constexpr uint32_t RB = 4;
        for (uint32_t sl0 = 0; sl0 < valid_s; sl0 += RB) {
            const uint32_t cnt = (valid_s - sl0 < RB) ? (valid_s - sl0) : RB;
            cb_reserve_back(cb_x, cnt * Kt);
            const uint32_t x_dst0 = get_write_ptr(cb_x);
            uint32_t m_dst0 = 0;
            if constexpr (MASK_MODE > 0) {
                cb_reserve_back(cb_mask, cnt);
                m_dst0 = get_write_ptr(cb_mask);
            }
            for (uint32_t r = 0; r < cnt; ++r) {
                const uint32_t s = s_start + sl0 + r;
                const uint32_t page0 = (s * It + it) * Kt;
                const uint32_t x_dst = x_dst0 + r * Kt * tb;
                for (uint32_t k = 0; k < Kt; ++k) {
                    noc_async_read_page(page0 + k, x_acc, x_dst + k * tb);
                }
                if constexpr (MASK_MODE == 1) {
                    noc_async_read(m_acc.get_noc_addr(s), m_dst0 + r * tb, 32);
                } else if constexpr (MASK_MODE == 2) {
                    noc_async_read_page(s * It + it, m_acc, m_dst0 + r * tb);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, cnt * Kt);
            if constexpr (MASK_MODE > 0) {
                cb_push_back(cb_mask, cnt);
            }
        }
    }
}
