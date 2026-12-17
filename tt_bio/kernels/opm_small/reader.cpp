// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_small reader (tt_bio/opm_small.py):
//   1. Core (0,0) reads b [R, J, 32] (R * JT tiles) and bias [32, c_z] (KT tiles) once from DRAM
//      and 2D-multicasts both to the whole grid via common/weight_mcast.hpp.
//   2. Streams each core's assigned (i, jt) units in bank-staggered order u = u0 + ((k + rot) % nu),
//      fetching A[0..R-1, i, 0..KT-1] only when i changes and z_in[i, jt, 0..KT-1] when HAS_RESID.
#include "api/dataflow/dataflow_api.h"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t I = get_compile_time_arg_val(1);
    constexpr uint32_t JT = get_compile_time_arg_val(2);
    constexpr uint32_t KT = get_compile_time_arg_val(3);
    constexpr bool HAS_RESID = get_compile_time_arg_val(4);
    constexpr uint32_t R_PACE = get_compile_time_arg_val(5);
    constexpr bool MCAST = get_compile_time_arg_val(6);

    constexpr auto b_args = TensorAccessorArgs<7>();
    constexpr auto bias_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto a_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    // Common runtime args: 0=b_addr, 1=bias_addr, 2=a_addr, 3=z_addr, 4..9=weight_mcast (x0,y0,x1,y1,ncores,sender)
    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t rot = get_arg_val<uint32_t>(2);
    const uint32_t is_sender = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_b = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_A = tt::CBIndex::c_2;
    constexpr uint32_t cb_z = tt::CBIndex::c_3;
    constexpr uint32_t TB = 2048;  // bf16 tile bytes

    const auto ab = TensorAccessor(b_args, b_addr);
    const auto abias = TensorAccessor(bias_args, bias_addr);
    const auto aA = TensorAccessor(a_args, a_addr);
    const auto az = TensorAccessor(z_args, z_addr);

    const uint32_t b_tiles = R * JT;
    cb_reserve_back(cb_b, b_tiles);
    cb_reserve_back(cb_bias, KT);
    const uint32_t b_ptr = get_write_ptr(cb_b);
    const uint32_t bias_ptr = get_write_ptr(cb_bias);

    if constexpr (MCAST) {
        if (is_sender) {
            for (uint32_t t = 0; t < b_tiles; ++t) {
                noc_async_read_page(t, ab, b_ptr + t * TB);
            }
            for (uint32_t t = 0; t < KT; ++t) {
                noc_async_read_page(t, abias, bias_ptr + t * TB);
            }
            noc_async_read_barrier();
            const uint32_t addrs[2] = {b_ptr, bias_ptr};
            const uint32_t bytes[2] = {b_tiles * TB, KT * TB};
            weight_mcast::send<4>(addrs, bytes, 2);
        } else {
            weight_mcast::receive<4>();
        }
    } else {
        for (uint32_t t = 0; t < b_tiles; ++t) {
            noc_async_read_page(t, ab, b_ptr + t * TB);
        }
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(t, abias, bias_ptr + t * TB);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_b, b_tiles);
    cb_push_back(cb_bias, KT);

    if (nu == 0) {
        return;
    }

    uint32_t prev_i = 0xFFFFFFFFu;
    for (uint32_t k = 0; k < nu; ++k) {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        const uint32_t i = u / JT;
        if (i != prev_i) {
            prev_i = i;
            cb_reserve_back(cb_A, R * KT);
            uint32_t dst = get_write_ptr(cb_A);
            uint32_t inflight = 0;
            for (uint32_t s = 0; s < R; ++s) {
                const uint32_t base = (s * I + i) * KT;
                for (uint32_t kt = 0; kt < KT; ++kt, dst += TB) {
                    noc_async_read_page(base + kt, aA, dst);
                    if constexpr (R_PACE > 0) {
                        if (++inflight == R_PACE) {
                            noc_async_read_barrier();
                            inflight = 0;
                        }
                    }
                }
            }
            if (inflight > 0 || R_PACE == 0) {
                noc_async_read_barrier();
            }
            cb_push_back(cb_A, R * KT);
        }
        if constexpr (HAS_RESID) {
            cb_reserve_back(cb_z, KT);
            uint32_t dst = get_write_ptr(cb_z);
            const uint32_t z_base = u * KT;
            uint32_t inflight = 0;
            for (uint32_t kt = 0; kt < KT; ++kt, dst += TB) {
                noc_async_read_page(z_base + kt, az, dst);
                if constexpr (R_PACE > 0) {
                    if (++inflight == R_PACE) {
                        noc_async_read_barrier();
                        inflight = 0;
                    }
                }
            }
            if (inflight > 0 || R_PACE == 0) {
                noc_async_read_barrier();
            }
            cb_push_back(cb_z, KT);
        }
    }
}
