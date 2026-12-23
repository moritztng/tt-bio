// SPDX-License-Identifier: Apache-2.0
//
// pair_swiglu_chain reader: loads 4 sequential RMSNorm+SwiGLU+residual stages' weights
// (transition_2[0], transition_2[1], pairformer_stack[0].z_transition, pairformer_stack[1].z_transition)
// ONCE into L1 (with optional grid multicast), then streams z0 row tiles into c_20.
//
// Compile-time args:
//   0: KT (4)
//   1: CT (4)
//   2..5: NH0, NH1, NH2, NH3
//   6: SCALER (1/K packed bf16 pair)
//   7: EPS (fp32 bits)
//   8..: TensorAccessorArgs for z0, w12[0], w3[0], gamma[0], (rowlist if WS_ROWLIST)
//
// Common runtime args:
//   0: z0_addr
//   1..4: w12_addr[0..3]
//   5..8: w3_addr[0..3]
//   9..12: gamma_addr[0..3]
//   13..18: mcast x0, y0, x1, y1, ncores, sender_xy
//   19..21: rowlist_addr, n_rows, ncores (under WS_ROWLIST)
#include "api/dataflow/dataflow_api.h"
#ifdef WS_ROWLIST
#include "../common/row_list.hpp"
#endif
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t NH0 = get_compile_time_arg_val(2);
    constexpr uint32_t NH1 = get_compile_time_arg_val(3);
    constexpr uint32_t NH2 = get_compile_time_arg_val(4);
    constexpr uint32_t NH3 = get_compile_time_arg_val(5);
    constexpr uint32_t SCALER = get_compile_time_arg_val(6);
    constexpr uint32_t EPS = get_compile_time_arg_val(7);

    constexpr uint32_t cb_w12 = 1, cb_w3 = 2, cb_gamma = 8, cb_scaler = 10, cb_eps = 11, cb_in = 20;
    constexpr uint32_t TOT_W12 = KT * 2 * (NH0 + NH1 + NH2 + NH3);
    constexpr uint32_t TOT_W3 = (NH0 + NH1 + NH2 + NH3) * CT;
    constexpr uint32_t TOT_G = 4 * KT;

    constexpr auto z_args = TensorAccessorArgs<8>();
    constexpr auto w12_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto w3_args = TensorAccessorArgs<w12_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w3_args.next_compile_time_args_offset()>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));

    const uint32_t t12 = get_tile_size(cb_w12);
    const uint32_t t3 = get_tile_size(cb_w3);
    const uint32_t tg = get_tile_size(cb_gamma);
    const uint32_t tz = get_tile_size(cb_in);

    cb_reserve_back(cb_w12, TOT_W12);
    cb_reserve_back(cb_w3, TOT_W3);
#ifndef CHAIN_NO_GAMMA
    cb_reserve_back(cb_gamma, TOT_G);
#endif
    const uint32_t a12 = get_write_ptr(cb_w12);
    const uint32_t a3 = get_write_ptr(cb_w3);
#ifndef CHAIN_NO_GAMMA
    const uint32_t ag = get_write_ptr(cb_gamma);
#endif

#ifdef WS_MCAST
    const uint32_t ncores = get_common_arg_val<uint32_t>(17);
    const uint32_t sender_xy = get_common_arg_val<uint32_t>(18);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    if (get_arg_val<uint32_t>(2)) {
#endif
        constexpr uint32_t NHS[4] = {NH0, NH1, NH2, NH3};
        uint32_t wp12 = a12;
        uint32_t wp3 = a3;
#ifndef CHAIN_NO_GAMMA
        uint32_t wpg = ag;
#endif
        for (uint32_t s = 0; s < 4; ++s) {
            const auto s12 = TensorAccessor(w12_args, get_common_arg_val<uint32_t>(1 + s));
            const auto s3 = TensorAccessor(w3_args, get_common_arg_val<uint32_t>(5 + s));
#ifndef CHAIN_NO_GAMMA
            const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(9 + s));
#endif
            const uint32_t n12 = KT * 2 * NHS[s];
            const uint32_t n3 = NHS[s] * CT;
            for (uint32_t p = 0; p < n12; ++p, wp12 += t12) {
                noc_async_read_page(p, s12, wp12);
            }
            for (uint32_t p = 0; p < n3; ++p, wp3 += t3) {
                noc_async_read_page(p, s3, wp3);
            }
#ifndef CHAIN_NO_GAMMA
            for (uint32_t p = 0; p < KT; ++p, wpg += tg) {
                noc_async_read_page(p, sg, wpg);
            }
#endif
        }
#ifdef WS_MCAST
        noc_async_read_barrier();
        const uint32_t x0 = get_common_arg_val<uint32_t>(13), y0 = get_common_arg_val<uint32_t>(14);
        const uint32_t x1 = get_common_arg_val<uint32_t>(15), y1 = get_common_arg_val<uint32_t>(16);
        const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                          : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        noc_semaphore_wait(ready, ncores - 1);
        noc_semaphore_set(ready, 0);
        noc_async_write_multicast(a12, m | a12, TOT_W12 * t12, ncores - 1);
#ifdef CHAIN_NO_GAMMA
        noc_async_write_multicast(a3, m | a3, TOT_W3 * t3, ncores - 1, true);
#else
        noc_async_write_multicast(a3, m | a3, TOT_W3 * t3, ncores - 1);
        noc_async_write_multicast(ag, m | ag, TOT_G * tg, ncores - 1, true);
#endif
        *valid = 1;
        noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), ncores - 1);
        noc_async_write_barrier();
    } else {
        noc_semaphore_inc(get_noc_addr(sender_xy >> 16, sender_xy & 0xffff, get_semaphore(0)), 1);
        noc_semaphore_wait(valid, 1);
    }
#else
        noc_async_read_barrier();
#endif

#if defined(LN_MMRED) && LN_MMRED
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) {
        sc[i] = SCALER;
    }
    cb_push_back(cb_scaler, 1);
#else
    generate_reduce_scaler(cb_scaler, SCALER);
#endif
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) {
        e[i] = EPS;
    }
    cb_push_back(cb_eps, 1);

    cb_push_back(cb_w12, TOT_W12);
    cb_push_back(cb_w3, TOT_W3);
#ifndef CHAIN_NO_GAMMA
    cb_push_back(cb_gamma, TOT_G);
#endif

#ifdef WS_ROWLIST
    const auto rows = row_list_read<WS_ROWLIST, WS_LIST_BYTES>(first, get_common_arg_val<uint32_t>(19),
                                                               get_write_ptr(26));
    const uint32_t nrows = row_list_count(first, get_common_arg_val<uint32_t>(20), get_common_arg_val<uint32_t>(21));
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = rows[i];
#else
    for (uint32_t qi = 0; qi < count; ++qi) {
        const uint32_t r = first + qi;
#endif
        cb_reserve_back(cb_in, KT);
        uint32_t w = get_write_ptr(cb_in);
        for (uint32_t k = 0; k < KT; ++k, w += tz) {
            noc_async_read_page(r * KT + k, sz, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, KT);
    }
}
