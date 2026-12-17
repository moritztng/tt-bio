// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_ln_qkvg reader (tt_bio/s_track_fused.py):
//   Grid (GX, GY_USE):
//     - Core (0, 0) reads gamma, beta (KT tiles each) and 2D-multicasts to all (GX, GY_USE) cores (sems 0, 1).
//     - Core (cx, 0) reads its weight slice w [KT, nc] (from w_qkv if is_g==0 else w_g) and optional bias b [nc]
//       (from b_qkv if has_bias==1) and 1D column-multicasts to (cx, 1..GY_USE-1) (sems 2, 3).
//     - For each row tile r = 0..nr-1: core (0, cy) reads s[r0 + r, 0..KT-1] from DRAM/L1 and 1D row-multicasts
//       to (1..GX-1, cy) using monotonic semaphores 4 (ready) and 5 (valid).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t HPT = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);
    constexpr uint32_t EPS = get_compile_time_arg_val(3);
    constexpr uint32_t GX = get_compile_time_arg_val(4);
    constexpr uint32_t GY = get_compile_time_arg_val(5);
    constexpr auto s_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto wqkv_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto bqkv_args = TensorAccessorArgs<wqkv_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<bqkv_args.next_compile_time_args_offset()>();

    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0));
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
    const auto wqkv_acc = TensorAccessor(wqkv_args, get_common_arg_val<uint32_t>(3));
    const auto bqkv_acc = TensorAccessor(bqkv_args, get_common_arg_val<uint32_t>(4));
    const auto wg_acc = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(5));

    // Per-core args:
    //  0: r0, 1: nr, 2: is_g, 3: n0, 4: nc, 5: has_bias, 6: is_origin (cx==0 && cy==0)
    //  7: col_role (0=alone, 1=sender, 2=recv), 8..12: col rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    // 13: row_role (0=alone, 1=sender, 2=recv), 14..18: row rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_g = get_arg_val<uint32_t>(2);
    const uint32_t n0 = get_arg_val<uint32_t>(3);
    const uint32_t nc = get_arg_val<uint32_t>(4);
    const uint32_t has_bias = get_arg_val<uint32_t>(5);
    const uint32_t is_origin = get_arg_val<uint32_t>(6);
    const uint32_t col_role = get_arg_val<uint32_t>(7);
    const uint32_t row_role = get_arg_val<uint32_t>(13);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_3;
    constexpr uint32_t cb_x = tt::CBIndex::c_7;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
    constexpr uint32_t cb_beta = tt::CBIndex::c_9;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;

    // 1. Local constants (scaler 1/K, eps)
    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS;
    cb_push_back(cb_eps, 1);

    const uint32_t tb = get_tile_size(cb_x);  // 2048 for bf16

    // 2. gamma, beta 2D multicast from (0, 0) using common args 6..11 (sems 0, 1)
    cb_reserve_back(cb_gamma, KT);
    cb_reserve_back(cb_beta, KT);
    const uint32_t ga = get_write_ptr(cb_gamma);
    const uint32_t ba = get_write_ptr(cb_beta);
    if constexpr (GX * GY > 1) {
        if (is_origin) {
            for (uint32_t k = 0; k < KT; ++k) noc_async_read_page(k, g_acc, ga + k * tb);
            for (uint32_t k = 0; k < KT; ++k) noc_async_read_page(k, b_acc, ba + k * tb);
            noc_async_read_barrier();
            const uint32_t addrs[2] = {ga, ba};
            const uint32_t bytes[2] = {KT * tb, KT * tb};
            weight_mcast::send<6>(addrs, bytes, 2);
        } else {
            weight_mcast::receive<6>();
        }
    } else {
        for (uint32_t k = 0; k < KT; ++k) noc_async_read_page(k, g_acc, ga + k * tb);
        for (uint32_t k = 0; k < KT; ++k) noc_async_read_page(k, b_acc, ba + k * tb);
        noc_async_read_barrier();
    }
    cb_push_back(cb_gamma, KT);
    cb_push_back(cb_beta, KT);

    // 3. Weights (+ optional bias) 1D column multicast from (cx, 0) to (cx, 1..GY-1) (sems 2, 3)
    const uint32_t nw_tiles = KT * nc;
    const uint32_t wb = get_tile_size(cb_w);
    cb_reserve_back(cb_w, nw_tiles);
    const uint32_t wa = get_write_ptr(cb_w);
    uint32_t bia = 0;
    if (has_bias) {
        cb_reserve_back(cb_b, nc);
        bia = get_write_ptr(cb_b);
    }
    if (col_role != 2) {
        const uint32_t stride = is_g ? HPT : (3 * HPT);
        uint32_t dst = wa;
        for (uint32_t k = 0; k < KT; ++k) {
            const uint32_t row_base = k * stride + n0;
            for (uint32_t j = 0; j < nc; ++j, dst += wb) {
                if (is_g) noc_async_read_page(row_base + j, wg_acc, dst);
                else noc_async_read_page(row_base + j, wqkv_acc, dst);
            }
        }
        if (has_bias) {
            for (uint32_t j = 0; j < nc; ++j) noc_async_read_page(n0 + j, bqkv_acc, bia + j * tb);
        }
        noc_async_read_barrier();
        if (col_role == 1) {
            const uint32_t x0 = get_arg_val<uint32_t>(8), y0 = get_arg_val<uint32_t>(9);
            const uint32_t x1 = get_arg_val<uint32_t>(10), y1 = get_arg_val<uint32_t>(11);
            const uint32_t nd = get_arg_val<uint32_t>(12);
            const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                              : get_noc_multicast_addr(x1, y1, x0, y0, 0);
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
            volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
            noc_semaphore_wait(ready, nd);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast(wa, m | wa, nw_tiles * wb, nd, false);
            if (has_bias) noc_async_write_multicast(bia, m | bia, nc * tb, nd, false);
            *valid = 1;
            noc_semaphore_set_multicast(get_semaphore(3), m | get_semaphore(3), nd);
            noc_async_write_barrier();
        }
    } else {
        const uint32_t sxy = get_arg_val<uint32_t>(8);
        weight_mcast::receive_from<2, 3>(sxy);
    }
    cb_push_back(cb_w, nw_tiles);
    if (has_bias) cb_push_back(cb_b, nc);

    // 4. Row-by-row s[r0 + r] read on cx==0 and 1D row-multicast to cx=1..GX-1 (sems 4, 5, monotonic)
    volatile tt_l1_ptr uint32_t* r_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* r_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    uint64_t row_m = 0;
    uint32_t row_nd = 0;
    uint64_t row_sender_ready = 0;
    if (row_role == 1) {
        const uint32_t x0 = get_arg_val<uint32_t>(14), y0 = get_arg_val<uint32_t>(15);
        const uint32_t x1 = get_arg_val<uint32_t>(16), y1 = get_arg_val<uint32_t>(17);
        row_nd = get_arg_val<uint32_t>(18);
        row_m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                               : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    } else if (row_role == 2) {
        const uint32_t sxy = get_arg_val<uint32_t>(14);
        row_sender_ready = get_noc_addr(sxy >> 16, sxy & 0xffff, get_semaphore(4));
    }

    for (uint32_t r = 0; r < nr; ++r) {
        cb_reserve_back(cb_x, KT);
        const uint32_t xa = get_write_ptr(cb_x);
        if (row_role != 2) {
            const uint32_t page0 = (r0 + r) * KT;
            for (uint32_t k = 0; k < KT; ++k) noc_async_read_page(page0 + k, s_acc, xa + k * tb);
            noc_async_read_barrier();
            if (row_role == 1) {
                noc_semaphore_wait_min(r_ready, (r + 1) * row_nd);
                noc_async_write_multicast(xa, row_m | xa, KT * tb, row_nd, false);
                *r_valid = r + 1;
                noc_semaphore_set_multicast(get_semaphore(5), row_m | get_semaphore(5), row_nd);
                noc_async_write_barrier();
            }
        } else {
            noc_semaphore_inc(row_sender_ready, 1);
            noc_semaphore_wait_min(r_valid, r + 1);
        }
        cb_push_back(cb_x, KT);
    }
}
