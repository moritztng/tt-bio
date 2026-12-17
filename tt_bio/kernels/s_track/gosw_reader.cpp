// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid reader (tt_bio/s_track_fused.py):
//   Grid (CT=12, GY_USE):
//     - Core (cx, 0) reads W_o[:, cx], gamma, beta, w1[:, HC*cx..], w2[:, HC*cx..], w3[HC*cx.., :]
//       and 1D column-multicasts them to (cx, 1..GY_USE-1) (sems 0, 1).
//     - Per row tile r = 0..nr-1:
//         1. Core (0, cy) reads o[r, 0..HPT-1] and g[r, 0..HPT-1] and 1D row-multicasts to (1..CT-1, cy) (sems 2, 3).
//         2. Core (cx, cy) reads its own residual tile s[r0 + r, cx] from DRAM into cb_s_in.
//         3. Waits for all CT-1 peers' s_mid[r, p] (sem 4) and own s_mid[r, cx] (sem 5) in cb_smid_row, pushes CT tiles.
//         4. Waits for all CT-1 peers' partial[r, p->cx] (sem 6) and own partial (sem 7) in cb_peer_part, pushes CT tiles.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t HPT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t HT = CT * HC;
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t EPS = get_compile_time_arg_val(4);
    constexpr auto s_args = TensorAccessorArgs<5>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto wo_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto w3_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0));
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
    const auto wo_acc = TensorAccessor(wo_args, get_common_arg_val<uint32_t>(3));
    const auto gm_acc = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(4));
    const auto bt_acc = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(5));
    const auto w1_acc = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(6));
    const auto w2_acc = TensorAccessor(w2_args, get_common_arg_val<uint32_t>(7));
    const auto w3_acc = TensorAccessor(w3_args, get_common_arg_val<uint32_t>(8));

    // Per-core args:
    //  0: r0, 1: nr, 2: cx
    //  3: col_role (0=alone, 1=sender, 2=recv), 4..8: col rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    //  9: row_role (0=alone, 1=sender, 2=recv), 10..14: row rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t cx = get_arg_val<uint32_t>(2);
    const uint32_t col_role = get_arg_val<uint32_t>(3);
    const uint32_t row_role = get_arg_val<uint32_t>(9);

    constexpr uint32_t cb_wo = tt::CBIndex::c_0;
    constexpr uint32_t cb_w1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_w2 = tt::CBIndex::c_2;
    constexpr uint32_t cb_w3 = tt::CBIndex::c_3;
    constexpr uint32_t cb_o = tt::CBIndex::c_4;
    constexpr uint32_t cb_g = tt::CBIndex::c_5;
    constexpr uint32_t cb_s_in = tt::CBIndex::c_6;
    constexpr uint32_t cb_smid_row = tt::CBIndex::c_7;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
    constexpr uint32_t cb_beta = tt::CBIndex::c_9;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;
    constexpr uint32_t cb_peer_part = tt::CBIndex::c_20;

    // 1. Local constants
    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS;
    cb_push_back(cb_eps, 1);

    // 2. Column-resident weights + gamma/beta (1D col mcast on sems 0, 1)
    const uint32_t tb = get_tile_size(cb_o);
    const uint32_t t_wo = get_tile_size(cb_wo);
    const uint32_t t_w1 = get_tile_size(cb_w1);
    const uint32_t t_w2 = get_tile_size(cb_w2);
    const uint32_t t_w3 = get_tile_size(cb_w3);

    cb_reserve_back(cb_wo, HPT);
    cb_reserve_back(cb_gamma, CT);
    cb_reserve_back(cb_beta, CT);
    cb_reserve_back(cb_w1, CT * HC);
    cb_reserve_back(cb_w2, CT * HC);
    cb_reserve_back(cb_w3, HC * CT);
    const uint32_t a_wo = get_write_ptr(cb_wo);
    const uint32_t a_gm = get_write_ptr(cb_gamma);
    const uint32_t a_bt = get_write_ptr(cb_beta);
    const uint32_t a_w1 = get_write_ptr(cb_w1);
    const uint32_t a_w2 = get_write_ptr(cb_w2);
    const uint32_t a_w3 = get_write_ptr(cb_w3);

    if (col_role != 2) {
        for (uint32_t k = 0; k < HPT; ++k) noc_async_read_page(k * CT + cx, wo_acc, a_wo + k * t_wo);
        for (uint32_t k = 0; k < CT; ++k) noc_async_read_page(k, gm_acc, a_gm + k * tb);
        for (uint32_t k = 0; k < CT; ++k) noc_async_read_page(k, bt_acc, a_bt + k * tb);
        uint32_t d1 = a_w1, d2 = a_w2;
        const uint32_t h0 = cx * HC;
        for (uint32_t k = 0; k < CT; ++k) {
            const uint32_t base = k * HT + h0;
            for (uint32_t j = 0; j < HC; ++j, d1 += t_w1, d2 += t_w2) {
                noc_async_read_page(base + j, w1_acc, d1);
                noc_async_read_page(base + j, w2_acc, d2);
            }
        }
        uint32_t d3 = a_w3;
        const uint32_t w3_base = h0 * CT;
        for (uint32_t p = 0; p < HC * CT; ++p, d3 += t_w3) {
            noc_async_read_page(w3_base + p, w3_acc, d3);
        }
        noc_async_read_barrier();
        if (col_role == 1) {
            const uint32_t x0 = get_arg_val<uint32_t>(4), y0 = get_arg_val<uint32_t>(5);
            const uint32_t x1 = get_arg_val<uint32_t>(6), y1 = get_arg_val<uint32_t>(7);
            const uint32_t nd = get_arg_val<uint32_t>(8);
            const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                              : get_noc_multicast_addr(x1, y1, x0, y0, 0);
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
            volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
            noc_semaphore_wait(ready, nd);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast(a_wo, m | a_wo, HPT * t_wo, nd, false);
            noc_async_write_multicast(a_gm, m | a_gm, CT * tb, nd, false);
            noc_async_write_multicast(a_bt, m | a_bt, CT * tb, nd, false);
            noc_async_write_multicast(a_w1, m | a_w1, CT * HC * t_w1, nd, false);
            noc_async_write_multicast(a_w2, m | a_w2, CT * HC * t_w2, nd, false);
            noc_async_write_multicast(a_w3, m | a_w3, HC * CT * t_w3, nd, false);
            *valid = 1;
            noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), nd);
            noc_async_write_barrier();
        }
    } else {
        weight_mcast::receive_from<0, 1>(get_arg_val<uint32_t>(4));
    }
    cb_push_back(cb_wo, HPT);
    cb_push_back(cb_gamma, CT);
    cb_push_back(cb_beta, CT);
    cb_push_back(cb_w1, CT * HC);
    cb_push_back(cb_w2, CT * HC);
    cb_push_back(cb_w3, HC * CT);

    // 3. Setup row mcast (o, g on sems 2, 3) and peer sync semaphores (4..7)
    volatile tt_l1_ptr uint32_t* og_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* og_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* peer_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* own_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* peer_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    volatile tt_l1_ptr uint32_t* own_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));

    uint64_t row_m = 0;
    uint32_t row_nd = 0;
    uint64_t row_sender_ready = 0;
    if (row_role == 1) {
        const uint32_t x0 = get_arg_val<uint32_t>(10), y0 = get_arg_val<uint32_t>(11);
        const uint32_t x1 = get_arg_val<uint32_t>(12), y1 = get_arg_val<uint32_t>(13);
        row_nd = get_arg_val<uint32_t>(14);
        row_m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                               : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    } else if (row_role == 2) {
        const uint32_t sxy = get_arg_val<uint32_t>(10);
        row_sender_ready = get_noc_addr(sxy >> 16, sxy & 0xffff, get_semaphore(2));
    }

    for (uint32_t r = 0; r < nr; ++r) {
        const uint32_t row_idx = r0 + r;

        // Read core's own residual s[row_idx, cx] + row-mcast o[row_idx], g[row_idx]
        cb_reserve_back(cb_s_in, 1);
        noc_async_read_page(row_idx * CT + cx, s_acc, get_write_ptr(cb_s_in));

        cb_reserve_back(cb_o, HPT);
        cb_reserve_back(cb_g, HPT);
        const uint32_t oa = get_write_ptr(cb_o);
        const uint32_t ga = get_write_ptr(cb_g);
        if (row_role != 2) {
            const uint32_t og_base = row_idx * HPT;
            for (uint32_t k = 0; k < HPT; ++k) noc_async_read_page(og_base + k, o_acc, oa + k * tb);
            for (uint32_t k = 0; k < HPT; ++k) noc_async_read_page(og_base + k, g_acc, ga + k * tb);
            noc_async_read_barrier();
            if (row_role == 1) {
                noc_semaphore_wait_min(og_ready, (r + 1) * row_nd);
                noc_async_write_multicast(oa, row_m | oa, HPT * tb, row_nd, false);
                noc_async_write_multicast(ga, row_m | ga, HPT * tb, row_nd, false);
                *og_valid = r + 1;
                noc_semaphore_set_multicast(get_semaphore(3), row_m | get_semaphore(3), row_nd);
                noc_async_write_barrier();
            }
        } else {
            noc_async_read_barrier();
            noc_semaphore_inc(row_sender_ready, 1);
            noc_semaphore_wait_min(og_valid, r + 1);
        }
        cb_push_back(cb_s_in, 1);
        cb_push_back(cb_o, HPT);
        cb_push_back(cb_g, HPT);

        // Wait for all-gathered s_mid[row_idx, 0..CT-1]
        cb_reserve_back(cb_smid_row, CT);
        noc_semaphore_wait_min(peer_smid, (r + 1) * (CT - 1));
        while (*own_smid < r + 1) {
        }
        cb_push_back(cb_smid_row, CT);

        // Wait for reduce-scattered fp32 partials[row_idx, 0..CT-1] for output col cx
        cb_reserve_back(cb_peer_part, CT);
        noc_semaphore_wait_min(peer_part, (r + 1) * (CT - 1));
        while (*own_part < r + 1) {
        }
        cb_push_back(cb_peer_part, CT);
    }
}
