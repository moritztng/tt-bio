// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid reader (tt_bio/s_track_fused.py):
//   Grid (CT=12, GY_USE), row batching B <= B_MAX (=2):
//     - Batch 0 (s_in, o, g) read & row-multicasted FIRST so compute starts Stage 1 immediately.
//     - All GY_USE rows split DRAM weight reads in parallel (96 readers) and 1D col-multicast in 3 stages:
//         Stage 1 (sem 0 -> 1*(GY-1)): W_o[:, cx] (16 tiles -> 2 tiles/core)
//         Stage 2 (sem 0 -> 2*(GY-1)): gamma, beta, w1[:, cx*HC..] (overlapped with compute Stage 1+2 + all-gather)
//         Stage 3 (sem 0 -> 3*(GY-1)): w2[:, cx*HC..], w3[cx*HC.., :] (overlapped with compute Stage 3 LN + 4a fc1)
//     - Semaphores:
//         0: monotonic col split-read done
//         1: og_ready (row mcast ready for batch >= 1), 2: og_valid (row mcast valid)
//         3: peer_smid, 4: own_smid (batched all-gather of s_mid)
//         5: peer_part, 6: own_part (batched reduce-scatter of fp32 fc3 partials)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "col_split.hpp"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t HPT = get_compile_time_arg_val(1);
    constexpr uint32_t HC = get_compile_time_arg_val(2);
    constexpr uint32_t HT = CT * HC;
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t EPS = get_compile_time_arg_val(4);
    constexpr uint32_t GY = get_compile_time_arg_val(5);
    constexpr uint32_t B_MAX = get_compile_time_arg_val(6);
    constexpr auto s_args = TensorAccessorArgs<7>();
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
    //  0: r0, 1: nr, 2: cx, 3: cy
    //  4: row_role (1=sender, 2=recv), 5..9: row rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    // 10..: ColSplit args (10 + GY ints)
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t cx = get_arg_val<uint32_t>(2);
    const uint32_t cy = get_arg_val<uint32_t>(3);
    const uint32_t row_role = get_arg_val<uint32_t>(4);

    s_track::ColSplit cs;
    cs.init(10, cy, GY);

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

    const uint32_t tb = get_tile_size(cb_o);
    const uint32_t t_wo = get_tile_size(cb_wo);
    const uint32_t t_w1 = get_tile_size(cb_w1);
    const uint32_t t_w2 = get_tile_size(cb_w2);
    const uint32_t t_w3 = get_tile_size(cb_w3);

    volatile tt_l1_ptr uint32_t* og_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* og_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* peer_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* own_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* peer_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* own_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));

    uint64_t row_m = 0;
    uint32_t row_nd = 0;
    uint64_t row_sender_ready = 0;
    if (row_role == 1) {
        const uint32_t x0 = get_arg_val<uint32_t>(5), y0 = get_arg_val<uint32_t>(6);
        const uint32_t x1 = get_arg_val<uint32_t>(7), y1 = get_arg_val<uint32_t>(8);
        row_nd = get_arg_val<uint32_t>(9);
        row_m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                               : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    } else if (row_role == 2) {
        const uint32_t sxy = get_arg_val<uint32_t>(5);
        row_sender_ready = get_noc_addr(sxy >> 16, sxy & 0xffff, get_semaphore(1));
    }

    auto read_batch_ogs = [&](uint32_t b_idx, uint32_t rb0, uint32_t B) {
        cb_reserve_back(cb_s_in, B);
        const uint32_t sa = get_write_ptr(cb_s_in);
        for (uint32_t i = 0; i < B; ++i) noc_async_read_page((rb0 + i) * CT + cx, s_acc, sa + i * tb);

        cb_reserve_back(cb_o, B * HPT);
        cb_reserve_back(cb_g, B * HPT);
        const uint32_t oa = get_write_ptr(cb_o);
        const uint32_t ga = get_write_ptr(cb_g);
        if (row_role != 2) {
            const uint32_t og_base = rb0 * HPT;
            const uint32_t n_og = B * HPT;
            for (uint32_t k = 0; k < n_og; ++k) noc_async_read_page(og_base + k, o_acc, oa + k * tb);
            for (uint32_t k = 0; k < n_og; ++k) noc_async_read_page(og_base + k, g_acc, ga + k * tb);
            noc_async_read_barrier();
            if (row_role == 1) {
                if (b_idx > 0) noc_semaphore_wait_min(og_ready, b_idx * row_nd);
                noc_async_write_multicast(oa, row_m | oa, n_og * tb, row_nd, false);
                noc_async_write_multicast(ga, row_m | ga, n_og * tb, row_nd, false);
                *og_valid = b_idx + 1;
                noc_semaphore_set_multicast(get_semaphore(2), row_m | get_semaphore(2), row_nd);
                noc_async_write_barrier();
            }
        } else {
            noc_async_read_barrier();
            if (b_idx > 0) noc_semaphore_inc(row_sender_ready, 1);
            noc_semaphore_wait_min(og_valid, b_idx + 1);
        }
        cb_push_back(cb_s_in, B);
        cb_push_back(cb_o, B * HPT);
        cb_push_back(cb_g, B * HPT);
    };

    const uint32_t B0 = (nr < B_MAX) ? nr : B_MAX;
    // 2. Batch 0 o, g, s_in FIRST -> compute starts Stage 1 (og = o * sigmoid(g)) immediately
    read_batch_ogs(0, r0, B0);

    // 3. Stage 1 weights: W_o[:, cx] split across all GY rows -> compute starts Stage 2 immediately
    cb_reserve_back(cb_wo, HPT);
    const uint32_t a_wo = get_write_ptr(cb_wo);
    {
        uint32_t t0, t1;
        cs.slice(HPT, t0, t1);
        for (uint32_t k = t0; k < t1; ++k) noc_async_read_page(k * CT + cx, wo_acc, a_wo + k * t_wo);
        noc_async_read_barrier();
        cs.send_region(a_wo + t0 * t_wo, (t1 - t0) * t_wo);
        cs.signal_and_wait(0, 1);
    }
    cb_push_back(cb_wo, HPT);

    // 4. Stage 2 weights: gamma, beta, w1 split across all GY rows (overlapped with Stage 1+2 + all-gather)
    cb_reserve_back(cb_gamma, CT);
    cb_reserve_back(cb_beta, CT);
    cb_reserve_back(cb_w1, CT * HC);
    const uint32_t a_gm = get_write_ptr(cb_gamma);
    const uint32_t a_bt = get_write_ptr(cb_beta);
    const uint32_t a_w1 = get_write_ptr(cb_w1);
    const uint32_t h0 = cx * HC;
    {
        uint32_t g0, g1, w0, w1e;
        cs.slice(CT, g0, g1);
        cs.slice(CT * HC, w0, w1e);
        for (uint32_t k = g0; k < g1; ++k) {
            noc_async_read_page(k, gm_acc, a_gm + k * tb);
            noc_async_read_page(k, bt_acc, a_bt + k * tb);
        }
        for (uint32_t p = w0; p < w1e; ++p) {
            const uint32_t k = p / HC;
            const uint32_t j = p - k * HC;
            noc_async_read_page(k * HT + h0 + j, w1_acc, a_w1 + p * t_w1);
        }
        noc_async_read_barrier();
        cs.send_region(a_gm + g0 * tb, (g1 - g0) * tb);
        cs.send_region(a_bt + g0 * tb, (g1 - g0) * tb);
        cs.send_region(a_w1 + w0 * t_w1, (w1e - w0) * t_w1);
        cs.signal_and_wait(0, 2);
    }
    cb_push_back(cb_gamma, CT);
    cb_push_back(cb_beta, CT);
    cb_push_back(cb_w1, CT * HC);

    // Release batch 0 all-gathered s_mid so compute starts Stage 3 (LN) + Stage 4a (fc1) immediately
    cb_reserve_back(cb_smid_row, B0 * CT);
    noc_semaphore_wait_min(peer_smid, CT - 1);
    while (*own_smid < 1) {
    }
    cb_push_back(cb_smid_row, B0 * CT);

    // 5. Stage 3 weights: w2, w3 split across all GY rows (overlapped with Stage 3 LN + 4a fc1)
    cb_reserve_back(cb_w2, CT * HC);
    cb_reserve_back(cb_w3, HC * CT);
    const uint32_t a_w2 = get_write_ptr(cb_w2);
    const uint32_t a_w3 = get_write_ptr(cb_w3);
    {
        uint32_t p0, p1;
        cs.slice(CT * HC, p0, p1);
        const uint32_t w3_base = h0 * CT;
        for (uint32_t p = p0; p < p1; ++p) {
            const uint32_t k = p / HC;
            const uint32_t j = p - k * HC;
            noc_async_read_page(k * HT + h0 + j, w2_acc, a_w2 + p * t_w2);
            noc_async_read_page(w3_base + p, w3_acc, a_w3 + p * t_w3);
        }
        noc_async_read_barrier();
        cs.send_region(a_w2 + p0 * t_w2, (p1 - p0) * t_w2);
        cs.send_region(a_w3 + p0 * t_w3, (p1 - p0) * t_w3);
        cs.signal_and_wait(0, 3);
    }
    cb_push_back(cb_w2, CT * HC);
    cb_push_back(cb_w3, HC * CT);

    // Release batch 0 reduce-scattered fp32 partials
    cb_reserve_back(cb_peer_part, B0 * CT);
    noc_semaphore_wait_min(peer_part, CT - 1);
    while (*own_part < 1) {
    }
    cb_push_back(cb_peer_part, B0 * CT);

    // 6. Remaining batches (S=768, 1024): all weights already resident in L1
    uint32_t b_idx = 1;
    for (uint32_t r = B0; r < nr; r += B_MAX, ++b_idx) {
        const uint32_t B = (nr - r < B_MAX) ? (nr - r) : B_MAX;
        read_batch_ogs(b_idx, r0 + r, B);

        cb_reserve_back(cb_smid_row, B * CT);
        noc_semaphore_wait_min(peer_smid, (b_idx + 1) * (CT - 1));
        while (*own_smid < b_idx + 1) {
        }
        cb_push_back(cb_smid_row, B * CT);

        cb_reserve_back(cb_peer_part, B * CT);
        noc_semaphore_wait_min(peer_part, (b_idx + 1) * (CT - 1));
        while (*own_part < b_idx + 1) {
        }
        cb_push_back(cb_peer_part, B * CT);
    }
}
