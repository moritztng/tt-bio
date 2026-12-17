// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_ln_qkvg reader (tt_bio/s_track_fused.py):
//   Grid (GX, GY_USE), row batching B <= B_MAX (=2):
//     - Stage 1 (immediate): batch 0 s[r0..r0+B0-1] row-multicasted from cx==0 AND gamma/beta split-read across
//       all GY_USE rows (sem 0 -> 1*(GY-1)) -> compute starts layer_norm_batch(B0) immediately!
//     - Stage 2 (overlapped with LN): w_qkv/w_g (+ optional b_qkv) split-read across all GY_USE rows (96 readers)
//       and 1D col-multicasted (sem 0 -> 2*(GY-1)).
//     - Semaphores: 0: monotonic col split-read done, 1: r_ready (batch >= 1), 2: r_valid.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "col_split.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t HPT = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);
    constexpr uint32_t EPS = get_compile_time_arg_val(3);
    constexpr uint32_t GY = get_compile_time_arg_val(4);
    constexpr uint32_t B_MAX = get_compile_time_arg_val(5);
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
    //  0: r0, 1: nr, 2: is_g, 3: n0, 4: nc, 5: has_bias, 6: cy
    //  7: row_role (0=alone, 1=sender, 2=recv), 8..12: row rect (x0,y0,x1,y1,ndest) or (sender_xy,0,0,0,0)
    // 13..: ColSplit args (10 + GY ints)
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_g = get_arg_val<uint32_t>(2);
    const uint32_t n0 = get_arg_val<uint32_t>(3);
    const uint32_t nc = get_arg_val<uint32_t>(4);
    const uint32_t has_bias = get_arg_val<uint32_t>(5);
    const uint32_t cy = get_arg_val<uint32_t>(6);
    const uint32_t row_role = get_arg_val<uint32_t>(7);

    s_track::ColSplit cs;
    cs.init(13, cy, GY);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_b = tt::CBIndex::c_3;
    constexpr uint32_t cb_x = tt::CBIndex::c_7;
    constexpr uint32_t cb_gamma = tt::CBIndex::c_8;
    constexpr uint32_t cb_beta = tt::CBIndex::c_9;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_10;
    constexpr uint32_t cb_eps = tt::CBIndex::c_11;

    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) ep[i] = EPS;
    cb_push_back(cb_eps, 1);

    const uint32_t tb = get_tile_size(cb_x);
    const uint32_t wb = get_tile_size(cb_w);

    volatile tt_l1_ptr uint32_t* r_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* r_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    uint64_t row_m = 0;
    uint32_t row_nd = 0;
    uint64_t row_sender_ready = 0;
    if (row_role == 1) {
        const uint32_t x0 = get_arg_val<uint32_t>(8), y0 = get_arg_val<uint32_t>(9);
        const uint32_t x1 = get_arg_val<uint32_t>(10), y1 = get_arg_val<uint32_t>(11);
        row_nd = get_arg_val<uint32_t>(12);
        row_m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                               : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    } else if (row_role == 2) {
        const uint32_t sxy = get_arg_val<uint32_t>(8);
        row_sender_ready = get_noc_addr(sxy >> 16, sxy & 0xffff, get_semaphore(1));
    }

    auto read_batch_x = [&](uint32_t b_idx, uint32_t rb0, uint32_t B) {
        const uint32_t nx = B * KT;
        cb_reserve_back(cb_x, nx);
        const uint32_t xa = get_write_ptr(cb_x);
        if (row_role != 2) {
            const uint32_t page0 = rb0 * KT;
            for (uint32_t k = 0; k < nx; ++k) noc_async_read_page(page0 + k, s_acc, xa + k * tb);
            noc_async_read_barrier();
            if (row_role == 1) {
                if (b_idx > 0) noc_semaphore_wait_min(r_ready, b_idx * row_nd);
                noc_async_write_multicast(xa, row_m | xa, nx * tb, row_nd, false);
                *r_valid = b_idx + 1;
                noc_semaphore_set_multicast(get_semaphore(2), row_m | get_semaphore(2), row_nd);
                noc_async_write_barrier();
            }
        } else {
            if (b_idx > 0) noc_semaphore_inc(row_sender_ready, 1);
            noc_semaphore_wait_min(r_valid, b_idx + 1);
        }
        cb_push_back(cb_x, nx);
    };

    // 1. Batch 0 x + gamma/beta split-read -> compute starts layer_norm_batch immediately
    const uint32_t B0 = (nr < B_MAX) ? nr : B_MAX;
    read_batch_x(0, r0, B0);

    cb_reserve_back(cb_gamma, KT);
    cb_reserve_back(cb_beta, KT);
    const uint32_t ga = get_write_ptr(cb_gamma);
    const uint32_t ba = get_write_ptr(cb_beta);
    {
        uint32_t g0, g1;
        cs.slice(KT, g0, g1);
        for (uint32_t k = g0; k < g1; ++k) {
            noc_async_read_page(k, g_acc, ga + k * tb);
            noc_async_read_page(k, b_acc, ba + k * tb);
        }
        noc_async_read_barrier();
        cs.send_region(ga + g0 * tb, (g1 - g0) * tb);
        cs.send_region(ba + g0 * tb, (g1 - g0) * tb);
        cs.signal_and_wait(0, 1);
    }
    cb_push_back(cb_gamma, KT);
    cb_push_back(cb_beta, KT);

    // 2. Weights (+ optional bias) split-read across all GY rows (overlapped with batch 0 LN!)
    const uint32_t nw_tiles = KT * nc;
    cb_reserve_back(cb_w, nw_tiles);
    const uint32_t wa = get_write_ptr(cb_w);
    uint32_t bia = 0;
    if (has_bias) {
        cb_reserve_back(cb_b, nc);
        bia = get_write_ptr(cb_b);
    }
    {
        uint32_t w0, w1e;
        cs.slice(nw_tiles, w0, w1e);
        const uint32_t stride = is_g ? HPT : (3 * HPT);
        for (uint32_t p = w0; p < w1e; ++p) {
            const uint32_t k = p / nc;
            const uint32_t j = p - k * nc;
            if (is_g) noc_async_read_page(k * stride + n0 + j, wg_acc, wa + p * wb);
            else noc_async_read_page(k * stride + n0 + j, wqkv_acc, wa + p * wb);
        }
        if (has_bias && cy == 0) {
            for (uint32_t j = 0; j < nc; ++j) noc_async_read_page(n0 + j, bqkv_acc, bia + j * tb);
        }
        noc_async_read_barrier();
        cs.send_region(wa + w0 * wb, (w1e - w0) * wb);
        if (has_bias && cy == 0) cs.send_region(bia, nc * tb);
        cs.signal_and_wait(0, 2);
    }
    cb_push_back(cb_w, nw_tiles);
    if (has_bias) cb_push_back(cb_b, nc);

    // 3. Remaining batches (S=768, 1024)
    uint32_t b_idx = 1;
    for (uint32_t r = B0; r < nr; r += B_MAX, ++b_idx) {
        const uint32_t B = (nr - r < B_MAX) ? (nr - r) : B_MAX;
        read_batch_x(b_idx, r0 + r, B);
    }
}
