// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t K_WIN = get_compile_time_arg_val(1);
    constexpr uint32_t LEAD_T = get_compile_time_arg_val(2);
    constexpr bool MCAST = get_compile_time_arg_val(3);

    constexpr auto qkv_args = TensorAccessorArgs<4>();
    constexpr auto g_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto qb_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    // Common args: 0=qkv, 1=g, 2=w_qkvg, 3=qb_rep, 4..9=mcast(x0,y0,x1,y1,ncores,s0_xy)
    const auto oqkv = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto og = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto aw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2));
    const auto aqb = TensorAccessor(qb_args, get_common_arg_val<uint32_t>(3));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t z_start = get_arg_val<uint32_t>(2);
    const uint32_t z_count = get_arg_val<uint32_t>(3);
    const uint32_t sender_id = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_qb = tt::CBIndex::c_1;
    constexpr uint32_t cb_qkv = tt::CBIndex::c_16;
    constexpr uint32_t cb_g = tt::CBIndex::c_17;
    constexpr uint32_t cb_zero = tt::CBIndex::c_26;
    constexpr uint32_t TB = 2048;
#ifndef W_TB
#define W_TB 2048
#endif
    constexpr uint32_t WT_B = W_TB;
    constexpr uint32_t W_TILES = KT * 4 * KT; // 64
    constexpr uint32_t HALF_W = W_TILES / 2;  // 32
    constexpr uint32_t QKV_T = 3 * KT;
    constexpr uint32_t F_T = K_WIN + 2 * LEAD_T;

    // 2-sender parallel DRAM read + chained NOC-1 multicast for w_qkvg (128 KB) + qb_rep (8 KB)
    cb_reserve_back(cb_w, W_TILES);
    cb_reserve_back(cb_qb, KT);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    const uint32_t qb_ptr = get_write_ptr(cb_qb);

    if constexpr (MCAST) {
        const uint32_t x0 = get_common_arg_val<uint32_t>(4), y0 = get_common_arg_val<uint32_t>(5);
        const uint32_t x1 = get_common_arg_val<uint32_t>(6), y1 = get_common_arg_val<uint32_t>(7);
        const uint32_t ncores = get_common_arg_val<uint32_t>(8);
        const uint32_t s0_xy = get_common_arg_val<uint32_t>(9);
        const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                          : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
        volatile tt_l1_ptr uint32_t* v0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
        volatile tt_l1_ptr uint32_t* v1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));

        if (sender_id != 0) {
            noc_semaphore_inc(get_noc_addr(s0_xy >> 16, s0_xy & 0xffff, get_semaphore(0)), 1);
        }
        if (sender_id == 0) {
            for (uint32_t t = 0; t < HALF_W; ++t) noc_async_read_page(t, aw, w_ptr + t * WT_B);
            noc_async_read_barrier();
            noc_semaphore_wait(ready, ncores - 1);
            noc_semaphore_set(ready, 0);
            noc_async_write_multicast(w_ptr, m | w_ptr, HALF_W * WT_B, ncores - 1, true);
            *v0 = 1;
            noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), ncores - 1);
            noc_async_write_barrier();
            noc_semaphore_wait(v1, 1);
        } else if (sender_id == 1) {
            const uint32_t p1 = w_ptr + HALF_W * WT_B;
            for (uint32_t t = HALF_W; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * WT_B);
            for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, aqb, qb_ptr + t * TB);
            noc_async_read_barrier();
            noc_semaphore_wait(v0, 1);
            noc_async_write_multicast(p1, m | p1, HALF_W * WT_B, ncores - 1, false);
            noc_async_write_multicast(qb_ptr, m | qb_ptr, KT * TB, ncores - 1, true);
            *v1 = 1;
            noc_semaphore_set_multicast(get_semaphore(2), m | get_semaphore(2), ncores - 1);
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait(v0, 1);
            noc_semaphore_wait(v1, 1);
        }
        noc_semaphore_set(v0, 0);
        noc_semaphore_set(v1, 0);
    } else {
        for (uint32_t t = 0; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * WT_B);
        for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, aqb, qb_ptr + t * TB);
        noc_async_read_barrier();
    }
    cb_push_back(cb_w, W_TILES);
    cb_push_back(cb_qb, KT);

    if (z_count > 0) {
        cb_reserve_back(cb_zero, 1);
        const uint32_t zp = get_write_ptr(cb_zero);
        uint32_t* p = reinterpret_cast<uint32_t*>(zp);
        for (uint32_t i = 0; i < TB / 4; ++i) p[i] = 0;
        for (uint32_t zi = z_start; zi < z_start + z_count; ++zi) {
            const uint32_t b = zi / (2 * LEAD_T);
            const uint32_t rem = zi % (2 * LEAD_T);
            const uint32_t frow = (rem < LEAD_T) ? rem : (LEAD_T + K_WIN + (rem - LEAD_T));
            const uint32_t page_base = (b * F_T + frow) * QKV_T;
            for (uint32_t c = 0; c < QKV_T; ++c) {
                noc_async_write_page(page_base + c, oqkv, zp);
            }
        }
        noc_async_writes_flushed();
        cb_push_back(cb_zero, 1);
    }

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t b = r / K_WIN;
        const uint32_t k = r % K_WIN;
        const uint32_t qkv_base = (b * F_T + LEAD_T + k) * QKV_T;
        cb_wait_front(cb_qkv, QKV_T);
        uint32_t pq = get_read_ptr(cb_qkv);
        for (uint32_t c = 0; c < QKV_T; ++c, pq += TB) {
            noc_async_write_page(qkv_base + c, oqkv, pq);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_qkv, QKV_T);

        const uint32_t g_base = r * KT;
        cb_wait_front(cb_g, KT);
        uint32_t pg = get_read_ptr(cb_g);
        for (uint32_t c = 0; c < KT; ++c, pg += TB) {
            noc_async_write_page(g_base + c, og, pg);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_g, KT);
    }
    noc_async_write_barrier();
}
