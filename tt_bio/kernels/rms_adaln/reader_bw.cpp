// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln backward reader (tt_bio/rms_adaln.py):
// Bank-staggered DRAM reads + optional P-way intra-row L1 semaphore reduction/broadcast for
// both rstd (barrier 1) and dot_rstd (barrier 2).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KT_LOCAL = get_compile_time_arg_val(1);
    constexpr uint32_t P_WAYS = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto d_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto d = TensorAccessor(d_args, get_common_arg_val<uint32_t>(1));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t k_start = get_arg_val<uint32_t>(2);
    const uint32_t p_idx = get_arg_val<uint32_t>(3);
    const uint32_t bshift = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_d = tt::CBIndex::c_1;
    constexpr uint32_t cb_g = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    constexpr uint32_t cb_rstd = tt::CBIndex::c_4;
    constexpr uint32_t cb_dot = tt::CBIndex::c_5;
    constexpr uint32_t cb_partial = tt::CBIndex::c_9;
    constexpr uint32_t cb_peer_in1 = tt::CBIndex::c_10;
    constexpr uint32_t cb_peer_in2 = tt::CBIndex::c_11;
    constexpr uint32_t cb_bcast_out = tt::CBIndex::c_12;

    const uint32_t tb_x = get_tile_size(cb_x);
    const uint32_t tb_d = get_tile_size(cb_d);
    const uint32_t tb_g = get_tile_size(cb_g);

    const uint32_t peer1_base = (P_WAYS > 1) ? get_write_ptr(cb_peer_in1) : 0;
    const uint32_t peer2_base = (P_WAYS > 1) ? get_write_ptr(cb_peer_in2) : 0;
    const uint32_t rstd_base = (P_WAYS > 1) ? get_write_ptr(cb_rstd) : 0;
    const uint32_t dot_base = (P_WAYS > 1) ? get_write_ptr(cb_dot) : 0;
    const uint32_t sem_red_addr = (P_WAYS > 1) ? get_semaphore(0) : 0;
    const uint32_t sem_bcast_addr = (P_WAYS > 1) ? get_semaphore(1) : 0;

    auto reduce_and_bcast = [&](uint32_t cb_peer_in, uint32_t peer_base, uint32_t cb_dst, uint32_t dst_base) {
        constexpr uint32_t F32_TB = 4096;
        if (p_idx > 0) {
            const uint32_t lx = get_arg_val<uint32_t>(5);
            const uint32_t ly = get_arg_val<uint32_t>(6);
            cb_wait_front(cb_partial, 1);
            noc_async_write(
                get_read_ptr(cb_partial),
                get_noc_addr(lx, ly, peer_base + (p_idx - 1) * F32_TB),
                F32_TB);
            noc_async_write_barrier();
            cb_pop_front(cb_partial, 1);
            noc_semaphore_inc(get_noc_addr(lx, ly, sem_red_addr), 1);

            cb_reserve_back(cb_dst, 1);
            auto* sb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
            noc_semaphore_wait(sb, 1);
            noc_semaphore_set(sb, 0);
            cb_push_back(cb_dst, 1);
        } else {
            cb_reserve_back(cb_peer_in, P_WAYS - 1);
            auto* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);
            noc_semaphore_wait(sr, P_WAYS - 1);
            noc_semaphore_set(sr, 0);
            cb_push_back(cb_peer_in, P_WAYS - 1);

            cb_wait_front(cb_bcast_out, 1);
            const uint32_t src_val = get_read_ptr(cb_bcast_out);
            for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                const uint32_t wx_q = get_arg_val<uint32_t>(5 + 2 * q);
                const uint32_t wy_q = get_arg_val<uint32_t>(6 + 2 * q);
                noc_async_write(src_val, get_noc_addr(wx_q, wy_q, dst_base), F32_TB);
            }
            noc_async_write_barrier();
            for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                const uint32_t wx_q = get_arg_val<uint32_t>(5 + 2 * q);
                const uint32_t wy_q = get_arg_val<uint32_t>(6 + 2 * q);
                noc_semaphore_inc(get_noc_addr(wx_q, wy_q, sem_bcast_addr), 1);
            }
            cb_pop_front(cb_bcast_out, 1);
        }
    };

    bool scaler_ready = false;
    for (uint32_t r = r0; r < r0 + nr; ++r) {
        const uint32_t row_base = r * KT + k_start;

        // 1. Land x first with bank stagger; hide 1/p2 scaler fill behind DRAM latency on row 0.
        cb_reserve_back(cb_x, KT_LOCAL);
        const uint32_t wx = get_write_ptr(cb_x);
        uint32_t j = bshift;
        for (uint32_t k = 0; k < KT_LOCAL; ++k) {
            noc_async_read_page(row_base + j, x, wx + j * tb_x);
            if (++j == KT_LOCAL) j = 0;
        }
        if (!scaler_ready) {
            cb_reserve_back(cb_scaler, 1);
            auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
            for (uint32_t i = 0; i < 512; ++i) {
                sp[i] = SCALER;
            }
            cb_push_back(cb_scaler, 1);
            scaler_ready = true;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT_LOCAL);

        // 2. Stream d and g_pre while compute runs x^2 + systolic reduction.
        cb_reserve_back(cb_d, KT_LOCAL);
        cb_reserve_back(cb_g, KT_LOCAL);
        const uint32_t wd = get_write_ptr(cb_d);
        const uint32_t wg = get_write_ptr(cb_g);
        j = bshift;
        for (uint32_t k = 0; k < KT_LOCAL; ++k) {
            noc_async_read_page(row_base + j, d, wd + j * tb_d);
            noc_async_read_page(row_base + j, g, wg + j * tb_g);
            if (++j == KT_LOCAL) j = 0;
        }
        noc_async_read_barrier();
        cb_push_back(cb_d, KT_LOCAL);
        cb_push_back(cb_g, KT_LOCAL);

        if constexpr (P_WAYS > 1) {
            reduce_and_bcast(cb_peer_in1, peer1_base, cb_rstd, rstd_base);
            reduce_and_bcast(cb_peer_in2, peer2_base, cb_dot, dot_base);
        }
    }
}
