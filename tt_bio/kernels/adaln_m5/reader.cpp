// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// adaln_m5 reader (tt_bio/adaln_m5.py): reads fp32 x [M, RH, KT] and reads the shared [1, RH, KT]
// scale and shift column windows ONCE per token row tile across all M samples.
//   MCAST=0: each core owns nr token row tiles and loops s = 0..M_LOOP-1, keeping scale/shift resident in L1.
//   MCAST=1: M-core strip per token row tile; core 0 reads scale/shift from DRAM and multicasts to M-1 peers
//            while all cores read x[s, r] and begin LayerNorm statistics in parallel.
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t RH = get_compile_time_arg_val(1);
    constexpr uint32_t M_LOOP = get_compile_time_arg_val(2);
    constexpr uint32_t MCAST = get_compile_time_arg_val(3);
    constexpr uint32_t S_G = get_compile_time_arg_val(4), RH_G = get_compile_time_arg_val(5);
    constexpr uint32_t S_B = get_compile_time_arg_val(6), RH_B = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto gm = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto bt = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
    const uint32_t off_g = get_common_arg_val<uint32_t>(3);
    const uint32_t off_b = get_common_arg_val<uint32_t>(4);

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t s0 = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_x = tt::CBIndex::c_0;
    constexpr uint32_t cb_g = tt::CBIndex::c_1;
    constexpr uint32_t cb_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_3;
    const uint32_t tb = get_tile_size(cb_x);

    // Exact 1.0f bf16 scaler; compute applies exact fp32 1/K via mul_unary_tile after reduce_tile.
    generate_reduce_scaler(cb_scaler, 0x3f803f80u);

    auto read_x_row = [&](uint32_t s, uint32_t r) {
        cb_reserve_back(cb_x, KT);
        uint32_t w = get_write_ptr(cb_x);
        const uint32_t p0 = (s * RH + r) * KT;
        for (uint32_t t = 0; t < KT; ++t, w += tb) {
            noc_async_read_page(p0 + t, x, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, KT);
    };

    auto read_gb_row = [&](uint32_t r) {
        uint32_t wg = get_write_ptr(cb_g);
        uint32_t wb = get_write_ptr(cb_b);
        const uint32_t pg = (r % RH_G) * S_G + off_g;
        const uint32_t pb = (r % RH_B) * S_B + off_b;
        for (uint32_t t = 0; t < KT; ++t, wg += tb, wb += tb) {
            noc_async_read_page(pg + t, gm, wg);
            noc_async_read_page(pb + t, bt, wb);
        }
        noc_async_read_barrier();
    };

    if constexpr (!MCAST) {
        for (uint32_t r = r0; r < r0 + nr; ++r) {
            // Land sample 0 first so compute starts LayerNorm immediately while scale/shift stream in.
            read_x_row(s0, r);
            cb_reserve_back(cb_g, KT);
            cb_reserve_back(cb_b, KT);
            read_gb_row(r);
            cb_push_back(cb_g, KT);
            cb_push_back(cb_b, KT);
            for (uint32_t s = 1; s < M_LOOP; ++s) {
                read_x_row(s0 + s, r);
            }
        }
    } else {
        const uint32_t role = get_arg_val<uint32_t>(3);
        const uint32_t mx0 = get_arg_val<uint32_t>(4);
        const uint32_t my0 = get_arg_val<uint32_t>(5);
        const uint32_t mx1 = get_arg_val<uint32_t>(6);
        const uint32_t my1 = get_arg_val<uint32_t>(7);
        const uint32_t n_peers = get_arg_val<uint32_t>(8);

        const uint32_t sender_sem_addr = get_semaphore(0);
        const uint32_t recv_sem_addr = get_semaphore(1);
        const uint32_t valid_sem_addr = get_semaphore(2);
        auto* sender_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_sem_addr);
        auto* recv_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(recv_sem_addr);

        const uint64_t mcast_base = (role == 0)
            ? ((noc_index == 0) ? get_noc_multicast_addr(mx0, my0, mx1, my1, 0)
                                : get_noc_multicast_addr(mx1, my1, mx0, my0, 0))
            : 0;
        const uint64_t inj_sender_sem = (role != 0) ? get_noc_addr(mx0, my0, sender_sem_addr) : 0;
        const uint32_t gb_bytes = KT * tb;

        for (uint32_t r = r0; r < r0 + nr; ++r) {
            // Every core lands its own x[s0, r] first so compute starts LayerNorm before scale/shift arrive.
            read_x_row(s0, r);
            cb_reserve_back(cb_g, KT);
            cb_reserve_back(cb_b, KT);
            if (role == 0) {
                read_gb_row(r);
                const uint32_t g_ptr = get_write_ptr(cb_g);
                const uint32_t b_ptr = get_write_ptr(cb_b);
                noc_semaphore_wait(sender_sem, n_peers);
                noc_semaphore_set(sender_sem, 0);
                noc_async_write_multicast(g_ptr, mcast_base | g_ptr, gb_bytes, n_peers, false);
                noc_async_write_multicast(b_ptr, mcast_base | b_ptr, gb_bytes, n_peers, true);
                noc_semaphore_set_multicast(valid_sem_addr, mcast_base | recv_sem_addr, n_peers, false);
                noc_async_write_barrier();
            } else {
                noc_semaphore_set(recv_sem, 0);
                noc_semaphore_inc(inj_sender_sem, 1);
                noc_semaphore_wait(recv_sem, 1);
            }
            cb_push_back(cb_g, KT);
            cb_push_back(cb_b, KT);
        }
    }
}
