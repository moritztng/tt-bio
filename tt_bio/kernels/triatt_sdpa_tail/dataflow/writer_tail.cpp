// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer (NOC_1) for triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// Responsibilities per core (group, head h = nq):
// 1. Startup: load Wo[:, n=h] (16 bf16 tiles = 32 KB) once into cb_wo (c_11); snapshot y_all_base
//    (the L1 base address of cb_y_all, identical on all 16 cores of the group).
// 2. Per batch row nb (overlapped with SDPA compute):
//    - Prefetch g[nb+1, h, q_chunk] into cb_gate_in (c_12) for sdpa_standard's GATE_EPILOGUE.
//    - Wait for compute's y_local = o * sigmoid(g) in cb_out (c_16).
//    - Barrier 1 (ready_sem >= iter * 15): guarantees all 16 cores finished SDPA and popped c_24.
//    - Multicast y_local into y_all_base + h * Sq_chunk_t * tile_bytes on all 16 cores (including self).
//    - noc_async_write_barrier(); pop cb_out; Barrier 2 (arrived_sem >= iter * 15).
//    - Push cb_z_in (c_13) to wake compute's Wo + residual stage (z_in[nb] was already prefetched).
//    - While compute runs Wo + residual, prefetch z_in[nb+1] into slot 1 of cb_z_in (held until nb+1's Barrier 2).
//    - Drain cb_z_out (c_17):
//      * ZT_OUT == 0: write valid_q_tiles pages to z_out[nb, q_chunk, h].
//      * ZT_OUT == 1: every R=8 batch rows, shuffle the 8 rows per j-tile into t_cb (c_19, 8 tiles = 16 KB)
//        and write 32 * 2 half-face strips (256 B each) to z_out[(j)*Bt + bt, h] (z^T layout).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr uint32_t Bt = get_compile_time_arg_val(3);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(4);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(5);
    constexpr uint32_t g_stride_t = get_compile_time_arg_val(6);  // St + 1 if head-pitched, else St
    constexpr uint32_t ZT_OUT = get_compile_time_arg_val(7);
    constexpr uint32_t READY_SEM_ID = get_compile_time_arg_val(8);
    constexpr uint32_t ARRIVED_SEM_ID = get_compile_time_arg_val(9);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(10);

    constexpr auto wo_args = TensorAccessorArgs<11>();
    constexpr auto g_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto zin_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto zout_args = TensorAccessorArgs<zin_args.next_compile_time_args_offset()>();

    const uint32_t wo_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t zin_addr = get_arg_val<uint32_t>(2);
    const uint32_t zout_addr = get_arg_val<uint32_t>(3);
    const uint32_t local_batch_start = get_arg_val<uint32_t>(4);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(5);
    const uint32_t nq = get_arg_val<uint32_t>(6);
    const uint32_t local_q_start = get_arg_val<uint32_t>(7);
    const uint32_t valid_q_tiles = get_arg_val<uint32_t>(8);

    if (local_batch_start >= local_batch_end || valid_q_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_wo = tt::CBIndex::c_11;
    constexpr uint32_t cb_gate_in = tt::CBIndex::c_12;
    constexpr uint32_t cb_z_in = tt::CBIndex::c_13;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_z_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_t_scratch = tt::CBIndex::c_19;

    constexpr uint32_t qk_chunk_tiles = Sq_chunk_t * Sk_chunk_t;
    constexpr bool reuse_qk_im = qk_chunk_tiles >= (NQH * Sq_chunk_t);
    constexpr uint32_t cb_y_all = reuse_qk_im ? tt::CBIndex::c_24 : tt::CBIndex::c_18;

    const auto wo_acc = TensorAccessor(wo_args, wo_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto zin_acc = TensorAccessor(zin_args, zin_addr);
    const auto zout_acc = TensorAccessor(zout_args, zout_addr);

    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t q0 = local_q_start * Sq_chunk_t;

    // Generate the two constant scalar tiles SDPA compute waits on (c_5, c_7).
    generate_reduce_scaler(tt::CBIndex::c_5, identity_scalar_packed);
    generate_bcast_col_scalar(tt::CBIndex::c_7, identity_scalar_packed);

    // Snapshot cb_y_all's L1 base address before compute touches c_24.
    const uint32_t y_all_base = get_write_ptr(cb_y_all);
    const uint32_t y_slot_dst = y_all_base + nq * Sq_chunk_t * tb;
    const uint32_t t_base = ZT_OUT ? get_write_ptr(cb_t_scratch) : 0;

    const uint32_t ready_sem_addr = get_semaphore(READY_SEM_ID);
    const uint32_t arrived_sem_addr = get_semaphore(ARRIVED_SEM_ID);
    volatile tt_l1_ptr uint32_t* ready_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    volatile tt_l1_ptr uint32_t* arrived_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived_sem_addr);

    // Peers arrive in staggered cyclic order (nq+1)%16 .. (nq+15)%16 so every unicast step
    // is a bijection across the 16 head cores with zero destination hotspot.
    constexpr uint32_t NPEERS = NQH - 1;
    uint64_t peer_ready[NPEERS];
    uint64_t peer_arrived[NPEERS];
    uint64_t peer_y_dst[NPEERS];
    for (uint32_t p = 0; p < NPEERS; ++p) {
        const uint32_t px = get_arg_val<uint32_t>(9 + 2 * p);
        const uint32_t py = get_arg_val<uint32_t>(9 + 2 * p + 1);
        peer_ready[p] = get_noc_addr(px, py, ready_sem_addr);
        peer_arrived[p] = get_noc_addr(px, py, arrived_sem_addr);
        peer_y_dst[p] = get_noc_addr(px, py, y_slot_dst);
    }

    // 1. Load Wo[:, n=h] once into cb_wo.
    cb_reserve_back(cb_wo, NQH);
    {
        uint32_t wp = get_write_ptr(cb_wo);
        for (uint32_t k = 0; k < NQH; ++k, wp += tb) {
            noc_async_read_page(k * NQH + nq, wo_acc, wp);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_wo, NQH);

    auto read_g = [&](uint32_t nb) {
#if !(TAIL_ABL & 4)
        cb_reserve_back(cb_gate_in, Sq_chunk_t);
        uint32_t gp = get_write_ptr(cb_gate_in);
        const uint32_t g_base = (nb * NQH + nq) * g_stride_t + q0;
        for (uint32_t m = 0; m < Sq_chunk_t; ++m, gp += tb) {
            const uint32_t gm = m < valid_q_tiles ? m : 0;
            noc_async_read_page(g_base + gm, g_acc, gp);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate_in, Sq_chunk_t);
#else
        (void)nb;
#endif
    };

    auto read_zin_hold = [&](uint32_t nb) {
        cb_reserve_back(cb_z_in, Sq_chunk_t);
#if !(TAIL_ABL & 8)
        uint32_t zp = get_write_ptr(cb_z_in);
        const uint32_t z_row = (nb * St + q0) * NQH + nq;
        for (uint32_t m = 0; m < Sq_chunk_t; ++m, zp += tb) {
            const uint32_t zm = m < valid_q_tiles ? m : 0;
            noc_async_read_page(z_row + zm * NQH, zin_acc, zp);
        }
        noc_async_read_barrier();
#else
        (void)nb;
#endif
        // Deliberately do NOT push cb_z_in yet: pushed after Barrier 2 to signal both z_in and cb_y_all.
    };

    // Prefetch batch row 0 before entering the loop.
    read_g(local_batch_start);
    read_zin_hold(local_batch_start);

    constexpr uint32_t R = 8;
    constexpr uint32_t ROW = 16 * 2;
    constexpr uint32_t FACE = 16 * ROW;
    constexpr uint32_t SEG = R * ROW;  // 256 B per half-face strip

    uint32_t iter_num = 0;
    for (uint32_t nb = local_batch_start; nb < local_batch_end; ++nb) {
        ++iter_num;

        // Prefetch next row's gate into slot 1 of cb_gate_in while SDPA runs on row nb.
        if (nb + 1 < local_batch_end) {
            read_g(nb + 1);
        }

        // Wait for compute's y_local = o * sigmoid(g) in cb_out.
        cb_wait_front(cb_out, Sq_chunk_t);

#if !(TAIL_ABL & 2)
        const uint32_t src = get_read_ptr(cb_out);
        const uint32_t y_bytes = valid_q_tiles * tb;

        // Our own c_24 is already free (compute popped it before pushing cb_out); start self-copy
        // before Barrier 1 so it overlaps with peer arrival.
#if !(TAIL_ABL & 16)
        noc_async_write(src, get_noc_addr(y_slot_dst), y_bytes);
#endif

        // Barrier 1: all 16 head cores have finished SDPA(nb) and popped c_24.
        for (uint32_t p = 0; p < NPEERS; ++p) {
            noc_semaphore_inc(peer_ready[p], 1);
        }
        noc_semaphore_wait_min(ready_sem_ptr, iter_num * NPEERS);

#if !(TAIL_ABL & 16)
        // Staggered unicast all-gather into slot h of cb_y_all on the 15 peers.
        for (uint32_t p = 0; p < NPEERS; ++p) {
            noc_async_write(src, peer_y_dst[p], y_bytes);
        }
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out, Sq_chunk_t);

        // Barrier 2: all 16 heads' y_local have landed in cb_y_all.
        for (uint32_t p = 0; p < NPEERS; ++p) {
            noc_semaphore_inc(peer_arrived[p], 1);
        }
        noc_semaphore_wait_min(arrived_sem_ptr, iter_num * NPEERS);
#else
        cb_pop_front(cb_out, Sq_chunk_t);
#endif

        // Wake compute for y_all @ Wo[:, h] + z_in[nb].
        cb_push_back(cb_z_in, Sq_chunk_t);

        // While compute runs Wo + residual on row nb, prefetch z_in[nb+1] into slot 1 of cb_z_in.
        if (nb + 1 < local_batch_end) {
            read_zin_hold(nb + 1);
        }

        if constexpr (ZT_OUT == 0) {
            cb_wait_front(cb_z_out, Sq_chunk_t);
#if !(TAIL_ABL & 8)
            uint32_t op = get_read_ptr(cb_z_out);
            const uint32_t z_row = (nb * St + q0) * NQH + nq;
            for (uint32_t m = 0; m < valid_q_tiles; ++m, op += tb) {
                noc_async_write_page(z_row + m * NQH, zout_acc, op);
            }
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
        } else {
            cb_wait_front(cb_z_out, Sq_chunk_t);
            const uint32_t r = (iter_num - 1) & (R - 1);
#if !(TAIL_ABL & 8)
            const uint32_t row_base = get_read_ptr(cb_z_out);
            for (uint32_t m = 0; m < valid_q_tiles; ++m) {
                const uint32_t src_tile = row_base + m * tb;
                const uint32_t dst_m = t_base + m * (32 * 2 * SEG) + r * ROW;
                for (uint32_t q = 0; q < 32; ++q) {
                    const uint32_t s_addr = src_tile + ((q >> 4) * 2) * FACE + (q & 15) * ROW;
                    const uint32_t d_addr = dst_m + q * (2 * SEG);
                    const volatile tt_l1_ptr uint32_t* s0 =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(s_addr);
                    const volatile tt_l1_ptr uint32_t* s1 =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(s_addr + FACE);
                    volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr);
                    volatile tt_l1_ptr uint32_t* d1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d_addr + SEG);
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; ++w) {
                        d0[w] = s0[w];
                        d1[w] = s1[w];
                    }
                }
            }
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
            if (r == R - 1) {
#if !(TAIL_ABL & 8)
                const uint32_t b0 = nb + 1 - R;  // multiple of 8
                const uint32_t bt = b0 / 32;
                const uint32_t r0 = b0 % 32;
                const uint32_t off = ((r0 >> 4) * 2) * FACE + (r0 & 15) * ROW;
                for (uint32_t m = 0; m < valid_q_tiles; ++m) {
                    const uint32_t st = q0 + m;
                    const uint32_t dst_m = t_base + m * (32 * 2 * SEG);
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint64_t far = zout_acc.get_noc_addr(((st * 32 + q) * Bt + bt) * NQH + nq);
                        const uint32_t sq = dst_m + q * (2 * SEG);
                        noc_async_write(sq, far + off, SEG);
                        noc_async_write(sq + SEG, far + off + FACE, SEG);
                    }
                }
                noc_async_writes_flushed();
#endif
            }
        }
    }
    noc_async_write_barrier();
}
