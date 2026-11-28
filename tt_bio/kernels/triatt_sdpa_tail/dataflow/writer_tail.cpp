// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer (NOC_1) for triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// v3 1-row-lagged pipeline + 2-phase pair+ring all-gather (100% NOC_1, 1-hop ring):
// - cb_y_all is dedicated c_18 (never shares c_24), so while compute runs sdpa_standard(nb+1),
//   this writer all-gathers y_local(nb) across the 16 head cores of its 2x8 / 8x2 rectangle,
//   drains z_out(nb-1) to DRAM (plain or streaming R=8 z^T), and prefetches z_in(nb+1) + g(nb+2).
// - Head indexing inside each 2x8 (or 8x2) rectangle: h = ring_pos * 2 + pair_lane (r in 0..7, lane in 0..1).
//   * Phase 1 (pair exchange): 1 write of y_bytes between (r, 0) and (r, 1), assembling 2 contiguous head slots.
//   * Phase 2 (8-core ring along the 8-axis, 1-hop -Y/-X on NOC_1): 7 steps forwarding 2*Sq_chunk_t tiles
//     to ring_next = (r - 1) & 7. Zero inter-cluster link sharing on the 8-axis (~4x less ring traffic than
//     15-way unicast) and overlapped 100% behind sdpa_standard(nb+1).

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
    constexpr uint32_t ZT_R = get_compile_time_arg_val(8);        // 8 or 16 rows buffered for z^T
    constexpr uint32_t READY_SEM_ID = get_compile_time_arg_val(9);
    constexpr uint32_t PAIR_DONE_SEM_ID = get_compile_time_arg_val(10);
    constexpr uint32_t RING_DONE_SEM_ID = get_compile_time_arg_val(11);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(12);

    constexpr auto wo_args = TensorAccessorArgs<13>();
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
    const uint32_t pair_x = get_arg_val<uint32_t>(9);
    const uint32_t pair_y = get_arg_val<uint32_t>(10);
    const uint32_t prev_x = get_arg_val<uint32_t>(11);
    const uint32_t prev_y = get_arg_val<uint32_t>(12);
    const uint32_t next_x = get_arg_val<uint32_t>(13);
    const uint32_t next_y = get_arg_val<uint32_t>(14);

    if (local_batch_start >= local_batch_end || valid_q_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_wo = tt::CBIndex::c_11;
    constexpr uint32_t cb_gate_in = tt::CBIndex::c_12;
    constexpr uint32_t cb_z_in = tt::CBIndex::c_13;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_z_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_y_all = tt::CBIndex::c_18;
    constexpr uint32_t cb_t_scratch = tt::CBIndex::c_19;

    const auto wo_acc = TensorAccessor(wo_args, wo_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto zin_acc = TensorAccessor(zin_args, zin_addr);
    const auto zout_acc = TensorAccessor(zout_args, zout_addr);

    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t q0 = local_q_start * Sq_chunk_t;

    // Generate the two constant scalar tiles SDPA compute waits on (c_5, c_7).
    generate_reduce_scaler(tt::CBIndex::c_5, identity_scalar_packed);
    generate_bcast_col_scalar(tt::CBIndex::c_7, identity_scalar_packed);

    // Static L1 base address of dedicated cb_y_all (identical on all 16 cores of the group).
    const uint32_t y_all_base = get_write_ptr(cb_y_all);
    const uint32_t slot_stride = Sq_chunk_t * tb;
    const uint32_t pair_stride = 2 * slot_stride;
    const uint32_t y_slot_dst = y_all_base + nq * slot_stride;
    const uint32_t y_bytes = valid_q_tiles * tb;
    const uint32_t ring_pos = nq >> 1;
    const uint32_t t_base = ZT_OUT ? get_write_ptr(cb_t_scratch) : 0;

    const uint32_t ready_sem_addr = get_semaphore(READY_SEM_ID);
    const uint32_t pair_done_sem_addr = get_semaphore(PAIR_DONE_SEM_ID);
    const uint32_t ring_done_sem_addr = get_semaphore(RING_DONE_SEM_ID);
    volatile tt_l1_ptr uint32_t* ready_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_sem_addr);
    volatile tt_l1_ptr uint32_t* pair_done_sem_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pair_done_sem_addr);
    volatile tt_l1_ptr uint32_t* ring_done_sem_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring_done_sem_addr);

    const uint64_t pair_ready_noc = get_noc_addr(pair_x, pair_y, ready_sem_addr);
    const uint64_t prev_ready_noc = get_noc_addr(prev_x, prev_y, ready_sem_addr);
    const uint64_t pair_done_noc = get_noc_addr(pair_x, pair_y, pair_done_sem_addr);
    const uint64_t next_ring_done_noc = get_noc_addr(next_x, next_y, ring_done_sem_addr);
    const uint64_t pair_y_dst_noc = get_noc_addr(pair_x, pair_y, y_slot_dst);
    const uint64_t self_y_dst_noc = get_noc_addr(y_slot_dst);
    const uint64_t next_y_all_noc_base = get_noc_addr(next_x, next_y, y_all_base);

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

    // Combined single-barrier read of g(nb + 1) (if any) and z_in(nb).
    // Pushes cb_gate_in(nb + 1) and cb_z_in(nb) (signaling both z_in and cb_y_all ready).
    auto read_g_and_zin = [&](uint32_t nb) {
        const bool need_g = (nb + 1 < local_batch_end);
#if !(TAIL_ABL & 4)
        if (need_g) {
            cb_reserve_back(cb_gate_in, Sq_chunk_t);
            uint32_t gp = get_write_ptr(cb_gate_in);
            const uint32_t g_base = ((nb + 1) * NQH + nq) * g_stride_t + q0;
            for (uint32_t m = 0; m < Sq_chunk_t; ++m, gp += tb) {
                const uint32_t gm = m < valid_q_tiles ? m : 0;
                noc_async_read_page(g_base + gm, g_acc, gp);
            }
        }
#endif
        cb_reserve_back(cb_z_in, Sq_chunk_t);
#if !(TAIL_ABL & 8)
        uint32_t zp = get_write_ptr(cb_z_in);
        const uint32_t z_row = (nb * St + q0) * NQH + nq;
        for (uint32_t m = 0; m < Sq_chunk_t; ++m, zp += tb) {
            const uint32_t zm = m < valid_q_tiles ? m : 0;
            noc_async_read_page(z_row + zm * NQH, zin_acc, zp);
        }
#endif
#if !(TAIL_ABL & 4) || !(TAIL_ABL & 8)
        noc_async_read_barrier();
#endif
#if !(TAIL_ABL & 4)
        if (need_g) {
            cb_push_back(cb_gate_in, Sq_chunk_t);
        }
#endif
        cb_push_back(cb_z_in, Sq_chunk_t);
    };

    constexpr uint32_t R = ZT_R;
    constexpr uint32_t ROW = 16 * 2;
    constexpr uint32_t FACE = 16 * ROW;
    constexpr uint32_t SEG = R * ROW;  // 256 B (R=8) or 512 B (R=16 = full face)

    auto all_gather = [&](uint32_t iter_idx) {
#if !(TAIL_ABL & 2)
        const uint32_t src = get_read_ptr(cb_out);

        // Our own cb_y_all is already free (for iter_idx > 0 we waited cb_z_out(iter_idx - 1)).
        // Start local self-copy before waiting on peers' ready signals.
#if !(TAIL_ABL & 16)
        noc_async_write(src, self_y_dst_noc, y_bytes);
#endif

        // Ready handshake (iter_idx > 0): tell pair_peer and ring_prev our cb_y_all is free,
        // and wait for pair_peer + ring_next to confirm theirs are free.
        if (iter_idx > 0) {
            noc_semaphore_inc(pair_ready_noc, 1);
            noc_semaphore_inc(prev_ready_noc, 1);
            noc_semaphore_wait_min(ready_sem_ptr, iter_idx * 2);
        }

        // Phase 1: pair exchange (1 write of y_bytes between lane 0 and lane 1).
#if !(TAIL_ABL & 16)
        noc_async_write(src, pair_y_dst_noc, y_bytes);
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out, Sq_chunk_t);
        noc_semaphore_inc(pair_done_noc, 1);
        noc_semaphore_wait_min(pair_done_sem_ptr, iter_idx + 1);

        // Phase 2: 8-core ring along the 8-axis (7 steps, forwarding 2 contiguous head slots per step).
        const uint32_t ring_base = iter_idx * 7;
        for (uint32_t s = 0; s < 7; ++s) {
            if (s > 0) {
                noc_semaphore_wait_min(ring_done_sem_ptr, ring_base + s);
            }
#if !(TAIL_ABL & 16)
            const uint32_t send_pair = (ring_pos + s) & 7;
            const uint32_t off = send_pair * pair_stride;
            if (valid_q_tiles == Sq_chunk_t) {
                noc_async_write(y_all_base + off, next_y_all_noc_base + off, pair_stride);
            } else {
                noc_async_write(y_all_base + off, next_y_all_noc_base + off, y_bytes);
                noc_async_write(
                    y_all_base + off + slot_stride, next_y_all_noc_base + off + slot_stride, y_bytes);
            }
            noc_async_write_barrier();
#endif
            noc_semaphore_inc(next_ring_done_noc, 1);
        }
        noc_semaphore_wait_min(ring_done_sem_ptr, ring_base + 7);
#else
        (void)iter_idx;
        cb_pop_front(cb_out, Sq_chunk_t);
#endif
    };

    auto drain_zout_body = [&](uint32_t nb_out, uint32_t out_idx) {
        if constexpr (ZT_OUT == 0) {
#if !(TAIL_ABL & 8)
            uint32_t op = get_read_ptr(cb_z_out);
            const uint32_t z_row = (nb_out * St + q0) * NQH + nq;
            for (uint32_t m = 0; m < valid_q_tiles; ++m, op += tb) {
                noc_async_write_page(z_row + m * NQH, zout_acc, op);
            }
            noc_async_writes_flushed();
#else
            (void)nb_out;
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
        } else {
            const uint32_t r = out_idx & (R - 1);
#if !(TAIL_ABL & 8)
            const uint32_t row_base = get_read_ptr(cb_z_out);
            for (uint32_t m = 0; m < valid_q_tiles; ++m) {
                const uint32_t src_tile = row_base + m * tb;
                const uint32_t dst_m = t_base + m * (32 * 2 * SEG) + r * ROW;
                for (uint32_t q = 0; q < 32; ++q) {
                    const uint32_t s_addr = src_tile + ((q >> 4) * 2) * FACE + (q & 15) * ROW;
                    const uint32_t d_addr = dst_m + q * (2 * SEG);
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(s_addr);
                    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_addr + FACE);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(d_addr);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(d_addr + SEG);
                    // 4-word batched load/store breaks load-to-use stalls on RV32.
                    uint32_t a0 = s0[0], a1 = s0[1], a2 = s0[2], a3 = s0[3];
                    d0[0] = a0; d0[1] = a1; d0[2] = a2; d0[3] = a3;
                    uint32_t a4 = s0[4], a5 = s0[5], a6 = s0[6], a7 = s0[7];
                    d0[4] = a4; d0[5] = a5; d0[6] = a6; d0[7] = a7;
                    uint32_t b0 = s1[0], b1 = s1[1], b2 = s1[2], b3 = s1[3];
                    d1[0] = b0; d1[1] = b1; d1[2] = b2; d1[3] = b3;
                    uint32_t b4 = s1[4], b5 = s1[5], b6 = s1[6], b7 = s1[7];
                    d1[4] = b4; d1[5] = b5; d1[6] = b6; d1[7] = b7;
                }
            }
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
            if (r == R - 1) {
#if !(TAIL_ABL & 8)
                asm volatile("" ::: "memory");
                const uint32_t b0 = nb_out + 1 - R;  // multiple of R (8 or 16)
                const uint32_t bt = b0 / 32;
                const uint32_t r0 = b0 % 32;
                const uint32_t off = ((r0 >> 4) * 2) * FACE + (r0 & 15) * ROW;
                const uint32_t base_page = (q0 * 32 * Bt + bt) * NQH + nq;
                const uint32_t q_page_stride = Bt * NQH;
                const uint64_t far0 = zout_acc.get_noc_addr(base_page);
                const uint64_t far1 = zout_acc.get_noc_addr(base_page + q_page_stride);
                const bool const_bank = ((far0 >> 32) == (far1 >> 32)) && (far1 > far0);
                const uint64_t far_stride = far1 - far0;
                uint64_t far = far0;
                uint32_t page = base_page;
                const uint32_t total_q = valid_q_tiles * 32;
                uint32_t sq = t_base;
                for (uint32_t qi = 0; qi < total_q; ++qi, sq += 2 * SEG) {
                    const uint64_t dst = const_bank ? far : zout_acc.get_noc_addr(page);
                    if constexpr (R == 16) {
                        // SEG == FACE == 512 B: face 0+1 (r0=0) or face 2+3 (r0=16) are one contiguous 1024 B write.
                        noc_async_write(sq, dst + off, 2 * SEG);
                    } else {
                        noc_async_write(sq, dst + off, SEG);
                        noc_async_write(sq + SEG, dst + off + FACE, SEG);
                    }
                    far += far_stride;
                    page += q_page_stride;
                }
                // Non-blocking: writes drain behind sdpa(nb+1) + run_wo_resid(nb) and complete at
                // all_gather(i+1)'s noc_async_write_barrier() before read_g_and_zin or next t_base write.
#endif
            }
        }
    };

    // Startup prefetch: g(0) fills single-buffered cb_gate_in.
    read_g(local_batch_start);

    const uint32_t num_rows = local_batch_end - local_batch_start;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t nb = local_batch_start + i;
        if (i > 0) {
            // Compute pops cb_y_all(nb - 1) and cb_z_in(nb - 1) before pushing cb_z_out(nb - 1).
            cb_wait_front(cb_z_out, Sq_chunk_t);
        }
        // Compute pops cb_gate_in(nb) before pushing cb_out(nb).
        cb_wait_front(cb_out, Sq_chunk_t);

        all_gather(i);
#if (TAIL_ABL & 2) || (TAIL_ABL & 16)
        noc_async_write_barrier();
#endif
        read_g_and_zin(nb);

        if (i > 0) {
            drain_zout_body(nb - 1, i - 1);
        }
    }

    // Drain final z_out(local_batch_end - 1) and wait for all DRAM writes.
    cb_wait_front(cb_z_out, Sq_chunk_t);
    drain_zout_body(local_batch_end - 1, num_rows - 1);
    noc_async_write_barrier();
}
