// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer (NOC_1) for triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// v5 dual-RISC split:
// - BRISC (this kernel, NOC_1) runs ONLY the 2-phase pair+ring all-gather into cb_y_all (c_18)
//   and the combined single-barrier read of g(nb+1) + z_in(nb). Zero DRAM writes on NOC_1!
// - NCRISC (reader_interleaved.cpp with TAIL_ZOUT_IN_READER, NOC_0) drains cb_z_out (plain or R-row
//   streaming z^T) while compute runs sdpa_standard(nb) and this kernel runs all_gather in parallel.
// - cb_z_in (c_13) is 1-slot and popped by compute alongside cb_y_all, so cb_reserve_back(cb_z_in)
//   proves compute has finished reading cb_y_all(nb-1) with zero extra semaphores.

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
    constexpr uint32_t g_stride_t = get_compile_time_arg_val(6);
    constexpr uint32_t READY_SEM_ID = get_compile_time_arg_val(7);
    constexpr uint32_t PAIR_DONE_SEM_ID = get_compile_time_arg_val(8);
    constexpr uint32_t RING_DONE_SEM_ID = get_compile_time_arg_val(9);
    constexpr uint32_t identity_scalar_packed = get_compile_time_arg_val(10);

    constexpr auto wo_args = TensorAccessorArgs<11>();
    constexpr auto g_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto zin_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t wo_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t zin_addr = get_arg_val<uint32_t>(2);
    const uint32_t local_batch_start = get_arg_val<uint32_t>(3);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(4);
    const uint32_t nq = get_arg_val<uint32_t>(5);
    const uint32_t local_q_start = get_arg_val<uint32_t>(6);
    const uint32_t valid_q_tiles = get_arg_val<uint32_t>(7);
    const uint32_t pair_x = get_arg_val<uint32_t>(8);
    const uint32_t pair_y = get_arg_val<uint32_t>(9);
    const uint32_t prev_x = get_arg_val<uint32_t>(10);
    const uint32_t prev_y = get_arg_val<uint32_t>(11);
    const uint32_t next_x = get_arg_val<uint32_t>(12);
    const uint32_t next_y = get_arg_val<uint32_t>(13);

    if (local_batch_start >= local_batch_end || valid_q_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_wo = tt::CBIndex::c_11;
    constexpr uint32_t cb_gate_in = tt::CBIndex::c_12;
    constexpr uint32_t cb_z_in = tt::CBIndex::c_13;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_y_all = tt::CBIndex::c_18;

    const auto wo_acc = TensorAccessor(wo_args, wo_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto zin_acc = TensorAccessor(zin_args, zin_addr);

    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t q0 = local_q_start * Sq_chunk_t;

    generate_reduce_scaler(tt::CBIndex::c_5, identity_scalar_packed);
    generate_bcast_col_scalar(tt::CBIndex::c_7, identity_scalar_packed);

    const uint32_t y_all_base = get_write_ptr(cb_y_all);
    const uint32_t slot_stride = Sq_chunk_t * tb;
    const uint32_t pair_stride = 2 * slot_stride;
    const uint32_t y_slot_dst = y_all_base + nq * slot_stride;
    const uint32_t y_bytes = valid_q_tiles * tb;
    const uint32_t ring_pos = nq >> 1;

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

    // Startup prefetch: g(0) fills single-buffered cb_gate_in.
    read_g(local_batch_start);

    const uint32_t num_rows = local_batch_end - local_batch_start;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t nb = local_batch_start + i;
        // 1-slot cb_z_in is popped by compute alongside cb_y_all, so reserving it confirms our
        // cb_y_all is free before all_gather(i) overwrites it.
        cb_reserve_back(cb_z_in, Sq_chunk_t);
        cb_wait_front(cb_out, Sq_chunk_t);

#if !(TAIL_ABL & 2)
        const uint32_t src = get_read_ptr(cb_out);
#if !(TAIL_ABL & 16)
        noc_async_write(src, self_y_dst_noc, y_bytes);
#endif
        if (i > 0) {
            noc_semaphore_inc(pair_ready_noc, 1);
            noc_semaphore_inc(prev_ready_noc, 1);
            noc_semaphore_wait_min(ready_sem_ptr, i * 2);
        }
#if !(TAIL_ABL & 16)
        noc_async_write(src, pair_y_dst_noc, y_bytes);
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out, Sq_chunk_t);
        noc_semaphore_inc(pair_done_noc, 1);
        noc_semaphore_wait_min(pair_done_sem_ptr, i + 1);

        const uint32_t ring_base = i * 7;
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
        cb_pop_front(cb_out, Sq_chunk_t);
#endif

        // Single-barrier read of g(nb + 1) and z_in(nb) into already-reserved cb_z_in.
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
    }
}
