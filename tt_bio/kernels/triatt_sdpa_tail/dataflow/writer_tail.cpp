// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer (NOC_1) for triangle-attention SDPA with fused gated out-projection + residual (`sdpa_tail`).
//
// BRISC drains cb_z_out itself, so NCRISC/NOC_0 stays dedicated to the Q/K/V reads and the KV_CHAIN
// prefetch. All-gather and z_out DRAM writes share the NOC_1 NIU and carry separate transaction ids,
// so an all-gather barrier never waits for DRAM acks.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_bcast_scalar.hpp"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif
#ifndef ZT_SPLIT
#define ZT_SPLIT 0
#endif
#ifndef ZT_VAR_BLK
#define ZT_VAR_BLK 0
#endif
#ifndef ZIN_EARLY
#define ZIN_EARLY 0
#endif
#ifndef ZIN_PREFETCH
#define ZIN_PREFETCH 0
#endif
#ifndef DEFERRED_GATE
#define DEFERRED_GATE 0
#endif
#ifndef READ_PACE
#define READ_PACE 0
#endif
#ifndef Q_LOOP_GROUPS
#define Q_LOOP_GROUPS 0
#endif
#ifndef ZT_OUT_B8
#define ZT_OUT_B8 0
#endif
#ifndef ZT_STAGE_1
#define ZT_STAGE_1 0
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

    constexpr uint32_t ZT_OUT = get_compile_time_arg_val(11);
    constexpr uint32_t R = get_compile_time_arg_val(12);
    constexpr auto wo_args = TensorAccessorArgs<13>();
    constexpr auto g_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto zin_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto zout_args = TensorAccessorArgs<zin_args.next_compile_time_args_offset()>();
#if ZT_SPLIT
    constexpr uint32_t zt_ct_off = zout_args.next_compile_time_args_offset();
    constexpr uint32_t ZT_GO_SEM_ID = get_compile_time_arg_val(zt_ct_off + 0);
    constexpr uint32_t ZT_DONE_SEM_ID = get_compile_time_arg_val(zt_ct_off + 1);
    constexpr uint32_t ZT_SPLIT_M = get_compile_time_arg_val(zt_ct_off + 2);
#endif

    uint32_t aidx = 0;
    const uint32_t wo_addr = get_arg_val<uint32_t>(aidx++);
    const uint32_t g_addr = get_arg_val<uint32_t>(aidx++);
    const uint32_t zin_addr = get_arg_val<uint32_t>(aidx++);
    const uint32_t zout_addr = get_arg_val<uint32_t>(aidx++);
    const uint32_t local_batch_start = get_arg_val<uint32_t>(aidx++);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(aidx++);
    const uint32_t nq = get_arg_val<uint32_t>(aidx++);
    const uint32_t local_q_start = get_arg_val<uint32_t>(aidx++);
    const uint32_t valid_q_tiles = get_arg_val<uint32_t>(aidx++);
    const uint32_t pair_x = get_arg_val<uint32_t>(aidx++);
    const uint32_t pair_y = get_arg_val<uint32_t>(aidx++);
    const uint32_t prev_x = get_arg_val<uint32_t>(aidx++);
    const uint32_t prev_y = get_arg_val<uint32_t>(aidx++);
    const uint32_t next_x = get_arg_val<uint32_t>(aidx++);
    const uint32_t next_y = get_arg_val<uint32_t>(aidx++);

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
    constexpr uint32_t cb_zero = tt::CBIndex::c_20;

    const auto wo_acc = TensorAccessor(wo_args, wo_addr);
    const auto g_acc = TensorAccessor(g_args, g_addr);
    const auto zin_acc = TensorAccessor(zin_args, zin_addr);
    const auto zout_acc = TensorAccessor(zout_args, zout_addr);
    const uint32_t t_base = ZT_OUT ? get_write_ptr(cb_t_scratch) : 0;
    constexpr uint32_t ROW = 16 * 2;
    constexpr uint32_t FACE = 16 * ROW;
    constexpr uint32_t SEG = R * ROW;
    #if ZT_OUT_B8
    constexpr uint32_t B8_MANT_FACE = R * 16;
    constexpr uint32_t B8_Q_STRIDE = 32 + 2 * B8_MANT_FACE;
    const uint32_t STAGE = (32 * ((Q_LOOP_GROUPS == 2) ? St : Sq_chunk_t) * B8_Q_STRIDE + 1087) / 1088 * 1088;
#else
    const uint32_t STAGE = R * ((Q_LOOP_GROUPS == 2) ? St : Sq_chunk_t) * get_tile_size(cb_t_scratch);
#endif

    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t zin_tb = get_tile_size(cb_z_in);
    const uint32_t zout_tb = get_tile_size(cb_z_out);
    const uint32_t wo_tb = get_tile_size(cb_wo);
    const uint32_t g_tb = get_tile_size(cb_gate_in);
    const uint32_t num_rows = local_batch_end - local_batch_start;
    const uint32_t q_num_chunks = St / Sq_chunk_t;
    const uint32_t total_items = Q_LOOP_GROUPS ? (num_rows * q_num_chunks) : num_rows;
    auto item_nb = [&](uint32_t idx) -> uint32_t {
        return (Q_LOOP_GROUPS == 2) ? (local_batch_start + (idx / q_num_chunks)) : (Q_LOOP_GROUPS == 1) ? (local_batch_start + (idx % num_rows)) : (local_batch_start + idx);
    };
    auto item_q0 = [&](uint32_t idx) -> uint32_t {
        return (Q_LOOP_GROUPS == 2) ? ((idx % q_num_chunks) * Sq_chunk_t) : (Q_LOOP_GROUPS == 1) ? ((idx / num_rows) * Sq_chunk_t) : (local_q_start * Sq_chunk_t);
    };
    const uint32_t q0 = local_q_start * Sq_chunk_t;

    generate_reduce_scaler(tt::CBIndex::c_5, identity_scalar_packed);
    generate_bcast_col_scalar(tt::CBIndex::c_7, identity_scalar_packed);

#ifdef GEN_ZERO_TILE
    cb_reserve_back(cb_zero, 1);
    {
        volatile tt_l1_ptr uint32_t* zp0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
        for (uint32_t w = 0; w < 512; ++w) {
            zp0[w] = 0;
        }
    }
    cb_push_back(cb_zero, 1);
#endif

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
        for (uint32_t k = 0; k < NQH; ++k, wp += wo_tb) {
            noc_async_read_page(k * NQH + nq, wo_acc, wp);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_wo, NQH);

    auto read_g_idx = [&](uint32_t idx) {
#if !(TAIL_ABL & 4)
        cb_reserve_back(cb_gate_in, Sq_chunk_t);
#if !(TAIL_ABL & 256)
        uint32_t gp = get_write_ptr(cb_gate_in);
        const uint32_t g_base = (item_nb(idx) * NQH + nq) * g_stride_t + item_q0(idx);
        uint32_t pace_cnt = 0;
        for (uint32_t m = 0; m < Sq_chunk_t; ++m, gp += g_tb) {
            const uint32_t gm = m < valid_q_tiles ? m : 0;
            noc_async_read_page(g_base + gm, g_acc, gp);
            if constexpr (READ_PACE > 0) {
                if (++pace_cnt == READ_PACE) {
                    noc_async_read_barrier();
                    pace_cnt = 0;
                }
            }
        }
        noc_async_read_barrier();
#else
        (void)idx;
#endif
        cb_push_back(cb_gate_in, Sq_chunk_t);
#else
        (void)idx;
#endif
    };

#if ZT_SPLIT
    volatile tt_l1_ptr uint32_t* zt_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ZT_GO_SEM_ID));
    volatile tt_l1_ptr uint32_t* zt_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ZT_DONE_SEM_ID));
    const uint32_t brisc_m_hi = (Q_LOOP_GROUPS == 2) ? ZT_SPLIT_M : ((ZT_SPLIT_M < valid_q_tiles) ? ZT_SPLIT_M : valid_q_tiles);
#else
    const uint32_t brisc_m_hi = (Q_LOOP_GROUPS == 2) ? St : valid_q_tiles;
#endif
#ifdef ARCH_BLACKHOLE
    constexpr uint32_t TRID_AG = 1;
    constexpr uint32_t TRID_ZOUT = 2;
#endif
    // Rows [b0, b0 + len) of z^T (within one 16-row tile face) for q in [q_lo, q_hi), from `stage`.
    auto send_zt_len_q = [&](uint32_t q0_arg, uint32_t b0, uint32_t len, uint32_t stage, uint32_t q_lo, uint32_t q_hi) {
        if (q_lo >= q_hi || len == 0) {
            return;
        }
        const uint32_t bt = b0 / 32;
        const uint32_t r0 = b0 % 32;
        const uint32_t base_page = (q0_arg * 32 * Bt + bt) * NQH + nq;
        const uint32_t q_page_stride = Bt * NQH;
#if ZT_OUT_B8
        const uint32_t fh = r0 >> 4;
        const uint32_t rf = r0 & 15;
        const uint32_t off_e0 = fh * 32 + rf;
        const uint32_t off_e1 = fh * 32 + 16 + rf;
        const uint32_t off_m0 = 64 + fh * 512 + rf * 16;
        const uint32_t off_m1 = 64 + fh * 512 + 256 + rf * 16;
        const uint32_t mant_len = len * 16;
        const uint32_t q_end_b8 = (TAIL_ABL & 64) ? q_lo : q_hi;
        uint32_t page_b8 = base_page + q_lo * q_page_stride;
        uint32_t sq_b8 = stage + q_lo * B8_Q_STRIDE;
        for (uint32_t qi = q_lo; qi < q_end_b8; ++qi, sq_b8 += B8_Q_STRIDE, page_b8 += q_page_stride) {
            const uint64_t dst = zout_acc.get_noc_addr(page_b8);
#ifdef ARCH_BLACKHOLE
            if (len == 16) {
                noc_async_write_one_packet_with_trid(sq_b8, dst + off_e0, 32, TRID_ZOUT);
                noc_async_write_one_packet_with_trid(sq_b8 + 32, dst + off_m0, 512, TRID_ZOUT);
            } else {
                noc_async_write_one_packet_with_trid(sq_b8 + rf, dst + off_e0, len, TRID_ZOUT);
                noc_async_write_one_packet_with_trid(sq_b8 + 16 + rf, dst + off_e1, len, TRID_ZOUT);
                noc_async_write_one_packet_with_trid(sq_b8 + 32, dst + off_m0, mant_len, TRID_ZOUT);
                noc_async_write_one_packet_with_trid(sq_b8 + 32 + B8_MANT_FACE, dst + off_m1, mant_len, TRID_ZOUT);
            }
#else
            if (len == 16) {
                noc_async_write(sq_b8, dst + off_e0, 32);
                noc_async_write(sq_b8 + 32, dst + off_m0, 512);
            } else {
                noc_async_write(sq_b8 + rf, dst + off_e0, len);
                noc_async_write(sq_b8 + 16 + rf, dst + off_e1, len);
                noc_async_write(sq_b8 + 32, dst + off_m0, mant_len);
                noc_async_write(sq_b8 + 32 + B8_MANT_FACE, dst + off_m1, mant_len);
            }
#endif
        }
#ifdef ARCH_BLACKHOLE
        noc_async_write_set_trid(0);
#endif
        return;
#endif
        const uint32_t off = ((r0 >> 4) * 2) * FACE + (r0 & 15) * ROW;
        const uint64_t far0 = zout_acc.get_noc_addr(base_page);
        const uint64_t far1 = zout_acc.get_noc_addr(base_page + q_page_stride);
        const uint64_t far_last = zout_acc.get_noc_addr(base_page + (q_hi - 1) * q_page_stride);
        const uint64_t far_stride = far1 - far0;
        const bool const_bank = (far1 > far0) && (far_last == far0 + (q_hi - 1) * far_stride) &&
                                ((far0 >> 32) == ((far_last + off + FACE) >> 32));
        uint64_t far = far0 + q_lo * far_stride;
        uint32_t page = base_page + q_lo * q_page_stride;
        uint32_t sq = stage + q_lo * 2 * SEG;
        const uint32_t pkt_len = (len == 16) ? (2 * FACE) : (len * ROW);
        const uint32_t q_end = (TAIL_ABL & 64) ? q_lo : q_hi;
#ifdef ARCH_BLACKHOLE
        if (const_bank && q_lo < q_end) {
            noc_async_write_one_packet_set_state(far, pkt_len);
            noc_async_write_set_trid(TRID_ZOUT);
            uint32_t dst_lo = static_cast<uint32_t>(far) + off;
            const uint32_t stride_lo = static_cast<uint32_t>(far_stride);
            if (len == 16) {
                for (uint32_t qi = q_lo; qi < q_end; ++qi, sq += 2 * SEG, dst_lo += stride_lo) {
                    noc_async_write_one_packet_with_state(sq, dst_lo);
                }
            } else {
                for (uint32_t qi = q_lo; qi < q_end; ++qi, sq += 2 * SEG, dst_lo += stride_lo) {
                    noc_async_write_one_packet_with_state(sq, dst_lo);
                    noc_async_write_one_packet_with_state(sq + SEG, dst_lo + FACE);
                }
            }
            noc_async_write_set_trid(0);
            return;
        }
#endif
        for (uint32_t qi = q_lo; qi < q_end; ++qi, sq += 2 * SEG) {
            const uint64_t dst = (const_bank ? far : zout_acc.get_noc_addr(page)) + off;
#ifdef ARCH_BLACKHOLE
            if (len == 16) {
                noc_async_write_one_packet_with_trid(sq, dst, pkt_len, TRID_ZOUT);
            } else {
                noc_async_write_one_packet_with_trid(sq, dst, pkt_len, TRID_ZOUT);
                noc_async_write_one_packet_with_trid(sq + SEG, dst + FACE, pkt_len, TRID_ZOUT);
            }
#else
            if (len == 16) {
                noc_async_write(sq, dst, pkt_len);
            } else {
                noc_async_write(sq, dst, pkt_len);
                noc_async_write(sq + SEG, dst + FACE, pkt_len);
            }
#endif
            far += far_stride;
            page += q_page_stride;
        }
#ifdef ARCH_BLACKHOLE
        noc_async_write_set_trid(0);
#endif
    };
    auto send_zt_len = [&](uint32_t b0, uint32_t len, uint32_t stage, uint32_t q_lo, uint32_t q_hi) {
        send_zt_len_q(q0, b0, len, stage, q_lo, q_hi);
    };
    auto send_zt = [&](uint32_t b0, uint32_t stage, uint32_t q_lo, uint32_t q_hi) {
        send_zt_len_q(q0, b0, R, stage, q_lo, q_hi);
    };
    auto copy_row_to_stage = [&](uint32_t stage, uint32_t r, uint32_t q0_out_tile = 0, uint32_t e_off = 0) {
        const uint32_t row_base = get_read_ptr(cb_z_out);
#if Q_LOOP_GROUPS == 2
        for (uint32_t ml = 0; ml < ((TAIL_ABL & 128) ? 0 : Sq_chunk_t); ++ml) {
            const uint32_t m = q0_out_tile + ml;
            if (m >= brisc_m_hi) {
                continue;
            }
            const uint32_t src_tile = row_base + ml * zout_tb;
#else
        (void)q0_out_tile;
        for (uint32_t m = 0; m < ((TAIL_ABL & 128) ? 0 : brisc_m_hi); ++m) {
            const uint32_t src_tile = row_base + m * zout_tb;
#endif
#if ZT_OUT_B8
            for (uint32_t fh = 0; fh < 2; ++fh) {
                const uint8_t* se0 = reinterpret_cast<const uint8_t*>(src_tile + (fh * 2) * 16);
                const uint8_t* se1 = se0 + 16;
                const uint32_t sm0 = src_tile + 64 + (fh * 2) * 256;
                const uint32_t sm1 = sm0 + 256;
                uint32_t d_q = stage + (m * 32 + fh * 16) * B8_Q_STRIDE;
                for (uint32_t q = 0; q < 16; ++q, d_q += B8_Q_STRIDE) {
                    reinterpret_cast<uint8_t*>(d_q)[e_off + r] = se0[q];
                    reinterpret_cast<uint8_t*>(d_q)[16 + e_off + r] = se1[q];
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(sm0 + q * 16);
                    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(sm1 + q * 16);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(d_q + 32 + r * 16);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(d_q + 32 + B8_MANT_FACE + r * 16);
                    d0[0] = s0[0]; d0[1] = s0[1]; d0[2] = s0[2]; d0[3] = s0[3];
                    d1[0] = s1[0]; d1[1] = s1[1]; d1[2] = s1[2]; d1[3] = s1[3];
                }
            }
#else
            uint32_t d_addr = stage + m * (32 * 2 * SEG) + r * ROW;
            for (uint32_t fh = 0; fh < 2; ++fh) {
                uint32_t s_addr = src_tile + fh * (2 * FACE);
                for (uint32_t q = 0; q < 16; ++q, s_addr += ROW, d_addr += 2 * SEG) {
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(s_addr);
                    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_addr + FACE);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(d_addr);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(d_addr + SEG);
                    uint32_t a0 = s0[0], a1 = s0[1], a2 = s0[2], a3 = s0[3];
                    uint32_t a4 = s0[4], a5 = s0[5], a6 = s0[6], a7 = s0[7];
                    d0[0] = a0; d0[1] = a1; d0[2] = a2; d0[3] = a3;
                    d0[4] = a4; d0[5] = a5; d0[6] = a6; d0[7] = a7;
                    uint32_t b0 = s1[0], b1 = s1[1], b2 = s1[2], b3 = s1[3];
                    uint32_t b4 = s1[4], b5 = s1[5], b6 = s1[6], b7 = s1[7];
                    d1[0] = b0; d1[1] = b1; d1[2] = b2; d1[3] = b3;
                    d1[4] = b4; d1[5] = b5; d1[6] = b6; d1[7] = b7;
                }
            }
#endif
        }
        asm volatile("" ::: "memory");
    };
#if ZT_VAR_BLK
    const uint32_t q_total_b = brisc_m_hi * 32;
    const uint32_t per_row_b = (Q_LOOP_GROUPS == 2) ? ((q_total_b + R * q_num_chunks - 1) / (R * q_num_chunks)) : (q_total_b / R);
    uint32_t cur_buf = 0;
    uint32_t cur_b0 = local_batch_start;
    uint32_t cur_q0 = q0;
    uint32_t cur_len = 0;
    bool has_prev = false;
    uint32_t prev_buf = 0;
    uint32_t prev_b0 = 0;
    uint32_t prev_q0 = q0;
    uint32_t prev_len = 0;
    uint32_t prev_sent = 0;
    bool need_flush_buf[2] = {false, false};
    auto stage_zt_row_v2 = [&](uint32_t out_idx) {
#if !(TAIL_ABL & 8)
#if Q_LOOP_GROUPS == 2
        const uint32_t qi_out_s = out_idx % q_num_chunks;
        if (cur_len == 0 && qi_out_s == 0 && need_flush_buf[cur_buf] && brisc_m_hi > 0) {
#else
        if (cur_len == 0 && need_flush_buf[cur_buf] && brisc_m_hi > 0) {
#endif
#ifdef ARCH_BLACKHOLE
            noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
            noc_async_writes_flushed();
#endif
            need_flush_buf[0] = false;
            need_flush_buf[1] = false;
        }
        copy_row_to_stage(t_base + cur_buf * STAGE, cur_len, (Q_LOOP_GROUPS == 2) ? item_q0(out_idx) : 0, cur_b0 & 15);
#endif
#if ZT_SPLIT
        noc_semaphore_wait_min(zt_done_ptr, out_idx + 1);
#else
        (void)out_idx;
#endif
        cb_pop_front(cb_z_out, Sq_chunk_t);
    };
    auto advance_zt_v2 = [&](uint32_t out_idx) {
        const uint32_t nb_out = item_nb(out_idx);
#if Q_LOOP_GROUPS == 2
        const uint32_t qi_out_a = out_idx % q_num_chunks;
        const bool end_q_row = (qi_out_a + 1 == q_num_chunks);
        const uint32_t new_len = end_q_row ? (cur_len + 1) : cur_len;
        const uint32_t q0_out = 0;
        const bool end_q_grp = false;
        const bool close_blk = end_q_row && ((((nb_out + 1) & (R - 1)) == 0) || (nb_out + 1 == local_batch_end));
#elif Q_LOOP_GROUPS == 1
        const uint32_t q0_out = item_q0(out_idx);
        const uint32_t new_len = cur_len + 1;
        const bool end_q_grp = ((out_idx % num_rows) + 1 == num_rows);
        const bool close_blk = (((nb_out + 1) & (R - 1)) == 0) || end_q_grp;
#else
        const uint32_t q0_out = item_q0(out_idx);
        const uint32_t new_len = cur_len + 1;
        const bool end_q_grp = (nb_out + 1 == local_batch_end);
        const bool close_blk = (((nb_out + 1) & (R - 1)) == 0) || end_q_grp;
#endif
        if (close_blk) {
#if !(TAIL_ABL & 8)
            if (has_prev && prev_sent < q_total_b && brisc_m_hi > 0) {
                send_zt_len_q((Q_LOOP_GROUPS == 2) ? 0 : prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, prev_sent, q_total_b);
                need_flush_buf[prev_buf] = true;
            }
#endif
            prev_buf = cur_buf;
            prev_b0 = cur_b0;
            prev_q0 = (Q_LOOP_GROUPS == 2) ? 0 : cur_q0;
            prev_len = new_len;
            prev_sent = 0;
            has_prev = true;
            cur_buf ^= 1;
#if Q_LOOP_GROUPS == 1
            cur_b0 = end_q_grp ? local_batch_start : (nb_out + 1);
            cur_q0 = end_q_grp ? (q0_out + Sq_chunk_t) : q0_out;
#else
            cur_b0 = nb_out + 1;
            cur_q0 = q0_out;
#endif
            cur_len = 0;
        } else {
            cur_len = new_len;
#if !(TAIL_ABL & 8)
            if (has_prev && prev_sent < q_total_b && brisc_m_hi > 0) {
                uint32_t end_q = prev_sent + per_row_b;
                if (end_q > q_total_b) {
                    end_q = q_total_b;
                }
                send_zt_len_q((Q_LOOP_GROUPS == 2) ? 0 : prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, prev_sent, end_q);
                prev_sent = end_q;
                if (prev_sent >= q_total_b) {
                    has_prev = false;
                    need_flush_buf[prev_buf] = true;
                }
            }
#endif
        }
    };
#endif
    auto drain_zout_body = [&](uint32_t nb_out, uint32_t out_idx) {
        if constexpr (ZT_OUT == 0) {
#if !(TAIL_ABL & 8)
            uint32_t op = get_read_ptr(cb_z_out);
            const uint32_t q0_out = Q_LOOP_GROUPS ? item_q0(out_idx) : q0;
            const uint32_t z_row = (nb_out * St + q0_out) * NQH + nq;
            for (uint32_t m = 0; m < valid_q_tiles; ++m, op += zout_tb) {
#ifdef ARCH_BLACKHOLE
                noc_async_write_one_packet_with_trid(
                    op, zout_acc.get_noc_addr(z_row + m * NQH), zout_tb, TRID_ZOUT);
#else
                noc_async_write_page(z_row + m * NQH, zout_acc, op);
#endif
            }
#ifdef ARCH_BLACKHOLE
            noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
            noc_async_writes_flushed();
#endif
#else
            (void)nb_out;
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
        } else {
            // z^T rows are staged transposed in L1, R rows per block, in two alternating buffers.
            // Block b's packets leave total_q / R per row while block b + 1 fills the other buffer.
            // One burst per block would queue this core's all-gather behind 192 KB on the NOC_1 NIU.
            const uint32_t r = out_idx & (R - 1);
            const uint32_t blk = out_idx / R;
#if ZT_STAGE_1
#if !(TAIL_ABL & 8)
            if (r == 0 && blk > 0 && brisc_m_hi > 0) {
#ifdef ARCH_BLACKHOLE
                noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
                noc_async_writes_flushed();
#endif
            }
            copy_row_to_stage(t_base, r);
#endif
#if ZT_SPLIT
            noc_semaphore_wait_min(zt_done_ptr, out_idx + 1);
#endif
            cb_pop_front(cb_z_out, Sq_chunk_t);
#if !(TAIL_ABL & 8)
            if (r == R - 1 && brisc_m_hi > 0) {
                send_zt(nb_out - r, t_base, 0, brisc_m_hi * 32);
            }
#endif
#else
#if !(TAIL_ABL & 8)
            if (r == 0 && blk > 0 && brisc_m_hi > 0) {
                // The buffer about to be refilled was last read by the packets of block blk - 1.
#ifdef ARCH_BLACKHOLE
                noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
                noc_async_writes_flushed();
#endif
            }
            const uint32_t stage = t_base + (blk & 1) * STAGE;
            copy_row_to_stage(stage, r);
#endif
#if ZT_SPLIT
            noc_semaphore_wait_min(zt_done_ptr, out_idx + 1);
#endif
            // Pop cb_z_out BEFORE send_zt so compute's next run_wo_resid is never blocked on DRAM packets.
            cb_pop_front(cb_z_out, Sq_chunk_t);
#if !(TAIL_ABL & 8)
            if (blk > 0 && brisc_m_hi > 0) {
                const uint32_t per_row = brisc_m_hi * 32 / R;
                send_zt(nb_out - r - R, t_base + ((blk - 1) & 1) * STAGE, r * per_row, (r + 1) * per_row);
            }
#endif
#endif
        }
    };

    // Startup prefetch: g(0) (and g(1) under DEFERRED_GATE) fills cb_gate_in.
    read_g_idx(0);
#if DEFERRED_GATE
    if (1 < total_items) {
        read_g_idx(1);
    }
#endif

    auto issue_zin_reads = [&](uint32_t idx) {
        cb_reserve_back(cb_z_in, Sq_chunk_t);
#if ZIN_PREFETCH
#if !(TAIL_ABL & 8)
        {
            uint32_t zp = get_write_ptr(cb_z_in);
            const uint32_t z_row = (item_nb(idx) * St + item_q0(idx)) * NQH + nq;
            uint32_t pace_cnt = 0;
            for (uint32_t m = 0; m < Sq_chunk_t; ++m, zp += zin_tb) {
                const uint32_t zm = m < valid_q_tiles ? m : 0;
                noc_async_read_page(z_row + zm * NQH, zin_acc, zp);
                if constexpr (READ_PACE > 0) {
                    if (++pace_cnt == READ_PACE && m + 1 < Sq_chunk_t) {
                        noc_async_read_barrier();
                        pace_cnt = 0;
                    }
                }
            }
        }
#endif
#else
        (void)idx;
#endif
    };

    for (uint32_t i = 0; i < total_items; ++i) {
        const uint32_t nb = item_nb(i);
        const uint32_t q0_cur = item_q0(i);
        if (i > 0) {
            cb_wait_front(cb_z_out, Sq_chunk_t);
#if ZT_SPLIT
            // Release NCRISC immediately so it copies+sends [brisc_m_hi, valid_q_tiles).
            asm volatile("" ::: "memory");
            *zt_go_ptr = i;
#endif
#if ZIN_EARLY && ZIN_PREFETCH
            // Compute popped cb_z_in(i - 1) before pushing cb_z_out(i - 1), so cb_z_in is free now.
            issue_zin_reads(i);
#endif
#if DEFERRED_GATE
#if ZT_VAR_BLK
            if constexpr (ZT_OUT != 0) {
                stage_zt_row_v2(i - 1);
            } else {
                drain_zout_body(item_nb(i - 1), i - 1);
            }
#else
            drain_zout_body(item_nb(i - 1), i - 1);
#endif
#endif
        }
#if ZIN_EARLY && ZIN_PREFETCH
        if (i == 0) {
            issue_zin_reads(i);
        }
#else
        issue_zin_reads(i);
#endif
        cb_wait_front(cb_out, Sq_chunk_t);
#if DEFERRED_GATE
        const uint32_t next_g_idx = i + 2;
#else
        const uint32_t next_g_idx = i + 1;
#endif
        const bool need_g = (next_g_idx < total_items);
#if ZIN_PREFETCH && !(TAIL_ABL & 4)
        // Compute already popped cb_gate_in(i) before pushing cb_out(i): prefetch g(next_g_idx) during AG(i).
        if (need_g) {
            cb_reserve_back(cb_gate_in, Sq_chunk_t);
#if !(TAIL_ABL & 256)
            uint32_t gp = get_write_ptr(cb_gate_in);
            const uint32_t g_base = (item_nb(next_g_idx) * NQH + nq) * g_stride_t + item_q0(next_g_idx);
            uint32_t pace_cnt = 0;
            for (uint32_t m = 0; m < Sq_chunk_t; ++m, gp += g_tb) {
                const uint32_t gm = m < valid_q_tiles ? m : 0;
                noc_async_read_page(g_base + gm, g_acc, gp);
                if constexpr (READ_PACE > 0) {
                    if (++pace_cnt == READ_PACE && m + 1 < Sq_chunk_t) {
                        noc_async_read_barrier();
                        pace_cnt = 0;
                    }
                }
            }
#endif
        }
#endif

#if !(TAIL_ABL & 2)
        const uint32_t src = get_read_ptr(cb_out);
#if !(TAIL_ABL & 16)
#ifdef ARCH_BLACKHOLE
        noc_async_write_one_packet_with_trid(src, self_y_dst_noc, y_bytes, TRID_AG);
#else
        noc_async_write(src, self_y_dst_noc, y_bytes);
#endif
#endif
        if (i > 0) {
            noc_semaphore_inc(pair_ready_noc, 1);
            noc_semaphore_inc(prev_ready_noc, 1);
            noc_semaphore_wait_min(ready_sem_ptr, i * 2);
        }
#if !(TAIL_ABL & 16)
#ifdef ARCH_BLACKHOLE
        noc_async_write_one_packet_with_trid(src, pair_y_dst_noc, y_bytes, TRID_AG);
        noc_async_write_barrier_with_trid(TRID_AG);
#else
        noc_async_write(src, pair_y_dst_noc, y_bytes);
        noc_async_write_barrier();
#endif
#endif
        cb_pop_front(cb_out, Sq_chunk_t);
        noc_semaphore_inc(pair_done_noc, 1);
        noc_semaphore_wait_min(pair_done_sem_ptr, i + 1);

        constexpr uint32_t RING_SIZE = NQH / 2;
        constexpr uint32_t RING_STEPS = RING_SIZE - 1;
        const uint32_t ring_base = i * RING_STEPS;
        for (uint32_t s = 0; s < RING_STEPS; ++s) {
            if (s > 0) {
                noc_semaphore_wait_min(ring_done_sem_ptr, ring_base + s);
            }
#if !(TAIL_ABL & 16)
            const uint32_t send_pair = (ring_pos + s) % RING_SIZE;
            const uint32_t off = send_pair * pair_stride;
#ifdef ARCH_BLACKHOLE
            noc_async_write_one_packet_with_trid(y_all_base + off, next_y_all_noc_base + off, y_bytes, TRID_AG);
            noc_async_write_one_packet_with_trid(
                y_all_base + off + slot_stride, next_y_all_noc_base + off + slot_stride, y_bytes, TRID_AG);
            noc_async_write_barrier_with_trid(TRID_AG);
#else
            if (valid_q_tiles == Sq_chunk_t) {
                noc_async_write(y_all_base + off, next_y_all_noc_base + off, pair_stride);
            } else {
                noc_async_write(y_all_base + off, next_y_all_noc_base + off, y_bytes);
                noc_async_write(
                    y_all_base + off + slot_stride, next_y_all_noc_base + off + slot_stride, y_bytes);
            }
            noc_async_write_barrier();
#endif
#endif
            noc_semaphore_inc(next_ring_done_noc, 1);
        }
        noc_semaphore_wait_min(ring_done_sem_ptr, ring_base + RING_STEPS);
#else
        cb_pop_front(cb_out, Sq_chunk_t);
#endif

#if (TAIL_ABL & 2) || (TAIL_ABL & 16)
        noc_async_write_barrier();
#endif

        // Single-barrier read of g(next_g_nb) and z_in(nb) into already-reserved cb_z_in (when not prefetched).
#if !ZIN_PREFETCH
#if !(TAIL_ABL & 4)
        if (need_g) {
            cb_reserve_back(cb_gate_in, Sq_chunk_t);
#if !(TAIL_ABL & 256)
            uint32_t gp = get_write_ptr(cb_gate_in);
            const uint32_t g_base = (item_nb(next_g_idx) * NQH + nq) * g_stride_t + item_q0(next_g_idx);
            uint32_t pace_cnt = 0;
            for (uint32_t m = 0; m < Sq_chunk_t; ++m, gp += g_tb) {
                const uint32_t gm = m < valid_q_tiles ? m : 0;
                noc_async_read_page(g_base + gm, g_acc, gp);
                if constexpr (READ_PACE > 0) {
                    if (++pace_cnt == READ_PACE) {
                        noc_async_read_barrier();
                        pace_cnt = 0;
                    }
                }
            }
#endif
        }
#endif
#if !(TAIL_ABL & 8)
        uint32_t zp = get_write_ptr(cb_z_in);
        const uint32_t z_row = (nb * St + q0_cur) * NQH + nq;
        uint32_t z_pace_cnt = 0;
        for (uint32_t m = 0; m < Sq_chunk_t; ++m, zp += zin_tb) {
            const uint32_t zm = m < valid_q_tiles ? m : 0;
            noc_async_read_page(z_row + zm * NQH, zin_acc, zp);
            if constexpr (READ_PACE > 0) {
                if (++z_pace_cnt == READ_PACE) {
                    noc_async_read_barrier();
                    z_pace_cnt = 0;
                }
            }
        }
#endif
#endif
#if (!(TAIL_ABL & 4) && !(TAIL_ABL & 256)) || !(TAIL_ABL & 8)
        noc_async_read_barrier();
#endif
#if !(TAIL_ABL & 4)
        if (need_g) {
            cb_push_back(cb_gate_in, Sq_chunk_t);
        }
#endif
        cb_push_back(cb_z_in, Sq_chunk_t);

#if ZT_VAR_BLK && DEFERRED_GATE
        if (i > 0) {
            if constexpr (ZT_OUT != 0) {
                advance_zt_v2(i - 1);
            }
        }
#elif !DEFERRED_GATE
        if (i > 0) {
#if ZT_VAR_BLK
            if constexpr (ZT_OUT != 0) {
                stage_zt_row_v2(i - 1);
                advance_zt_v2(i - 1);
            } else {
                drain_zout_body(item_nb(i - 1), i - 1);
            }
#else
            drain_zout_body(item_nb(i - 1), i - 1);
#endif
        }
#endif
    }

    cb_wait_front(cb_z_out, Sq_chunk_t);
#if ZT_SPLIT
    asm volatile("" ::: "memory");
    *zt_go_ptr = total_items;
#endif
#if ZT_VAR_BLK
    if constexpr (ZT_OUT != 0) {
        stage_zt_row_v2(total_items - 1);
        advance_zt_v2(total_items - 1);
#if !(TAIL_ABL & 8)
        if (has_prev && prev_sent < q_total_b && brisc_m_hi > 0) {
            send_zt_len_q(prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, prev_sent, q_total_b);
        }
#endif
    } else {
        drain_zout_body(item_nb(total_items - 1), total_items - 1);
    }
#else
    drain_zout_body(item_nb(total_items - 1), total_items - 1);
#if !ZT_STAGE_1
    if constexpr (ZT_OUT != 0) {
        if (brisc_m_hi > 0) {
            send_zt(local_batch_end - R, t_base + (((num_rows - 1) / R) & 1) * STAGE, 0, brisc_m_hi * 32);
        }
    }
#endif
#endif
#ifdef ARCH_BLACKHOLE
    noc_async_write_barrier_with_trid(TRID_ZOUT);
    noc_async_write_set_trid(0);
#endif
    noc_async_write_barrier();
}
