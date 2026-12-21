// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dedicated reader (NCRISC / NOC_0) for `triatt_sdpa_tail`.
//
// Reads persistent mask once, streams Q/K/V (with optional KV_CHAIN_EVERY_BATCH forwarding),
// and under ZT_SPLIT shares the z^T L1 transpose copy + DRAM writes with BRISC/NOC_1 on
// disjoint q-tile ranges [split_m, valid_q_tiles) so both NoCs and both dataflow RISCs run
// at ~50/50 utilization instead of BRISC doing 3x the work while NCRISC sits 67% idle.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../triatt_sdpa/dataflow/dataflow_common.hpp"

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif
#ifndef QKV_PITCH_T
#define QKV_PITCH_T 0
#endif
#ifndef ZT_SPLIT
#define ZT_SPLIT 0
#endif
#ifndef ZT_OUT_B8
#define ZT_OUT_B8 0
#endif
#ifndef ZT_VAR_BLK
#define ZT_VAR_BLK 0
#endif
#ifndef KV_TRID
#define KV_TRID 0
#endif
#ifndef READ_PACE
#define READ_PACE 0
#endif
#ifndef Q_LOOP_GROUPS
#define Q_LOOP_GROUPS 0
#endif
#ifndef MASK_ALL
#define MASK_ALL 0
#endif

template <uint32_t tile_bytes, bool transpose, typename ReaderType>
FORCE_INLINE uint32_t read_chunk_for_forwarding(
    const ReaderType& reader,
    const uint32_t cb_id,
    uint32_t start_tile_id,
    const uint32_t src_rows,
    const uint32_t src_cols,
    const uint32_t dst_rows,
    const uint32_t dst_cols) {
    const uint32_t num_tiles = dst_rows * dst_cols;
    cb_reserve_back(cb_id, num_tiles);
    const uint32_t base_write_ptr = get_write_ptr(cb_id);
    const uint32_t outer_ptr_stride = transpose ? tile_bytes : dst_cols * tile_bytes;
    const uint32_t inner_ptr_stride = transpose ? tile_bytes * dst_rows : tile_bytes;

    uint32_t tile_id = start_tile_id;
    uint32_t pace_cnt = 0;
    for (uint32_t row = 0; row < src_rows; ++row) {
        uint32_t write_ptr = base_write_ptr + row * outer_ptr_stride;
        for (uint32_t col = 0; col < src_cols; ++col) {
            noc_async_read_tile(tile_id++, reader, write_ptr);
            write_ptr += inner_ptr_stride;
            if constexpr (READ_PACE > 0) {
                if (++pace_cnt == READ_PACE) {
                    noc_async_read_barrier();
                    pace_cnt = 0;
                }
            }
        }
    }
    for (uint32_t row = 0; row < dst_rows; ++row) {
        for (uint32_t col = 0; col < dst_cols; ++col) {
            if (row < src_rows && col < src_cols) {
                continue;
            }
            uint32_t tile_idx = transpose ? col * dst_rows + row : row * dst_cols + col;
            fill_tile_zeros<tile_bytes, false>(cb_id, tile_idx);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_id, num_tiles);
    return base_write_ptr;
}

void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t NQH = get_compile_time_arg_val(1);
    constexpr uint32_t NKH = get_compile_time_arg_val(2);
    constexpr uint32_t NVH = get_compile_time_arg_val(3);
    constexpr uint32_t Sqt = get_compile_time_arg_val(4);
    constexpr uint32_t Skt = get_compile_time_arg_val(5);
    constexpr uint32_t valid_Sqt = get_compile_time_arg_val(6);
    constexpr uint32_t valid_Skt = get_compile_time_arg_val(7);
    constexpr uint32_t DHt = get_compile_time_arg_val(8);
    constexpr uint32_t vDHt = get_compile_time_arg_val(9);
    constexpr uint32_t Sq_chunk_t = get_compile_time_arg_val(10);
    constexpr uint32_t q_num_chunks = get_compile_time_arg_val(11);
    constexpr uint32_t Sk_chunk_t = get_compile_time_arg_val(12);
    constexpr uint32_t k_num_chunks = get_compile_time_arg_val(13);
    constexpr uint32_t num_cores = get_compile_time_arg_val(14);
    constexpr uint32_t broadcast_provided_mask_heads = get_compile_time_arg_val(18) == 1;
    constexpr uint32_t use_padded_mask = get_compile_time_arg_val(19) == 1;
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(26);
    constexpr uint32_t sender_semaphore_id = get_compile_time_arg_val(27);
    constexpr uint32_t receiver_semaphore_id = get_compile_time_arg_val(28);
    constexpr uint32_t valid_semaphore_id = get_compile_time_arg_val(29);

    constexpr auto q_args = TensorAccessorArgs<31>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
#if ZT_SPLIT
    constexpr uint32_t zt_ct_off = mask_args.next_compile_time_args_offset();
    constexpr uint32_t Bt = get_compile_time_arg_val(zt_ct_off + 0);
    constexpr uint32_t R = get_compile_time_arg_val(zt_ct_off + 1);
    constexpr uint32_t ZT_GO_SEM_ID = get_compile_time_arg_val(zt_ct_off + 2);
    constexpr uint32_t ZT_DONE_SEM_ID = get_compile_time_arg_val(zt_ct_off + 3);
    constexpr uint32_t ZT_SPLIT_M = get_compile_time_arg_val(zt_ct_off + 4);
    constexpr auto zout_args = TensorAccessorArgs<zt_ct_off + 5>();
#endif

    // Runtime args keep indices 0..3 identical to reader_interleaved (q, k, v, mask);
    // slot 4 carries zout_addr (unused page_table_addr in reader_interleaved), slot 5 carries valid_q_tiles.
    uint32_t argidx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t k_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t zout_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t valid_q_tiles = get_arg_val<uint32_t>(argidx++);
    argidx++;  // slot 6 (unused)
    argidx++;  // slot 7 (core_id)
    const uint32_t local_batch_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_nh_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_nh_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_q_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_q_end = get_arg_val<uint32_t>(argidx++);
    argidx += 3;  // num_phases, chunked_offset_1, read_offset_1

    const uint32_t is_chain_participant = get_arg_val<uint32_t>(argidx++);
    const uint32_t is_injector = get_arg_val<uint32_t>(argidx++);
    const uint32_t is_sink = get_arg_val<uint32_t>(argidx++);
    argidx++;  // chain_batch
    const uint32_t chain_head = get_arg_val<uint32_t>(argidx++);
    argidx += 2;  // chain_q_chunk_start, chain_q_chunk_count
    const uint32_t prev_physical_x = get_arg_val<uint32_t>(argidx++);
    const uint32_t prev_physical_y = get_arg_val<uint32_t>(argidx++);
    const uint32_t next_physical_x = get_arg_val<uint32_t>(argidx++);
    const uint32_t next_physical_y = get_arg_val<uint32_t>(argidx++);
    const uint32_t next_core_q_chunks = get_arg_val<uint32_t>(argidx++);

    if (local_batch_start >= local_batch_end || local_nh_start >= local_nh_end || local_q_start >= local_q_end) {
        return;
    }

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * vDHt;
    constexpr uint32_t mask_chunk_tiles = Sq_chunk_t * Sk_chunk_t;

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t mask_tile_bytes = get_tile_size(cb_mask_in);

    constexpr uint32_t q_heads_per_k = NQH / NKH;
    constexpr uint32_t q_heads_per_v = NQH / NVH;
    constexpr uint32_t q_num_subblocks = Sq_chunk_t / qk_subblock_h;
    constexpr bool use_q_subblock_push = (q_num_subblocks > 1);
    constexpr uint32_t barrier_threshold = (READ_PACE > 0) ? READ_PACE : 64;

    const auto q_reader = TensorAccessor(q_args, q_addr, q_tile_bytes);
    const auto k_reader = TensorAccessor(k_args, k_addr, k_tile_bytes);
    const auto v_reader = TensorAccessor(v_args, v_addr, v_tile_bytes);
    const auto mask_reader = TensorAccessor(mask_args, mask_addr, mask_tile_bytes);

    const auto q_tile_shape = TensorTileShape(B, NQH, valid_Sqt + QKV_PITCH_T, DHt);
    const auto k_tile_shape = TensorTileShape(B, NKH, valid_Skt + QKV_PITCH_T, DHt);
    const auto v_tile_shape = TensorTileShape(B, NVH, valid_Skt + QKV_PITCH_T, vDHt);

    volatile tt_l1_ptr uint32_t* sender_semaphore_addr_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* receiver_semaphore_addr_ptr = nullptr;
    uint64_t sender_semaphore_noc_addr = 0;
    uint64_t receiver_semaphore_noc_addr = 0;
    uint32_t valid_semaphore_addr = 0;
    if (is_chain_participant) {
        const uint32_t sender_semaphore_addr = get_semaphore(sender_semaphore_id);
        const uint32_t receiver_semaphore_addr = get_semaphore(receiver_semaphore_id);
        valid_semaphore_addr = get_semaphore(valid_semaphore_id);
        sender_semaphore_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_semaphore_addr);
        receiver_semaphore_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_semaphore_addr);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_semaphore_addr) = VALID;
        sender_semaphore_noc_addr = get_noc_addr(prev_physical_x, prev_physical_y, sender_semaphore_addr);
        receiver_semaphore_noc_addr = get_noc_addr(next_physical_x, next_physical_y, receiver_semaphore_addr);
    }

    const uint32_t nq = local_nh_start;
    uint32_t q_chunk = local_q_start;
    uint32_t q0 = q_chunk * Sq_chunk_t;
    uint32_t q_row_start_tile = std::min(q0, valid_Sqt);
    uint32_t q_row_end_tile = std::min(q_row_start_tile + Sq_chunk_t, valid_Sqt);
    uint32_t q_row_tile_count = q_row_end_tile - q_row_start_tile;
    const uint32_t num_rows = local_batch_end - local_batch_start;
    const uint32_t k_head = nq / q_heads_per_k;
    const uint32_t v_head = nq / q_heads_per_v;
    const uint32_t kv_row_tile_count = std::min(Sk_chunk_t, valid_Skt);

    const bool chain_match = (nq == chain_head);
    const bool should_forward = is_chain_participant && !is_sink && chain_match && (0 < next_core_q_chunks);
    const bool should_receive = is_chain_participant && !is_injector && chain_match;

#if ZT_SPLIT
    constexpr uint32_t cb_z_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_t_scratch = tt::CBIndex::c_19;
    const auto zout_acc = TensorAccessor(zout_args, zout_addr);
    const uint32_t z_row_base = get_read_ptr(cb_z_out);  // 1-slot CB: base address is invariant
    const uint32_t t_base = get_write_ptr(cb_t_scratch);
    const uint32_t z_tb = get_tile_size(cb_z_out);
    constexpr uint32_t ROW = 16 * 2;
    constexpr uint32_t FACE = 16 * ROW;
    constexpr uint32_t SEG = R * ROW;
    #if ZT_OUT_B8
    constexpr uint32_t B8_MANT_FACE = R * 16;
    constexpr uint32_t B8_Q_STRIDE = 32 + 2 * B8_MANT_FACE;
    const uint32_t STAGE = (32 * ((Q_LOOP_GROUPS == 2) ? Sqt : Sq_chunk_t) * B8_Q_STRIDE + 1087) / 1088 * 1088;
#else
    const uint32_t STAGE = R * ((Q_LOOP_GROUPS == 2) ? Sqt : Sq_chunk_t) * get_tile_size(cb_t_scratch);
#endif
    volatile tt_l1_ptr uint32_t* zt_go_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ZT_GO_SEM_ID));
    volatile tt_l1_ptr uint32_t* zt_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ZT_DONE_SEM_ID));
    const uint32_t m_lo = (Q_LOOP_GROUPS == 2) ? ZT_SPLIT_M : ((ZT_SPLIT_M < valid_q_tiles) ? ZT_SPLIT_M : valid_q_tiles);
    const uint32_t m_hi = (Q_LOOP_GROUPS == 2) ? Sqt : valid_q_tiles;
    const uint32_t q_base_n = m_lo * 32;
    const uint32_t q_cnt_n = (m_hi - m_lo) * 32;
    const uint32_t per_row_n = q_cnt_n / R;
#ifdef ARCH_BLACKHOLE
    constexpr uint32_t TRID_ZOUT = 2;
#endif
    auto send_zt_len_q = [&](uint32_t q0_arg, uint32_t b0, uint32_t len, uint32_t stage, uint32_t q_lo, uint32_t q_hi) {
        if (q_lo >= q_hi || len == 0) {
            return;
        }
        const uint32_t bt = b0 / 32;
        const uint32_t r0 = b0 % 32;
        const uint32_t off = ((r0 >> 4) * 2) * FACE + (r0 & 15) * ROW;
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
#if ZT_VAR_BLK
    const uint32_t per_row_n_v2 = (Q_LOOP_GROUPS == 2) ? ((q_cnt_n + R * q_num_chunks - 1) / (R * q_num_chunks)) : (q_cnt_n / R);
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
#endif

    auto drain_zt_half = [&](uint32_t nb_out, uint32_t out_idx) {
        noc_semaphore_wait_min(zt_go_ptr, out_idx + 1);
#if !(TAIL_ABL & 8)
#if ZT_VAR_BLK
#if Q_LOOP_GROUPS == 2
        const uint32_t qi_out = out_idx % q_num_chunks;
        const uint32_t q0_out_tile = qi_out * Sq_chunk_t;
        if (cur_len == 0 && qi_out == 0 && need_flush_buf[cur_buf] && q_cnt_n > 0) {
#else
        if (cur_len == 0 && need_flush_buf[cur_buf] && q_cnt_n > 0) {
#endif
#ifdef ARCH_BLACKHOLE
            noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
            noc_async_writes_flushed();
#endif
            need_flush_buf[0] = false;
            need_flush_buf[1] = false;
        }
        const uint32_t r = cur_len;
        const uint32_t e_off = cur_b0 & 15;
        const uint32_t stage = t_base + cur_buf * STAGE;
#else
        const uint32_t r = out_idx & (R - 1);
        const uint32_t e_off = 0;
        const uint32_t blk = out_idx / R;
        if (r == 0 && blk > 0) {
#ifdef ARCH_BLACKHOLE
            noc_async_write_flushed_with_trid(TRID_ZOUT);
#else
            noc_async_writes_flushed();
#endif
        }
        const uint32_t stage = t_base + (blk & 1) * STAGE;
#endif
#if Q_LOOP_GROUPS == 2
        for (uint32_t ml = 0; ml < ((TAIL_ABL & 128) ? 0 : Sq_chunk_t); ++ml) {
            const uint32_t m = q0_out_tile + ml;
            if (m < m_lo || m >= m_hi) {
                continue;
            }
            const uint32_t src_tile = z_row_base + ml * z_tb;
#else
        for (uint32_t m = m_lo; m < ((TAIL_ABL & 128) ? m_lo : m_hi); ++m) {
            const uint32_t src_tile = z_row_base + m * z_tb;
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
        *zt_done_ptr = out_idx + 1;
#if ZT_VAR_BLK
#if Q_LOOP_GROUPS == 2
        const bool end_q_row = (qi_out + 1 == q_num_chunks);
        const uint32_t new_len = end_q_row ? (cur_len + 1) : cur_len;
        const bool close_blk = end_q_row && ((((nb_out + 1) & (R - 1)) == 0) || (nb_out + 1 == local_batch_end));
        const uint32_t q0_out = 0;
        const bool end_q_grp = false;
#elif Q_LOOP_GROUPS == 1
        const uint32_t new_len = cur_len + 1;
        const uint32_t item_i = out_idx % num_rows;
        const uint32_t q0_out = (out_idx / num_rows) * Sq_chunk_t;
        const bool end_q_grp = (item_i + 1 == num_rows);
        const bool close_blk = (((nb_out + 1) & (R - 1)) == 0) || end_q_grp;
#else
        const uint32_t new_len = cur_len + 1;
        const uint32_t q0_out = q0;
        const bool end_q_grp = (nb_out + 1 == local_batch_end);
        const bool close_blk = (((nb_out + 1) & (R - 1)) == 0) || end_q_grp;
#endif
        if (close_blk) {
            if (has_prev && prev_sent < q_cnt_n && q_cnt_n > 0) {
                send_zt_len_q(prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, q_base_n + prev_sent, q_base_n + q_cnt_n);
                need_flush_buf[prev_buf] = true;
            }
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
            if (has_prev && prev_sent < q_cnt_n && q_cnt_n > 0) {
                uint32_t end_q = prev_sent + per_row_n_v2;
                if (end_q > q_cnt_n) {
                    end_q = q_cnt_n;
                }
                send_zt_len_q((Q_LOOP_GROUPS == 2) ? 0 : prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, q_base_n + prev_sent, q_base_n + end_q);
                prev_sent = end_q;
                if (prev_sent >= q_cnt_n) {
                    has_prev = false;
                    need_flush_buf[prev_buf] = true;
                }
            }
        }
#else
        if (blk > 0) {
            send_zt(nb_out - r - R, t_base + ((blk - 1) & 1) * STAGE, q_base_n + r * per_row_n,
                    q_base_n + (r + 1) * per_row_n);
        }
#endif
#else
        (void)nb_out;
        *zt_done_ptr = out_idx + 1;
#endif
    };
#else
    (void)zout_addr;
    (void)valid_q_tiles;
#endif

    auto preload_mask = [&](uint32_t q0_arg) {
        cb_reserve_back(cb_mask_in, mask_chunk_tiles);
        uint32_t pm_write_ptr = get_write_ptr(cb_mask_in);
        uint32_t pm_barrier = 0;
        uint32_t pm_tile = 0;
        uint32_t pm_row_start = q0_arg * valid_Skt;
        if constexpr (!broadcast_provided_mask_heads) {
            pm_row_start += nq * valid_Sqt * valid_Skt;
        }
        for (uint32_t row = 0; row < Sq_chunk_t; ++row) {
            const bool q_valid = !use_padded_mask || (q0_arg + row < valid_Sqt);
            for (uint32_t col = 0; col < Sk_chunk_t; ++col) {
                if (q_valid && (!use_padded_mask || col < valid_Skt)) {
                    noc_async_read_tile(pm_row_start + col, mask_reader, pm_write_ptr);
                } else {
                    fill_neginf_tile<mask_tile_bytes>(cb_mask_in, pm_tile);
                }
                pm_write_ptr += mask_tile_bytes;
                pm_tile++;
                if (++pm_barrier == barrier_threshold) {
                    noc_async_read_barrier();
                    pm_barrier = 0;
                }
            }
            if (q_valid) {
                pm_row_start += valid_Skt;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_mask_in, mask_chunk_tiles);
    };

#if Q_LOOP_GROUPS == 2
#if MASK_ALL
    for (uint32_t mq = 0; mq < q_num_chunks; ++mq) {
        preload_mask(mq * Sq_chunk_t);
    }
#endif
    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t nb = local_batch_start + r;
        const uint32_t k_start_tile_id_r = k_tile_shape.id_of(nb, k_head, 0, 0);
        const uint32_t v_start_tile_id_r = v_tile_shape.id_of(nb, v_head, 0, 0);
        read_chunk_with_padding<k_tile_bytes>(
            k_reader, cb_k_in, k_start_tile_id_r, kv_row_tile_count, DHt, Sk_chunk_t, DHt, barrier_threshold, true);
        read_chunk_with_padding<v_tile_bytes>(
            v_reader, cb_v_in, v_start_tile_id_r, kv_row_tile_count, vDHt, Sk_chunk_t, vDHt, barrier_threshold, false);
        for (uint32_t qi = 0; qi < q_num_chunks; ++qi) {
            const uint32_t i = r * q_num_chunks + qi;
            q_chunk = qi;
            q0 = qi * Sq_chunk_t;
            q_row_start_tile = std::min(q0, valid_Sqt);
            q_row_end_tile = std::min(q_row_start_tile + Sq_chunk_t, valid_Sqt);
            q_row_tile_count = q_row_end_tile - q_row_start_tile;
#if !MASK_ALL
            preload_mask(q0);
#endif
#elif Q_LOOP_GROUPS == 1
    for (uint32_t qi = 0; qi < q_num_chunks; ++qi) {
        q_chunk = qi;
        q0 = qi * Sq_chunk_t;
        q_row_start_tile = std::min(q0, valid_Sqt);
        q_row_end_tile = std::min(q_row_start_tile + Sq_chunk_t, valid_Sqt);
        q_row_tile_count = q_row_end_tile - q_row_start_tile;
        preload_mask(q0);
        for (uint32_t r = 0; r < num_rows; ++r) {
            const uint32_t i = qi * num_rows + r;
            const uint32_t nb = local_batch_start + r;
#else
    // Persistent mask preload (once per kernel call).
    preload_mask(q0);

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t nb = local_batch_start + i;
#endif
        uint32_t q_read_tile_id = q_tile_shape.id_of(nb, nq, q_row_start_tile, 0);
        const uint32_t k_start_tile_id = k_tile_shape.id_of(nb, k_head, 0, 0);
        const uint32_t v_start_tile_id = v_tile_shape.id_of(nb, v_head, 0, 0);

        if constexpr (!use_q_subblock_push) {
            read_chunk_with_padding<q_tile_bytes>(
                q_reader, cb_q_in, q_read_tile_id, q_row_tile_count, DHt, Sq_chunk_t, DHt, barrier_threshold);
        }

#if Q_LOOP_GROUPS != 2
        // K
        uint32_t cb_k_start_address = 0;
        if (should_receive) {
            cb_reserve_back(cb_k_in, k_chunk_tiles);
            cb_k_start_address = get_write_ptr(cb_k_in);
            noc_semaphore_set(receiver_semaphore_addr_ptr, INVALID);
            noc_semaphore_inc(sender_semaphore_noc_addr, 1);
            noc_semaphore_wait(receiver_semaphore_addr_ptr, VALID);
            cb_push_back(cb_k_in, k_chunk_tiles);
        } else if (should_forward) {
            cb_k_start_address = read_chunk_for_forwarding<k_tile_bytes, true>(
                k_reader, cb_k_in, k_start_tile_id, kv_row_tile_count, DHt, Sk_chunk_t, DHt);
        } else {
            read_chunk_with_padding<k_tile_bytes>(
                k_reader, cb_k_in, k_start_tile_id, kv_row_tile_count, DHt, Sk_chunk_t, DHt, barrier_threshold, true);
        }
        if (should_forward) {
            noc_semaphore_wait(sender_semaphore_addr_ptr, 1);
            noc_semaphore_set(sender_semaphore_addr_ptr, 0);
            uint64_t k_unicast_data_addr = get_noc_addr(next_physical_x, next_physical_y, cb_k_start_address);
#if KV_TRID && defined(ARCH_BLACKHOLE)
            constexpr uint32_t TRID_KV = 1;
            constexpr uint32_t k_total_bytes = k_chunk_tiles * k_tile_bytes;
            for (uint32_t off = 0; off < k_total_bytes; off += NOC_MAX_BURST_SIZE) {
                uint32_t chunk = k_total_bytes - off;
                if (chunk > NOC_MAX_BURST_SIZE) {
                    chunk = NOC_MAX_BURST_SIZE;
                }
                noc_async_write_one_packet_with_trid(cb_k_start_address + off, k_unicast_data_addr + off, chunk, TRID_KV);
            }
            noc_async_write_set_trid(0);
            noc_async_write_flushed_with_trid(TRID_KV);
#else
            noc_async_write(cb_k_start_address, k_unicast_data_addr, k_chunk_tiles * k_tile_bytes);
            noc_async_writes_flushed();
#endif
            noc_semaphore_set_remote(valid_semaphore_addr, receiver_semaphore_noc_addr);
        }

#endif
        // Q subblock push (1st subblock early, rest in one burst).
        if constexpr (use_q_subblock_push) {
            read_q_subblock<q_tile_bytes>(
                q_reader, cb_q_in, q_read_tile_id, 0, qk_subblock_h, q_row_tile_count, DHt, DHt, barrier_threshold);
            if constexpr (Sq_chunk_t > qk_subblock_h) {
                read_q_subblock<q_tile_bytes>(
                    q_reader,
                    cb_q_in,
                    q_read_tile_id,
                    qk_subblock_h,
                    Sq_chunk_t - qk_subblock_h,
                    q_row_tile_count,
                    DHt,
                    DHt,
                    barrier_threshold);
            }
        }

#if Q_LOOP_GROUPS != 2
        // V
        uint32_t cb_v_start_address = 0;
        if (should_receive) {
            cb_reserve_back(cb_v_in, v_chunk_tiles);
            cb_v_start_address = get_write_ptr(cb_v_in);
            noc_semaphore_set(receiver_semaphore_addr_ptr, INVALID);
            noc_semaphore_inc(sender_semaphore_noc_addr, 1);
            noc_semaphore_wait(receiver_semaphore_addr_ptr, VALID);
            cb_push_back(cb_v_in, v_chunk_tiles);
        } else if (should_forward) {
            cb_v_start_address = read_chunk_for_forwarding<v_tile_bytes, false>(
                v_reader, cb_v_in, v_start_tile_id, kv_row_tile_count, vDHt, Sk_chunk_t, vDHt);
        } else {
            read_chunk_with_padding<v_tile_bytes>(
                v_reader, cb_v_in, v_start_tile_id, kv_row_tile_count, vDHt, Sk_chunk_t, vDHt, barrier_threshold, false);
        }
        if (should_forward) {
            noc_semaphore_wait(sender_semaphore_addr_ptr, 1);
            noc_semaphore_set(sender_semaphore_addr_ptr, 0);
            uint64_t v_unicast_data_addr = get_noc_addr(next_physical_x, next_physical_y, cb_v_start_address);
#if KV_TRID && defined(ARCH_BLACKHOLE)
            constexpr uint32_t TRID_KV = 1;
            constexpr uint32_t v_total_bytes = v_chunk_tiles * v_tile_bytes;
            for (uint32_t off = 0; off < v_total_bytes; off += NOC_MAX_BURST_SIZE) {
                uint32_t chunk = v_total_bytes - off;
                if (chunk > NOC_MAX_BURST_SIZE) {
                    chunk = NOC_MAX_BURST_SIZE;
                }
                noc_async_write_one_packet_with_trid(cb_v_start_address + off, v_unicast_data_addr + off, chunk, TRID_KV);
            }
            noc_async_write_set_trid(0);
            noc_async_write_flushed_with_trid(TRID_KV);
#else
            noc_async_write(cb_v_start_address, v_unicast_data_addr, v_chunk_tiles * v_tile_bytes);
            noc_async_writes_flushed();
#endif
            noc_semaphore_set_remote(valid_semaphore_addr, receiver_semaphore_noc_addr);
        }

#endif
#if ZT_SPLIT
        // 2-row lag: q_buf=k_buf=v_buf=2, so Q/K/V(i) are already pushed before draining z^T(i - 2).
        // NCRISC then copies+sends z^T(i - 2) in parallel with compute's sdpa(i - 1) and BRISC's z^T(i - 2).
        if (i >= 2) {
#if Q_LOOP_GROUPS == 2
            drain_zt_half(local_batch_start + ((i - 2) / q_num_chunks), i - 2);
#elif Q_LOOP_GROUPS == 1
            drain_zt_half(local_batch_start + ((i - 2) % num_rows), i - 2);
#else
            drain_zt_half(nb - 2, i - 2);
#endif
        }
#endif
    }
#if Q_LOOP_GROUPS
    }
#endif

#if ZT_SPLIT
#if Q_LOOP_GROUPS == 2
    const uint32_t total_items = num_rows * q_num_chunks;
    if (total_items >= 2) {
        drain_zt_half(local_batch_start + ((total_items - 2) / q_num_chunks), total_items - 2);
    }
    drain_zt_half(local_batch_start + ((total_items - 1) / q_num_chunks), total_items - 1);
#elif Q_LOOP_GROUPS == 1
    const uint32_t total_items = num_rows * q_num_chunks;
    if (total_items >= 2) {
        drain_zt_half(local_batch_start + ((total_items - 2) % num_rows), total_items - 2);
    }
    drain_zt_half(local_batch_start + ((total_items - 1) % num_rows), total_items - 1);
#else
    if (num_rows >= 2) {
        drain_zt_half(local_batch_end - 2, num_rows - 2);
    }
    drain_zt_half(local_batch_end - 1, num_rows - 1);
#endif
#if !(TAIL_ABL & 8)
#if ZT_VAR_BLK
    if (has_prev && prev_sent < q_cnt_n && q_cnt_n > 0) {
        send_zt_len_q(prev_q0, prev_b0, prev_len, t_base + prev_buf * STAGE, q_base_n + prev_sent, q_base_n + q_cnt_n);
    }
#else
    send_zt(local_batch_end - R, t_base + (((num_rows - 1) / R) & 1) * STAGE, q_base_n, q_base_n + q_cnt_n);
#endif
#ifdef ARCH_BLACKHOLE
    noc_async_write_barrier_with_trid(TRID_ZOUT);
    noc_async_write_set_trid(0);
#endif
    noc_async_write_barrier();
#endif
#else
#if KV_TRID && defined(ARCH_BLACKHOLE)
    noc_async_write_barrier();
#endif
#endif
}
