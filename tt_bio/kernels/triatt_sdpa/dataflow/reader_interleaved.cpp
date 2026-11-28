// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "dataflow_common.hpp"

#ifndef TAIL_ABL
#define TAIL_ABL 0
#endif

#ifdef ABLATE_KVREAD
// INSTRUMENT (TT_BIO_TRIATT_ABLATE=KVREAD), wrong values on purpose: the K and V chunks are pushed
// without their DRAM reads, so the arm's time is the call without the K/V traffic.
template <uint32_t tile_bytes, typename ReaderType>
uint32_t kv_read(const ReaderType&, const uint32_t cb_id, uint32_t, const uint32_t, const uint32_t,
                 const uint32_t dst_rows, const uint32_t dst_cols, const uint32_t, const bool = false,
                 const uint32_t = 0) {
    cb_reserve_back(cb_id, dst_rows * dst_cols);
    cb_push_back(cb_id, dst_rows * dst_cols);
    return 0;
}
#define KV_READ kv_read
#else
#define KV_READ read_chunk_with_padding
#endif

// KV_CHAIN_EVERY_BATCH (`sdpa_generic.build(kv_chain=True)`): the cores of one head's chain walk the
// same batch range with one q chunk each, so they stay in lockstep and forward K/V for every batch,
// not only the chain's own one. Triangle attention batches the pair rows (B = S per head).
#ifdef KV_CHAIN_EVERY_BATCH
#define CHAIN_MATCH (nq == chain_head)
#else
#define CHAIN_MATCH (nb == chain_batch && nq == chain_head)
#endif

// Read a KV chunk into a CB for L1-L1 forwarding.
// Skips intermediate read barriers (single barrier at end) for lower latency.
// Returns the CB write pointer (start address of the data) for use as the forwarding source.
template <uint32_t tile_bytes, bool transpose, typename ReaderType>
FORCE_INLINE uint32_t read_chunk_for_forwarding(
    const ReaderType& reader,
    const uint32_t cb_id,
    uint32_t start_tile_id,
    const uint32_t src_rows,
    const uint32_t src_cols,
    const uint32_t dst_rows,
    const uint32_t dst_cols,
    const uint32_t skip_src_cols = 0) {
    const uint32_t num_tiles = dst_rows * dst_cols;
    cb_reserve_back(cb_id, num_tiles);
    const uint32_t base_write_ptr = get_write_ptr(cb_id);
    const uint32_t outer_ptr_stride = transpose ? tile_bytes : dst_cols * tile_bytes;
    const uint32_t inner_ptr_stride = transpose ? tile_bytes * dst_rows : tile_bytes;

    uint32_t tile_id = start_tile_id;
    for (uint32_t row = 0; row < src_rows; ++row) {
        uint32_t write_ptr = base_write_ptr + row * outer_ptr_stride;
        for (uint32_t col = 0; col < src_cols; ++col) {
            noc_async_read_tile(tile_id++, reader, write_ptr);
            write_ptr += inner_ptr_stride;
        }
        tile_id += skip_src_cols;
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
    constexpr uint32_t is_causal = get_compile_time_arg_val(15) == 1;
    constexpr uint32_t use_provided_mask = get_compile_time_arg_val(16) == 1;
    constexpr uint32_t broadcast_provided_mask_batch = get_compile_time_arg_val(17) == 1;
    constexpr uint32_t broadcast_provided_mask_heads = get_compile_time_arg_val(18) == 1;
    constexpr uint32_t use_padded_mask = get_compile_time_arg_val(19) == 1;
    constexpr uint32_t is_chunked = get_compile_time_arg_val(20) == 1;
    constexpr uint32_t block_size_t = get_compile_time_arg_val(21);
    constexpr uint32_t page_table_stick_size = get_compile_time_arg_val(22);
    constexpr uint32_t use_attention_sink = get_compile_time_arg_val(23) == 1;
    constexpr uint32_t use_mla = get_compile_time_arg_val(24) == 1;
    constexpr uint32_t mla_kv_overlap = get_compile_time_arg_val(25) == 1;
    constexpr uint32_t qk_subblock_h = get_compile_time_arg_val(26);

    // Semaphore IDs for KV chain forwarding (non-causal only, but always present in compile args)
    constexpr uint32_t sender_semaphore_id = get_compile_time_arg_val(27);
    constexpr uint32_t receiver_semaphore_id = get_compile_time_arg_val(28);
    constexpr uint32_t valid_semaphore_id = get_compile_time_arg_val(29);
    constexpr bool mcast_enabled = get_compile_time_arg_val(30) == 1;

    constexpr auto q_args = TensorAccessorArgs<31>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto page_table_args = TensorAccessorArgs<mask_args.next_compile_time_args_offset()>();
    constexpr auto attention_sink_args = TensorAccessorArgs<page_table_args.next_compile_time_args_offset()>();
    constexpr auto chunk_start_idx_args = TensorAccessorArgs<attention_sink_args.next_compile_time_args_offset()>();
#ifdef FUSE_QKV
    // ROOF Phase A: the qkv projection folded into this reader. x is the pre-projection pair
    // tensor [B, S, C] and w its [C, 3*NQH*DH] weight; the compute kernel does the contraction.
    constexpr auto x_args = TensorAccessorArgs<chunk_start_idx_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
#endif
#ifdef GATE_EPILOGUE
    // The triangle-attention gate, so the compute kernel's pack stage can fold `o * sigmoid(g)`
    // in and the caller's own multiply program disappears. Mutually exclusive with FUSE_QKV
    // (asserted on the host), so this accessor follows chunk_start_idx's.
    constexpr auto gate_args = TensorAccessorArgs<chunk_start_idx_args.next_compile_time_args_offset()>();
#endif
#ifdef TAIL_ZOUT_IN_READER
    // Fused sdpa_tail: drain cb_z_out (plain or R-row streaming z^T) on NCRISC/NOC_0 while compute
    // runs sdpa(nb) and BRISC/NOC_1 runs all_gather + g/z_in reads in parallel.
    constexpr uint32_t tail_ct_base = chunk_start_idx_args.next_compile_time_args_offset();
    constexpr uint32_t TAIL_ZT_OUT = get_compile_time_arg_val(tail_ct_base);
    constexpr uint32_t TAIL_ZT_R = get_compile_time_arg_val(tail_ct_base + 1);
    constexpr uint32_t TAIL_ST = get_compile_time_arg_val(tail_ct_base + 2);
    constexpr uint32_t TAIL_BT = get_compile_time_arg_val(tail_ct_base + 3);
    constexpr auto tail_zout_args = TensorAccessorArgs<tail_ct_base + 4>();
#endif

    uint32_t argidx = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t k_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t v_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t mask_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t page_table_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t attention_sink_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t chunk_start_idx_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t core_id = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_batch_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_batch_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_nh_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_nh_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_q_start = get_arg_val<uint32_t>(argidx++);
    const uint32_t local_q_end = get_arg_val<uint32_t>(argidx++);
    const uint32_t num_phases = get_arg_val<uint32_t>(argidx++);
    const uint32_t chunked_q_chunk_offset_phase_1 = get_arg_val<uint32_t>(argidx++);
    const uint32_t read_offset_phase_1 = get_arg_val<uint32_t>(argidx++);
    uint32_t chunked_q_chunk_offset_phase_2 = 0;
    uint32_t read_offset_phase_2 = 0;
    if (num_phases == 2) {
        chunked_q_chunk_offset_phase_2 = get_arg_val<uint32_t>(argidx++);
        read_offset_phase_2 = get_arg_val<uint32_t>(argidx++);
    }
    uint32_t chunked_q_chunk_offset_phase_1_local = chunked_q_chunk_offset_phase_1;
    uint32_t chunked_q_chunk_offset_phase_2_local = chunked_q_chunk_offset_phase_2;

    const uint32_t q_chunks_per_core = local_q_end - local_q_start;

    // Parse chain metadata for KV forwarding (non-causal only)
    uint32_t is_chain_participant = 0;
    uint32_t is_injector = 0;
    uint32_t is_sink = 0;
    uint32_t chain_batch = 0;
    uint32_t chain_head = 0;
    uint32_t prev_physical_x = 0;
    uint32_t prev_physical_y = 0;
    uint32_t next_physical_x = 0;
    uint32_t next_physical_y = 0;
    uint32_t next_core_q_chunks = 0;
    uint32_t mcast_num_dests = 0;
    uint32_t mcast_sender_wait = 0;
    uint64_t mcast_base_noc_addr = 0;

    // Initialize semaphore addresses and NOC addresses for chain forwarding
    volatile tt_l1_ptr uint32_t* sender_semaphore_addr_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* receiver_semaphore_addr_ptr = nullptr;
    volatile tt_l1_ptr uint32_t* valid_semaphore_addr_ptr = nullptr;
    uint64_t sender_semaphore_noc_addr = 0;
    uint64_t receiver_semaphore_noc_addr = 0;
    uint32_t valid_semaphore_addr = 0;
    uint32_t receiver_semaphore_l1_addr = 0;
    uint64_t mcast_sem_noc_addr = 0;
    uint32_t sender_wait_count = 1;

    if constexpr (!is_causal) {
        is_chain_participant = get_arg_val<uint32_t>(argidx++);
        is_injector = get_arg_val<uint32_t>(argidx++);
        is_sink = get_arg_val<uint32_t>(argidx++);
        chain_batch = get_arg_val<uint32_t>(argidx++);
        chain_head = get_arg_val<uint32_t>(argidx++);
        argidx += 2;  // skip chain_q_chunk_start, chain_q_chunk_count (host-only metadata)
        prev_physical_x = get_arg_val<uint32_t>(argidx++);
        prev_physical_y = get_arg_val<uint32_t>(argidx++);
        next_physical_x = get_arg_val<uint32_t>(argidx++);
        next_physical_y = get_arg_val<uint32_t>(argidx++);
        next_core_q_chunks = get_arg_val<uint32_t>(argidx++);
        mcast_num_dests = get_arg_val<uint32_t>(argidx++);
        mcast_sender_wait = get_arg_val<uint32_t>(argidx++);

        if (is_chain_participant) {
            const uint32_t sender_semaphore_addr = get_semaphore(sender_semaphore_id);
            const uint32_t receiver_semaphore_addr = get_semaphore(receiver_semaphore_id);
            valid_semaphore_addr = get_semaphore(valid_semaphore_id);
            receiver_semaphore_l1_addr = receiver_semaphore_addr;

            sender_semaphore_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sender_semaphore_addr);
            receiver_semaphore_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(receiver_semaphore_addr);
            valid_semaphore_addr_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_semaphore_addr);

            *valid_semaphore_addr_ptr = VALID;

            if constexpr (mcast_enabled) {
                // All chains use mcast (all-or-nothing compile-time decision)
                sender_semaphore_noc_addr = get_noc_addr(prev_physical_x, prev_physical_y, sender_semaphore_addr);
                if (is_injector) {
                    // prev_physical = mcast_start (first receiver), next_physical = mcast_end (last receiver)
                    mcast_base_noc_addr = get_noc_multicast_addr(
                        prev_physical_x,
                        prev_physical_y,
                        next_physical_x,
                        next_physical_y,
                        0);  // addr=0; will OR in actual L1 addr at use site
                    mcast_sem_noc_addr = mcast_base_noc_addr | receiver_semaphore_l1_addr;
                    sender_wait_count = mcast_sender_wait;
                }
            } else {
                sender_semaphore_noc_addr = get_noc_addr(prev_physical_x, prev_physical_y, sender_semaphore_addr);
                receiver_semaphore_noc_addr = get_noc_addr(next_physical_x, next_physical_y, receiver_semaphore_addr);
            }
        }
    }

#ifdef FUSE_QKV
    // Appended by `sdpa_generic.build` after the 14 chain args. The fold is gated on !is_causal,
    // so the block above always ran and always consumed all 14, and argidx lands exactly here.
    const uint32_t x_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t w_addr = get_arg_val<uint32_t>(argidx++);
#endif
#ifdef GATE_EPILOGUE
    const uint32_t gate_addr = get_arg_val<uint32_t>(argidx++);
#endif
#ifdef TAIL_ZOUT_IN_READER
    const uint32_t tail_zout_addr = get_arg_val<uint32_t>(argidx++);
    const uint32_t tail_valid_q_tiles = get_arg_val<uint32_t>(argidx++);
    const auto tail_zout_acc = TensorAccessor(tail_zout_args, tail_zout_addr);
    constexpr uint32_t cb_tail_z_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_tail_t_scratch = tt::CBIndex::c_19;
    const uint32_t tail_t_base = TAIL_ZT_OUT ? get_write_ptr(cb_tail_t_scratch) : 0;
    const uint32_t tail_tb = get_tile_size(cb_tail_z_out);
    const uint32_t tail_q0 = local_q_start * Sq_chunk_t;
    const uint32_t tail_nq = local_nh_start;
    constexpr uint32_t TAIL_ROW = 16 * 2;
    constexpr uint32_t TAIL_FACE = 16 * TAIL_ROW;
    constexpr uint32_t TAIL_SEG = TAIL_ZT_R * TAIL_ROW;
    auto drain_zout_reader = [&](uint32_t nb_out, uint32_t out_idx) {
        cb_wait_front(cb_tail_z_out, Sq_chunk_t);
        if constexpr (TAIL_ZT_OUT == 0) {
#if !(TAIL_ABL & 8)
            uint32_t op = get_read_ptr(cb_tail_z_out);
            const uint32_t z_row = (nb_out * TAIL_ST + tail_q0) * NQH + tail_nq;
            for (uint32_t m = 0; m < tail_valid_q_tiles; ++m, op += tail_tb) {
                noc_async_write_page(z_row + m * NQH, tail_zout_acc, op);
            }
            noc_async_writes_flushed();
#else
            (void)nb_out;
#endif
            cb_pop_front(cb_tail_z_out, Sq_chunk_t);
        } else {
            const uint32_t r = out_idx & (TAIL_ZT_R - 1);
#if !(TAIL_ABL & 8)
            if (r == 0 && out_idx > 0) {
                noc_async_writes_flushed();
            }
            const uint32_t row_base = get_read_ptr(cb_tail_z_out);
            for (uint32_t m = 0; m < tail_valid_q_tiles; ++m) {
                const uint32_t src_tile = row_base + m * tail_tb;
                const uint32_t dst_m = tail_t_base + m * (32 * 2 * TAIL_SEG) + r * TAIL_ROW;
                for (uint32_t q = 0; q < 32; ++q) {
                    const uint32_t s_addr = src_tile + ((q >> 4) * 2) * TAIL_FACE + (q & 15) * TAIL_ROW;
                    const uint32_t d_addr = dst_m + q * (2 * TAIL_SEG);
                    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(s_addr);
                    const uint32_t* s1 = reinterpret_cast<const uint32_t*>(s_addr + TAIL_FACE);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(d_addr);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(d_addr + TAIL_SEG);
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
            cb_pop_front(cb_tail_z_out, Sq_chunk_t);
            if (r == TAIL_ZT_R - 1) {
#if !(TAIL_ABL & 8)
                asm volatile("" ::: "memory");
                const uint32_t b0 = nb_out + 1 - TAIL_ZT_R;
                const uint32_t bt = b0 / 32;
                const uint32_t r0 = b0 % 32;
                const uint32_t off = ((r0 >> 4) * 2) * TAIL_FACE + (r0 & 15) * TAIL_ROW;
                const uint32_t base_page = (tail_q0 * 32 * TAIL_BT + bt) * NQH + tail_nq;
                const uint32_t q_page_stride = TAIL_BT * NQH;
                const uint64_t far0 = tail_zout_acc.get_noc_addr(base_page);
                const uint64_t far1 = tail_zout_acc.get_noc_addr(base_page + q_page_stride);
                const bool const_bank = ((far0 >> 32) == (far1 >> 32)) && (far1 > far0);
                const uint64_t far_stride = far1 - far0;
                uint64_t far = far0;
                uint32_t page = base_page;
                const uint32_t total_q = tail_valid_q_tiles * 32;
                uint32_t sq = tail_t_base;
                for (uint32_t qi = 0; qi < total_q; ++qi, sq += 2 * TAIL_SEG) {
                    const uint64_t dst = const_bank ? far : tail_zout_acc.get_noc_addr(page);
                    if constexpr (TAIL_ZT_R == 16) {
                        noc_async_write(sq, dst + off, 2 * TAIL_SEG);
                    } else {
                        noc_async_write(sq, dst + off, TAIL_SEG);
                        noc_async_write(sq + TAIL_SEG, dst + off + TAIL_FACE, TAIL_SEG);
                    }
                    far += far_stride;
                    page += q_page_stride;
                }
#endif
            }
        }
    };
#endif

    // When chunked: only process K/V up to (chunk_start_idx + Q_chunk_length) tokens.
    // valid_Skt_bound = min(offset_tiles + valid_Sqt, valid_Skt); cap at valid_Skt for callers that pass
    // different valid_Sqt (e.g. ring_distributed uses full Q length in tiles).

    constexpr uint32_t q_chunk_tiles = Sq_chunk_t * DHt;
    constexpr uint32_t k_chunk_tiles = Sk_chunk_t * DHt;
    constexpr uint32_t v_chunk_tiles = Sk_chunk_t * vDHt;
    constexpr uint32_t mask_chunk_tiles = Sq_chunk_t * Sk_chunk_t;

    constexpr uint32_t cb_q_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in = tt::CBIndex::c_1;
    constexpr uint32_t cb_v_in = tt::CBIndex::c_2;
    constexpr uint32_t cb_mask_in = tt::CBIndex::c_3;
    constexpr uint32_t cb_attention_sink = tt::CBIndex::c_4;
    constexpr uint32_t cb_id_page_table = tt::CBIndex::c_6;
    constexpr uint32_t cb_id_chunk_start_idx_compute = tt::CBIndex::c_8;
    constexpr uint32_t cb_id_chunk_start_idx_writer = tt::CBIndex::c_9;
#ifdef FUSE_QKV
    constexpr uint32_t cb_x_in = tt::CBIndex::c_10;
    constexpr uint32_t cb_w_in = tt::CBIndex::c_11;
#endif
#ifdef GATE_EPILOGUE
    constexpr uint32_t cb_gate_in = tt::CBIndex::c_12;
#endif

    constexpr uint32_t q_tile_bytes = get_tile_size(cb_q_in);
    constexpr uint32_t k_tile_bytes = get_tile_size(cb_k_in);
    constexpr uint32_t v_tile_bytes = get_tile_size(cb_v_in);
    constexpr uint32_t mask_tile_bytes = get_tile_size(cb_mask_in);
    constexpr uint32_t attention_sink_tile_bytes = use_attention_sink ? get_tile_size(cb_attention_sink) : 0;

    constexpr uint32_t q_heads_per_k = NQH / NKH;
    constexpr uint32_t q_heads_per_v = NQH / NVH;
    constexpr uint32_t q_num_subblocks = Sq_chunk_t / qk_subblock_h;
    constexpr bool use_q_subblock_push = (q_num_subblocks > 1);

#ifdef FAST_READ_BARRIER
    constexpr uint32_t barrier_threshold = FAST_READ_BARRIER;
#else
    constexpr uint32_t barrier_threshold = get_barrier_read_threshold<q_tile_bytes, num_cores>();
#endif

    const auto q_reader = TensorAccessor(q_args, q_addr, q_tile_bytes);
    const auto k_reader = TensorAccessor(k_args, k_addr, k_tile_bytes);
    const auto v_reader = TensorAccessor(v_args, v_addr, v_tile_bytes);
    const auto mask_reader = TensorAccessor(mask_args, mask_addr, mask_tile_bytes);
    const auto attention_sink_reader =
        TensorAccessor(attention_sink_args, attention_sink_addr, attention_sink_tile_bytes);
    const auto chunk_start_idx_reader = TensorAccessor(chunk_start_idx_args, chunk_start_idx_addr, 4);

    constexpr uint32_t skip_src_cols = (use_mla && mla_kv_overlap) ? DHt - vDHt : 0;

#ifndef QKV_PITCH_T
#define QKV_PITCH_T 0   // q, k, v head pitch valid_S*t + QKV_PITCH_T row tiles (triatt_ln.head_pitch); rows past
                        // valid_S*t are never read, only the head stride moves
#endif
    const auto q_tile_shape = TensorTileShape(B, NQH, valid_Sqt + QKV_PITCH_T, DHt);
#ifdef GATE_EPILOGUE
    constexpr uint32_t gate_tile_bytes = get_tile_size(cb_gate_in);
    const auto gate_reader = TensorAccessor(gate_args, gate_addr, gate_tile_bytes);
    // The gate has the OUTPUT's tile grid, [B, NQH, valid_Sqt, vDHt], which is q's whenever
    // DHt == vDHt -- and the host refuses the epilogue unless both are 1.
    const auto gate_tile_shape = TensorTileShape(B, NQH, valid_Sqt, vDHt);
#endif
    const auto k_tile_shape = TensorTileShape(B, NKH, valid_Skt + QKV_PITCH_T, DHt);

    // If we have MLA:
    // - if k and v tensors are overlapped, we want to read from the k tensor, but just a portion of it, hence setting
    // the v tile shape dim to DHt (and skip accordingly based on skip_src_cols)
    // - if k and v tensors are not overlapped, we want to read from the v tensor, hence setting the v tile shape dim to
    // vDHt Otherwise head dim of k and v are same
    const auto v_tile_shape = TensorTileShape(B, NVH, valid_Skt + QKV_PITCH_T, use_mla && !mla_kv_overlap ? vDHt : DHt);
    const auto attention_sink_tile_shape = TensorTileShape(B, NQH, 1, 1);

    volatile tt_l1_ptr uint32_t* page_table_ptr;

    uint32_t chunked_q_chunk_offset = 0;
    if constexpr (is_chunked) {
        if (chunk_start_idx_addr != 0) {
            cb_reserve_back(cb_id_chunk_start_idx_compute, 1);
            uint32_t chunk_start_write_ptr = get_write_ptr(cb_id_chunk_start_idx_compute);
            noc_async_read(chunk_start_idx_reader.get_noc_addr(0), chunk_start_write_ptr, 4);
            noc_async_read_barrier();
            uint32_t chunk_start_idx = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(chunk_start_write_ptr);
            cb_push_back(cb_id_chunk_start_idx_compute, 1);

            cb_reserve_back(cb_id_chunk_start_idx_writer, 1);
            uint32_t chunk_start_write_ptr_2 = get_write_ptr(cb_id_chunk_start_idx_writer);
            noc_async_read(chunk_start_idx_reader.get_noc_addr(0), chunk_start_write_ptr_2, 4);
            noc_async_read_barrier();
            cb_push_back(cb_id_chunk_start_idx_writer, 1);

            const uint32_t q_chunk_size = Sq_chunk_t * tt::constants::TILE_HEIGHT;
            chunked_q_chunk_offset_phase_1_local = chunk_start_idx / q_chunk_size;
            if (num_phases == 2) {
                chunked_q_chunk_offset_phase_2_local = chunked_q_chunk_offset_phase_1_local;
            }
        }
    }
    uint32_t read_offset = 0;
    for (uint32_t phase = 0; phase < num_phases; ++phase) {
        if (phase == 0) {
            chunked_q_chunk_offset = chunked_q_chunk_offset_phase_1_local;
            read_offset = read_offset_phase_1;
        } else {
            chunked_q_chunk_offset = chunked_q_chunk_offset_phase_2_local;
            read_offset = read_offset_phase_2;
        }
        uint32_t valid_Skt_bound;
        if (chunk_start_idx_addr != 0) {
            // Flexible or ring: cap at valid_Skt so we never read past K/V extent.
            valid_Skt_bound = std::min(chunked_q_chunk_offset * Sq_chunk_t + valid_Sqt, valid_Skt);
        } else {
            // Legacy: extend by offset so one program can serve all chunks (valid_Skt is chunk 0's).
            valid_Skt_bound = valid_Skt + chunked_q_chunk_offset * Sq_chunk_t;
        }

#ifdef PERSISTENT_MASK
    // K2: the mask depends only on (head, q_chunk, k_chunk), and this core owns exactly one of
    // each, so read all PERSISTENT_MASK k-chunk blocks once here and never refill. Blocks are laid
    // out k-chunk-major, so block kc starts at tile kc * mask_chunk_tiles and the compute side
    // indexes it with that base. The host asserts the preconditions: one head and one q chunk per
    // core and a batch-broadcast mask. A padded mask (a chunk that does not divide the sequence)
    // is filled exactly as the per-chunk read below fills it: -inf past valid_Sqt / valid_Skt.
    {
        constexpr uint32_t persistent_mask_tiles = PERSISTENT_MASK * mask_chunk_tiles;
        cb_reserve_back(cb_mask_in, persistent_mask_tiles);
        uint32_t pm_write_ptr = get_write_ptr(cb_mask_in);
        uint32_t pm_barrier = 0;
        uint32_t pm_tile = 0;
        for (uint32_t kc = 0; kc < PERSISTENT_MASK; ++kc) {
            uint32_t pm_row_start = local_q_start * Sq_chunk_t * valid_Skt;
            if constexpr (!broadcast_provided_mask_heads) {
                pm_row_start += local_nh_start * valid_Sqt * valid_Skt;
            }
            for (uint32_t row = 0; row < Sq_chunk_t; ++row) {
                const bool q_valid = !use_padded_mask || (local_q_start * Sq_chunk_t + row < valid_Sqt);
                for (uint32_t col = 0; col < Sk_chunk_t; ++col) {
                    const uint32_t k_tile = kc * Sk_chunk_t + col;
                    if (q_valid && (!use_padded_mask || k_tile < valid_Skt)) {
                        noc_async_read_tile(pm_row_start + k_tile, mask_reader, pm_write_ptr);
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
        }
        noc_async_read_barrier();
        cb_push_back(cb_mask_in, persistent_mask_tiles);
    }
#endif

#ifdef FUSE_QKV
        // ROOF Phase A. The three projected operands are gone: this reader moves the tensor they
        // are projected FROM, once per (batch, head) this core owns, and the compute kernel
        // contracts it. Paging, the attention sink, the KV forwarding chain and the q subblock
        // push are all off by construction at this gate, so none of the stock path below applies.
        // FUSE_QKV carries Ct, the contraction in tiles.
        constexpr uint32_t x_tile_bytes = get_tile_size(cb_x_in);
        constexpr uint32_t w_tile_bytes = get_tile_size(cb_w_in);
        constexpr uint32_t w_cols = 3 * NQH * DHt;
        const auto x_reader = TensorAccessor(x_args, x_addr, x_tile_bytes);
        const auto w_reader = TensorAccessor(w_args, w_addr, w_tile_bytes);

        // The head's three weight slices, read once and never refilled: q at tile column
        // nq*DHt of the [Ct, 3*NQH*DHt] grid, k at (NQH+nq)*DHt, v at (2*NQH+nq)*DHt. One head
        // per core is a precondition of this gate, so local_nh_start is that head.
        cb_reserve_back(cb_w_in, 3 * FUSE_QKV * DHt);
        {
            uint32_t wp = get_write_ptr(cb_w_in);
            for (uint32_t which = 0; which < 3; ++which) {
                const uint32_t col0 = (which * NQH + local_nh_start) * DHt;
                for (uint32_t r = 0; r < FUSE_QKV; ++r) {
                    for (uint32_t c = 0; c < DHt; ++c) {
                        noc_async_read_tile(r * w_cols + col0 + c, w_reader, wp);
                        wp += w_tile_bytes;
                    }
                }
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_w_in, 3 * FUSE_QKV * DHt);

        for (uint32_t nb = local_batch_start; nb < local_batch_end; ++nb) {
            for (uint32_t nq = local_nh_start; nq < local_nh_end; ++nq) {
                read_chunk_with_padding<x_tile_bytes>(
                    x_reader,
                    cb_x_in,
                    nb * Sqt * FUSE_QKV,
                    Sqt,
                    FUSE_QKV,
                    Sqt,
                    FUSE_QKV,
                    barrier_threshold);
            }
        }
#else
        for (uint32_t nb = local_batch_start; nb < local_batch_end; ++nb) {
            if constexpr (is_chunked) {
                // Chunked means that we have paged attention
                cb_reserve_back(cb_id_page_table, 1);
                page_table_ptr = read_page_table_for_batch(
                    cb_id_page_table, nb, page_table_args, page_table_addr, page_table_stick_size);
                cb_push_back(cb_id_page_table, 1);
            }

            // Calculate mask batch offset based on broadcasting (using unpadded mask dimensions):
            // - If batch is broadcasted [1 x ...]: always use batch=0, so offset = 0
            // - If batch is not broadcasted [b x ...]: use actual batch nb
            uint32_t mask_batch_offset = 0;
            if constexpr (!broadcast_provided_mask_batch) {
                if constexpr (broadcast_provided_mask_heads) {
                    // [b x 1 x s x s]: batch offset without head factor
                    mask_batch_offset = nb * valid_Sqt * valid_Skt;
                } else {
                    // [b x h x s x s]: batch offset with all heads
                    mask_batch_offset = nb * valid_Sqt * valid_Skt * NQH;
                }
            }
            for (uint32_t nq = local_nh_start; nq < local_nh_end; ++nq) {
                // Read attention sink for this Q chunk if enabled
                if constexpr (use_attention_sink) {
                    cb_reserve_back(cb_attention_sink, Sq_chunk_t);
                    uint32_t attention_sink_write_ptr = get_write_ptr(cb_attention_sink);

                    // Attention sink has shape [1, NH, 1, 1] - single value per head
                    // Read the single tile for this head into the first tile of the CB
                    const uint32_t sink_tile_id =
                        attention_sink_tile_shape.id_of(0, nq, 0, 0);  // batch=0 since shape is [1,NH,1,1]
                    noc_async_read_tile(sink_tile_id, attention_sink_reader, attention_sink_write_ptr);
                    noc_async_read_barrier();

                    // Fill all Sq_chunk_t tiles in the CB by copying the first element of the source tile
                    // to the first element of every row in each destination tile
                    fill_attention_sink_tiles<attention_sink_tile_bytes>(
                        cb_attention_sink, Sq_chunk_t, attention_sink_write_ptr);

                    cb_push_back(cb_attention_sink, Sq_chunk_t);
                }
                for (uint32_t q_iter = 0; q_iter < q_chunks_per_core; ++q_iter) {
                    /*
                    Read a chunk of Q. BALANCED_Q_PARALLEL evenly distributes Q chunks
                    across cores when causal and other conditions are met.
                    When chunked, we must treat Q as offset by some factor.
                    When causal, we set up the bounds such that we only read the lower triangle of K and V.
                    When non-causal, read all of K and V.
                    */
                    uint32_t q_chunk;
#if defined BALANCED_Q_PARALLEL
                    uint32_t q_chunk_div_2 = q_chunks_per_core / 2;
                    if (q_iter < q_chunk_div_2) {  // bottom half
                        q_chunk = local_q_start + q_iter;
                    } else {
                        uint32_t back_q_iter = q_iter - q_chunk_div_2;  // Back half should start at 0
                        q_chunk = q_num_chunks - 1 - (local_q_start + back_q_iter);
                    }
#else
                    q_chunk = local_q_start + q_iter;
#endif
                    /*
                    Determine how many rows of Q will be read. Both start and end rows are
                    capped by valid_Sqt, since Sq padding is independent of Sk padding.
                    */
                    const uint32_t q_row_start_tile = std::min(q_chunk * Sq_chunk_t, valid_Sqt);
                    const uint32_t q_row_end_tile = std::min(q_row_start_tile + Sq_chunk_t, valid_Sqt);
                    const uint32_t q_row_tile_count = q_row_end_tile - q_row_start_tile;
                    uint32_t q_read_tile_id = q_tile_shape.id_of(nb, nq, read_offset + q_row_start_tile, 0);

                    // Q read is deferred into the K loop (k_chunk==0) for subblock interleaving.
                    // When use_q_subblock_push is false, Q is read in full before the K loop (original behavior).
                    if constexpr (!use_q_subblock_push) {
                        read_chunk_with_padding<q_tile_bytes>(
                            q_reader,
                            cb_q_in,
                            q_read_tile_id,
                            q_row_tile_count,
                            DHt,
                            Sq_chunk_t,
                            DHt,
                            barrier_threshold);
                    }

#ifdef GATE_EPILOGUE
                    // One gate block per q chunk, at the same (batch, head, row) the writer uses
                    // for the output. Pushed before the K loop, consumed by the epilogue after it,
                    // so the compute kernel never waits on this ahead of the scores.
                    read_chunk_with_padding<gate_tile_bytes>(
                        gate_reader,
                        cb_gate_in,
                        gate_tile_shape.id_of(nb, nq, read_offset + q_row_start_tile, 0),
                        q_row_tile_count,
                        vDHt,
                        Sq_chunk_t,
                        vDHt,
                        barrier_threshold);
#endif

                    q_chunk = chunked_q_chunk_offset + q_chunk;
                    uint32_t q_low_idx =
                        q_chunk * Sq_chunk_t;  // This is the sequence index of the first tile of this chunk
                    uint32_t q_high_idx;
                    if constexpr (is_causal) {
                        q_high_idx = q_low_idx + Sq_chunk_t;
                    } else {
                        q_high_idx = Skt;
                    }

                    const uint32_t k_head = nq / q_heads_per_k;
                    const uint32_t v_head = nq / q_heads_per_v;

                    // Chain forwarding conditions are loop-invariant — compute once
                    bool should_forward = false;
                    bool should_receive = false;
                    if constexpr (!is_causal) {
                        should_forward = is_chain_participant && !is_sink && CHAIN_MATCH &&
                                         (q_iter < next_core_q_chunks);
                        should_receive =
                            is_chain_participant && !is_injector && CHAIN_MATCH;
                    }

                    // loop while k_low < q_high
                    for (uint32_t k_chunk = 0; (k_chunk * Sk_chunk_t) < q_high_idx; ++k_chunk) {
                        const uint32_t kv_row_start_tile = std::min(k_chunk * Sk_chunk_t, valid_Skt_bound);
                        const uint32_t kv_row_end_tile = std::min(kv_row_start_tile + Sk_chunk_t, valid_Skt_bound);
                        const uint32_t kv_row_tile_count = kv_row_end_tile - kv_row_start_tile;
                        const uint32_t k_start_tile_id = k_tile_shape.id_of(nb, k_head, kv_row_start_tile, 0);
                        const uint32_t v_start_tile_id = v_tile_shape.id_of(nb, v_head, kv_row_start_tile, 0);

                        // K: either read locally (injector or not participant) or receive from previous core
                        uint32_t cb_k_start_address = 0;

                        if (should_receive) {
                            // Receive forwarded K chunk from previous core
                            cb_reserve_back(cb_k_in, k_chunk_tiles);
                            cb_k_start_address = get_write_ptr(cb_k_in);
                            noc_semaphore_set(receiver_semaphore_addr_ptr, INVALID);
                            noc_semaphore_inc(sender_semaphore_noc_addr, 1);
                            noc_semaphore_wait(receiver_semaphore_addr_ptr, VALID);
                            cb_push_back(cb_k_in, k_chunk_tiles);
                        } else {
                            // Read K chunk from DRAM
                            if constexpr (is_chunked) {
                                // Use page table to read K chunk (forwarding not supported for paged mode)
                                const uint32_t k_chunk_start_row_num = k_chunk * Sk_chunk_t;
                                read_paged_chunk_with_padding<NKH, block_size_t, DHt>(
                                    k_reader,
                                    cb_k_in,
                                    k_head,
                                    k_chunk_start_row_num,
                                    kv_row_tile_count,
                                    DHt,
                                    Sk_chunk_t,
                                    DHt,
                                    k_tile_bytes,
                                    barrier_threshold,
                                    page_table_ptr,
                                    true  // transpose=true for K reads
                                );
                            } else {
                                if (should_forward) {
                                    cb_k_start_address = read_chunk_for_forwarding<k_tile_bytes, true>(
                                        k_reader, cb_k_in, k_start_tile_id, kv_row_tile_count, DHt, Sk_chunk_t, DHt);
                                } else {
                                    KV_READ<k_tile_bytes>(
                                        k_reader,
                                        cb_k_in,
                                        k_start_tile_id,
                                        kv_row_tile_count,
                                        DHt,
                                        Sk_chunk_t,
                                        DHt,
                                        barrier_threshold,
                                        true  // transpose=true for K reads
                                    );
                                }
                            }
                        }

                        // Forward K chunk to next core(s): initiate async write (NOC write channel)
                        // For mcast: send linked data + companion semaphore back-to-back.
                        // The companion must be issued immediately after the linked write —
                        // any noc_async_read_barrier() between them deadlocks (the read barrier
                        // blocks while a linked write awaits its companion).
                        if (should_forward) {
                            noc_semaphore_wait(sender_semaphore_addr_ptr, sender_wait_count);
                            noc_semaphore_set(sender_semaphore_addr_ptr, 0);
                            if constexpr (mcast_enabled) {
                                uint64_t k_mcast_addr = mcast_base_noc_addr | cb_k_start_address;
                                noc_async_write_multicast(
                                    cb_k_start_address,
                                    k_mcast_addr,
                                    k_chunk_tiles * k_tile_bytes,
                                    mcast_num_dests,
                                    true /* linked: semaphore mcast follows */);
                                noc_semaphore_set_multicast(valid_semaphore_addr, mcast_sem_noc_addr, mcast_num_dests);
                            } else {
                                uint64_t k_unicast_data_addr =
                                    get_noc_addr(next_physical_x, next_physical_y, cb_k_start_address);
                                noc_async_write(cb_k_start_address, k_unicast_data_addr, k_chunk_tiles * k_tile_bytes);
                            }
                        }

                        // Mask read — safe after linked write pair is complete
                        // PERSISTENT_MASK hoists this whole block out of the nb loop, above.
#ifdef PERSISTENT_MASK
                        if constexpr (false) {
#else
                        if constexpr (use_provided_mask) {
#endif
                            cb_reserve_back(cb_mask_in, mask_chunk_tiles);
                            uint32_t mask_write_ptr = get_write_ptr(cb_mask_in);
                            uint32_t barrier_count = 0;

                            uint32_t mask_row_start = mask_batch_offset + q_chunk * Sq_chunk_t * valid_Skt;
                            if constexpr (!broadcast_provided_mask_heads) {
                                mask_row_start += nq * valid_Sqt * valid_Skt;
                            }

                            uint32_t tile_idx = 0;
                            for (uint32_t row = 0; row < Sq_chunk_t; ++row) {
                                const uint32_t global_q_tile = q_chunk * Sq_chunk_t + row;
                                const bool q_valid = !use_padded_mask || (global_q_tile < valid_Sqt);
                                for (uint32_t col = 0; col < Sk_chunk_t; ++col) {
                                    const uint32_t global_k_tile = k_chunk * Sk_chunk_t + col;
                                    const bool k_valid = !use_padded_mask || (global_k_tile < valid_Skt);
                                    if (q_valid && k_valid) {
                                        noc_async_read_tile(
                                            mask_row_start + global_k_tile, mask_reader, mask_write_ptr);
                                    } else {
                                        fill_neginf_tile<mask_tile_bytes>(cb_mask_in, tile_idx);
                                    }
                                    mask_write_ptr += mask_tile_bytes;
                                    tile_idx++;
                                    if (++barrier_count == barrier_threshold) {
                                        noc_async_read_barrier();
                                        barrier_count = 0;
                                    }
                                }
                                if (q_valid) {
                                    mask_row_start += valid_Skt;
                                }
                            }
                            noc_async_read_barrier();
                            cb_push_back(cb_mask_in, mask_chunk_tiles);
                        }

                        // Complete K forward: flush write and signal receiver(s)
                        // (mcast path already completed above — companion sent with linked write)
                        if (should_forward) {
                            if constexpr (!mcast_enabled) {
                                noc_async_writes_flushed();
                                noc_semaphore_set_remote(valid_semaphore_addr, receiver_semaphore_noc_addr);
                            }
                        }

                        // Q subblock push: K is fully forwarded, now push Q one subblock at
                        // a time. Compute waits for K first (cb_wait_front(cb_k_in, K*N)),
                        // then waits for Q subblocks incrementally (accumulating cb_wait_front).
                        // Each push unblocks the next QK subblock computation.
                        // Placed after K forward complete so no outstanding NOC writes remain
                        // (noc_async_read_barrier inside read_q_subblock deadlocks on BH
                        // when NOC writes are in-flight).
                        if constexpr (use_q_subblock_push) {
                            if (k_chunk == 0) {
                                for (uint32_t q_sub = 0; q_sub < q_num_subblocks; ++q_sub) {
                                    read_q_subblock<q_tile_bytes>(
                                        q_reader,
                                        cb_q_in,
                                        q_read_tile_id,
                                        q_sub * qk_subblock_h,
                                        qk_subblock_h,
                                        q_row_tile_count,
                                        DHt,
                                        DHt,
                                        barrier_threshold);
                                }
                            }
                        }

                        // V: either read locally (injector or not participant) or receive from previous core
                        uint32_t cb_v_start_address = 0;

                        if (should_receive) {
                            // Receive forwarded V chunk from previous core
                            cb_reserve_back(cb_v_in, v_chunk_tiles);
                            cb_v_start_address = get_write_ptr(cb_v_in);
                            noc_semaphore_set(receiver_semaphore_addr_ptr, INVALID);
                            noc_semaphore_inc(sender_semaphore_noc_addr, 1);
                            noc_semaphore_wait(receiver_semaphore_addr_ptr, VALID);
                            cb_push_back(cb_v_in, v_chunk_tiles);
                        } else {
                            // Read V chunk from DRAM
                            if constexpr (is_chunked) {
                                // Use page table to read V chunk (forwarding not supported for paged mode)
                                const uint32_t kv_chunk_start_row_num = k_chunk * Sk_chunk_t;
                                constexpr uint32_t head_dim = (use_mla && !mla_kv_overlap) ? vDHt : DHt;
                                read_paged_chunk_with_padding<NVH, block_size_t, head_dim>(
                                    v_reader,
                                    cb_v_in,
                                    v_head,
                                    kv_chunk_start_row_num,
                                    kv_row_tile_count,
                                    vDHt,
                                    Sk_chunk_t,
                                    vDHt,
                                    v_tile_bytes,
                                    barrier_threshold,
                                    page_table_ptr,
                                    false,
                                    skip_src_cols);
                            } else {
                                if (should_forward) {
                                    cb_v_start_address = read_chunk_for_forwarding<v_tile_bytes, false>(
                                        v_reader,
                                        cb_v_in,
                                        v_start_tile_id,
                                        kv_row_tile_count,
                                        vDHt,
                                        Sk_chunk_t,
                                        vDHt,
                                        skip_src_cols);
                                } else {
                                    KV_READ<v_tile_bytes>(
                                        v_reader,
                                        cb_v_in,
                                        v_start_tile_id,
                                        kv_row_tile_count,
                                        vDHt,
                                        Sk_chunk_t,
                                        vDHt,
                                        barrier_threshold,
                                        false,
                                        skip_src_cols);
                                }
                            }
                        }

                        // Forward V chunk to next core(s) if applicable
                        if (should_forward) {
                            noc_semaphore_wait(sender_semaphore_addr_ptr, sender_wait_count);
                            noc_semaphore_set(sender_semaphore_addr_ptr, 0);
                            if constexpr (mcast_enabled) {
                                uint64_t v_mcast_addr = mcast_base_noc_addr | cb_v_start_address;
                                noc_async_write_multicast(
                                    cb_v_start_address,
                                    v_mcast_addr,
                                    v_chunk_tiles * v_tile_bytes,
                                    mcast_num_dests,
                                    true /* linked: semaphore mcast follows */);
                                noc_semaphore_set_multicast(valid_semaphore_addr, mcast_sem_noc_addr, mcast_num_dests);
                            } else {
                                uint64_t v_unicast_data_addr =
                                    get_noc_addr(next_physical_x, next_physical_y, cb_v_start_address);
                                noc_async_write(cb_v_start_address, v_unicast_data_addr, v_chunk_tiles * v_tile_bytes);
                                noc_async_writes_flushed();
                                noc_semaphore_set_remote(valid_semaphore_addr, receiver_semaphore_noc_addr);
                            }
                        }
                    }
                }
            }

            if constexpr (is_chunked) {
                cb_pop_front(cb_id_page_table, 1);
            }
#ifdef TAIL_ZOUT_IN_READER
            const uint32_t tail_row_idx = nb - local_batch_start;
            if (tail_row_idx >= 2) {
                drain_zout_reader(nb - 2, tail_row_idx - 2);
            }
#endif
        }
#ifdef TAIL_ZOUT_IN_READER
        if (local_batch_start < local_batch_end && tail_valid_q_tiles > 0) {
            const uint32_t tail_num_rows = local_batch_end - local_batch_start;
            const uint32_t tail_rem_start = (tail_num_rows >= 2) ? (tail_num_rows - 2) : 0;
            for (uint32_t oi = tail_rem_start; oi < tail_num_rows; ++oi) {
                drain_zout_reader(local_batch_start + oi, oi);
            }
            noc_async_write_barrier();
        }
#endif
#endif
    }
}
