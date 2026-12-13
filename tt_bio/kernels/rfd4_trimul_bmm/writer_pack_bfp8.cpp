// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move NOC1 split-gather + DRAM writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Partner to reader_pack_bfp8.cpp:
//   1. Waits cb_mid (32 tiles), wakes BRISC via sem_ready to gather channels 0..GATHER_SPLIT-1 -> cb_gather0 (c_3),
//      simultaneously gathers channels GATHER_SPLIT..31 -> cb_gather1 (c_4) on NOC1, waits sem_done, pops cb_mid!
//   2. Streams repacked Bfp8_b tiles from cb_out_bfp8 (c_17) -> DRAM in 4x8 chunks.
//
// Common runtime args:
//   PACK_AB: dst_a_addr, dst_b_addr
//   single:  dst_addr
// Per-core runtime args: first_group, num_groups, Nt, Ct, group_stride.
// Compile-time args: GATHER_SPLIT, sem_ready_id, sem_done_id, TensorAccessorArgs<3>(dst_a[, dst_b]).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_a_addr = get_common_arg_val<uint32_t>(0);
#ifdef PACK_AB
    const uint32_t dst_b_addr = get_common_arg_val<uint32_t>(1);
#endif

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t group_stride = get_arg_val<uint32_t>(4);
    if (num_groups == 0) {
        return;
    }

    constexpr uint32_t GATHER_SPLIT = get_compile_time_arg_val(0);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(1);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(2);

    constexpr uint32_t cb_gather1 = 4;
    constexpr uint32_t cb_mid = 16;
    constexpr uint32_t cb_out_bfp8 = 17;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t SECOND_COUNT = TILE_H - GATHER_SPLIT;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t GRAN_PACK = 8;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BF16_BYTES = TILE_H * TILE_H * BF16_BYTES;       // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;                 // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;            // 512

    constexpr auto dst_a_args = TensorAccessorArgs<3>();
    const auto sa = TensorAccessor(dst_a_args, dst_a_addr);
#ifdef PACK_AB
    constexpr auto dst_b_args = TensorAccessorArgs<dst_a_args.next_compile_time_args_offset()>();
    const auto sb = TensorAccessor(dst_b_args, dst_b_addr);
#endif
    const uint32_t bfp8_tile_bytes = get_tile_size(cb_out_bfp8);             // 1088
    const uint64_t sem_ready_noc = get_noc_addr(get_semaphore(sem_ready_id));
    volatile tt_l1_ptr uint32_t* sem_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));

    const uint32_t C = Ct * TILE_H;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    auto gather_group = [&](uint32_t gi) {
        // Wait cb_mid, wake BRISC if split, gather GATHER_SPLIT..31 -> cb_gather1, pop cb_mid.
        cb_wait_front(cb_mid, TILE_H);
        const uint32_t group_l1_base = get_read_ptr(cb_mid);
        if constexpr (GATHER_SPLIT > 0) {
            noc_semaphore_inc(sem_ready_noc, 1);
        }
        noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);

        cb_reserve_back(cb_gather1, SECOND_COUNT);
        uint32_t dst_tile = get_write_ptr(cb_gather1);
        for (uint32_t c = GATHER_SPLIT; c < TILE_H; ++c, dst_tile += TILE_BF16_BYTES) {
            const uint32_t src_c = group_l1_base
                                 + (c / FACE_H) * NUM_FACES_W * FACE_BYTES
                                 + (c % FACE_H) * FACE_ROW_BYTES;
            uint32_t s0 = src_c;
            uint32_t s1 = src_c + FACE_BYTES;
            uint32_t d0 = dst_tile;
            uint32_t d1 = dst_tile + FACE_BYTES;
            for (uint32_t il = 0; il < FACE_H; ++il) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BF16_BYTES;
                s1 += TILE_BF16_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            d0 = dst_tile + 2 * FACE_BYTES;
            d1 = dst_tile + 3 * FACE_BYTES;
            for (uint32_t il = FACE_H; il < TILE_H; ++il) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BF16_BYTES;
                s1 += TILE_BF16_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_gather1, SECOND_COUNT);
        if constexpr (GATHER_SPLIT > 0) {
            noc_semaphore_wait_min(sem_done_ptr, gi + 1);
        }
        cb_pop_front(cb_mid, TILE_H);
    };

    auto drain_group = [&](uint32_t gidx_w) {
#ifdef PACK_AB
        const uint32_t which = gidx_w & 1u;
        const uint32_t group = gidx_w >> 1u;
#else
        const uint32_t group = gidx_w;
#endif
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        uint32_t out_page = (b * C + ct * TILE_H) * NtNt + it * Nt + jt;

        // Drain 32 repacked Bfp8_b tiles from cb_out_bfp8 -> DRAM in 4x8 chunks.
        for (uint32_t c0 = 0; c0 < TILE_H; c0 += GRAN_PACK) {
            cb_wait_front(cb_out_bfp8, GRAN_PACK);
            uint32_t rd = get_read_ptr(cb_out_bfp8);
#ifdef PACK_AB
            if (which) {
                for (uint32_t j = 0; j < GRAN_PACK; ++j, rd += bfp8_tile_bytes) {
                    noc_async_write(rd, sb.get_noc_addr(out_page), bfp8_tile_bytes);
                    out_page += NtNt;
                }
            } else {
                for (uint32_t j = 0; j < GRAN_PACK; ++j, rd += bfp8_tile_bytes) {
                    noc_async_write(rd, sa.get_noc_addr(out_page), bfp8_tile_bytes);
                    out_page += NtNt;
                }
            }
#else
            for (uint32_t j = 0; j < GRAN_PACK; ++j, rd += bfp8_tile_bytes) {
                noc_async_write(rd, sa.get_noc_addr(out_page), bfp8_tile_bytes);
                out_page += NtNt;
            }
#endif
            noc_async_writes_flushed();
            cb_pop_front(cb_out_bfp8, GRAN_PACK);
        }
    };

    uint32_t gidx = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi, gidx += group_stride) {
        gather_group(gi);
        drain_group(gidx);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
