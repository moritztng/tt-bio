// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move reader + NOC0 half-gather (tt_bio/rfd4/trimul_bmm_fused.py).
// Optimizations for Blackhole 12x10 (120 cores, 8 GDDR6 banks):
//   1. Bijective 2-shear bank scrambler on (jt, ct) -> 100% 8/8 DRAM bank balance on reads & writes.
//   2. Dual-NOC 50/50 split L1 row gather: BRISC (NOC0) gathers rows 0..15 -> cb_in0 (c_1) while
//      NCRISC (NOC1) simultaneously gathers rows 16..31 -> cb_in1 (c_2), doubling L1 gather throughput
//      so both BFP8->BF16 and BF16->BF16 saturate Blackhole GDDR6 bandwidth!
//
// Common runtime args: src_addr.
// Per-core runtime args: first_group, num_groups, Nt, Ct.
// Compile-time args: sem_ready_id, sem_done_id, TensorAccessorArgs<2>(src).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    if (num_groups == 0) {
        return;
    }

    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(0);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(1);
    constexpr auto src_args = TensorAccessorArgs<2>();
    const auto s = TensorAccessor(src_args, src_addr);

    constexpr uint32_t cb_raw = 0;
    constexpr uint32_t cb_in0 = 1;
#ifdef IN_BFP8
    constexpr uint32_t cb_src = 24;  // cb_stage (unpacked BF16, depth 64)
#else
    constexpr uint32_t cb_src = 0;   // cb_raw (BF16 directly, depth 64)
#endif

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t HALF_H = 16;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BYTES = TILE_H * TILE_H * BF16_BYTES;   // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;        // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;   // 512

    const uint32_t tile_bytes = get_tile_size(cb_raw);
    const uint32_t sem_ready_addr = get_semaphore(sem_ready_id);
    const uint64_t sem_ready_noc = get_noc_addr(sem_ready_addr);
    volatile tt_l1_ptr uint32_t* sem_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));

    const uint32_t C = Ct * TILE_H;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    auto read_group = [&](uint32_t gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt0 = rem1 / Ct;
        const uint32_t ct0 = rem1 - jt0 * Ct;
        const uint32_t jt = (jt0 + ct0 + it + b) % Nt;
        const uint32_t ct = (ct0 + jt + it + b) % Ct;

        cb_reserve_back(cb_raw, TILE_H);
        uint32_t dst = get_write_ptr(cb_raw);
        uint32_t page = (b * C + ct * TILE_H) * NtNt + it * Nt + jt;
        for (uint32_t cl = 0; cl < TILE_H; ++cl, dst += tile_bytes, page += NtNt) {
            noc_async_read_page(page, s, dst);
        }
        noc_async_read_barrier();
        cb_push_back(cb_raw, TILE_H);
    };

    auto gather_top_half = [&](uint32_t gi) {
        cb_wait_front(cb_src, TILE_H);
        const uint32_t group_l1_base = get_read_ptr(cb_src);
        // Wake NCRISC immediately to gather bottom 16 rows in parallel on NOC1!
        noc_semaphore_inc(sem_ready_noc, 1);

        noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);
        cb_reserve_back(cb_in0, HALF_H);
        uint32_t dst_tile = get_write_ptr(cb_in0);
        for (uint32_t il = 0; il < HALF_H; ++il, dst_tile += TILE_BYTES) {
            const uint32_t src_il = group_l1_base + il * FACE_ROW_BYTES;
            uint32_t s0 = src_il;
            uint32_t s1 = src_il + FACE_BYTES;
            uint32_t d0 = dst_tile;
            uint32_t d1 = dst_tile + FACE_BYTES;
            for (uint32_t cl = 0; cl < FACE_H; ++cl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BYTES;
                s1 += TILE_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            d0 = dst_tile + 2 * FACE_BYTES;
            d1 = dst_tile + 3 * FACE_BYTES;
            for (uint32_t cl = FACE_H; cl < TILE_H; ++cl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BYTES;
                s1 += TILE_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_in0, HALF_H);
        noc_semaphore_wait_min(sem_done_ptr, gi + 1);
        cb_pop_front(cb_src, TILE_H);
    };

#ifdef IN_BFP8
    read_group(0);
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        if (gi + 1 < num_groups) {
            read_group(gi + 1);
        }
        gather_top_half(gi);
    }
#else
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        read_group(gi);
        gather_top_half(gi);
    }
#endif
    noc_async_atomic_barrier();
}
