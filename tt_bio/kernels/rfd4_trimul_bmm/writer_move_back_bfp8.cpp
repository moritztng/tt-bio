// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move NOC1 half-gather + DRAM writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Partner to reader_move_back_bfp8.cpp:
//   - Waits on sem_ready, gathers rows 16..31 from cb_src -> cb_in1 (c_2) on NOC1 in parallel with BRISC,
//     signals sem_done, then drains previous group's 32 transposed BF16 tiles from cb_out (c_16) -> DRAM.
//
// Common runtime args: dst_addr.
// Per-core runtime args: first_group, num_groups, Nt, Ct.
// Compile-time args: sem_ready_id, sem_done_id, TensorAccessorArgs<2>(dst).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    if (num_groups == 0) {
        return;
    }

    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(0);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(1);
    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto s = TensorAccessor(dst_args, dst_addr);

#ifdef IN_BFP8
    constexpr uint32_t cb_src = 24;
#else
    constexpr uint32_t cb_src = 0;
#endif
    constexpr uint32_t cb_in1 = 2;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t HALF_H = 16;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BYTES = TILE_H * TILE_H * BF16_BYTES;   // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;        // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;   // 512

    const uint32_t src_base0 = get_read_ptr(cb_src);
    volatile tt_l1_ptr uint32_t* sem_ready_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
    const uint64_t sem_done_noc = get_noc_addr(get_semaphore(sem_done_id));

    const uint32_t N = Nt * TILE_H;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    auto gather_bot_half = [&](uint32_t gi) {
        noc_semaphore_wait_min(sem_ready_ptr, gi + 1);
        const uint32_t group_l1_base = src_base0 + (gi & 1u) * TILE_H * TILE_BYTES;
        noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);

        cb_reserve_back(cb_in1, HALF_H);
        uint32_t dst_tile = get_write_ptr(cb_in1);
        // Bottom half il = 16..31 sits in faces 2 & 3 (offset 2*FACE_BYTES).
        for (uint32_t k = 0; k < HALF_H; ++k, dst_tile += TILE_BYTES) {
            const uint32_t src_il = group_l1_base + 2 * FACE_BYTES + k * FACE_ROW_BYTES;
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
        cb_push_back(cb_in1, HALF_H);
        noc_semaphore_inc(sem_done_noc, 1);
    };

    auto write_group = [&](uint32_t gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt0 = rem1 / Ct;
        const uint32_t ct0 = rem1 - jt0 * Ct;
        const uint32_t jt = (jt0 + ct0 + it + b) % Nt;
        const uint32_t ct = (ct0 + jt + it + b) % Ct;

        uint32_t out_page = ((b * N + it * TILE_H) * Nt + jt) * Ct + ct;

        cb_wait_front(cb_out, TILE_H);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t il = 0; il < TILE_H; ++il, rd += TILE_BYTES, out_page += NtCt) {
            noc_async_write_page(out_page, s, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, TILE_H);
    };

    gather_bot_half(0);
    for (uint32_t gi = 1; gi < num_groups; ++gi) {
        gather_bot_half(gi);
        write_group(gi - 1);
    }
    write_group(num_groups - 1);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
