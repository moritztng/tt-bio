// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication inverse channel-move reader (multi-core).
// Reads x [B, C, N, N] (N, C multiples of 32) in (b, it, jt, ct) groups and gathers 32 tiles -> c_0
// in 4-tile batches (GATHER_GRAN=4).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t group_stride = get_arg_val<uint32_t>(4);
    const uint32_t group_wrap_hi = get_arg_val<uint32_t>(5);
    const uint32_t group_wrap_lo = get_arg_val<uint32_t>(6);

    constexpr uint32_t element_size = get_compile_time_arg_val(0);
    constexpr uint32_t scratch_cb_id = get_compile_time_arg_val(1);  // c_24
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(2);       // c_0
    constexpr uint32_t TILE_HEIGHT = get_compile_time_arg_val(3);    // 32
    constexpr uint32_t TILE_WIDTH = get_compile_time_arg_val(4);     // 32
    constexpr uint32_t FACE_HEIGHT = get_compile_time_arg_val(5);    // 16
    constexpr uint32_t FACE_WIDTH = get_compile_time_arg_val(6);     // 16
    constexpr auto src_args = TensorAccessorArgs<7>();

    constexpr uint32_t NUM_FACES_W = TILE_WIDTH / FACE_WIDTH;                 // 2
    constexpr uint32_t face_height_width = FACE_HEIGHT * FACE_WIDTH;          // 256
    constexpr uint32_t tile_bytes = TILE_HEIGHT * TILE_WIDTH * element_size;  // 2048 or 4096
    constexpr uint32_t FACE_ROW_BYTES = FACE_WIDTH * element_size;            // 32 or 64
    constexpr uint32_t FACE_BYTES = face_height_width * element_size;         // 512 or 1024

    const auto s = TensorAccessor(src_args, src_addr);

    const uint32_t C = Ct * TILE_HEIGHT;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

#ifndef RPB_SPLIT
    cb_reserve_back(scratch_cb_id, TILE_HEIGHT);
    const uint32_t group_l1_base = get_write_ptr(scratch_cb_id);
    const uint64_t gather_state_addr = get_noc_addr(group_l1_base);
#endif

    uint32_t group = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

#ifdef RPB_SPLIT
        (void)b;
        (void)it;
        (void)jt;
        (void)ct;
        cb_wait_front(scratch_cb_id, TILE_HEIGHT);
        const uint32_t group_l1_base = get_read_ptr(scratch_cb_id);
        const uint64_t gather_state_addr = get_noc_addr(group_l1_base);
#else
        {
            uint32_t page = (b * C + ct * TILE_HEIGHT) * NtNt + it * Nt + jt;
            uint32_t dst = group_l1_base;
            for (uint32_t cl = 0; cl < TILE_HEIGHT; ++cl) {
                noc_async_read_page(page, s, dst);
                page += NtNt;
                dst += tile_bytes;
            }
        }
        noc_async_read_barrier();
#endif
        noc_async_read_one_packet_set_state(gather_state_addr, FACE_ROW_BYTES);

        constexpr uint32_t GATHER_GRAN = 4;
        for (uint32_t il0 = 0; il0 < TILE_HEIGHT; il0 += GATHER_GRAN) {
            cb_reserve_back(in_cb_id, GATHER_GRAN);
            uint32_t dst_tile_base = get_write_ptr(in_cb_id);
            for (uint32_t g = 0; g < GATHER_GRAN; ++g) {
                const uint32_t il = il0 + g;
                const uint32_t src_il = group_l1_base
                                      + (il / FACE_HEIGHT) * NUM_FACES_W * FACE_BYTES
                                      + (il % FACE_HEIGHT) * FACE_ROW_BYTES;
                uint32_t s0 = src_il;
                uint32_t s1 = src_il + FACE_BYTES;
                uint32_t d0 = dst_tile_base;
                uint32_t d1 = dst_tile_base + FACE_BYTES;
                for (uint32_t cl = 0; cl < FACE_HEIGHT; ++cl) {
                    noc_async_read_one_packet_with_state(s0, d0);
                    noc_async_read_one_packet_with_state(s1, d1);
                    s0 += tile_bytes;
                    s1 += tile_bytes;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                d0 = dst_tile_base + 2 * FACE_BYTES;
                d1 = dst_tile_base + 3 * FACE_BYTES;
                for (uint32_t cl = FACE_HEIGHT; cl < TILE_HEIGHT; ++cl) {
                    noc_async_read_one_packet_with_state(s0, d0);
                    noc_async_read_one_packet_with_state(s1, d1);
                    s0 += tile_bytes;
                    s1 += tile_bytes;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                dst_tile_base += tile_bytes;
            }
            noc_async_read_barrier();
            cb_push_back(in_cb_id, GATHER_GRAN);
        }

#ifdef RPB_SPLIT
        cb_pop_front(scratch_cb_id, TILE_HEIGHT);
#endif
        group += group_stride;
        if (group == group_wrap_hi) {
            group = group_wrap_lo;
        }
    }
}
