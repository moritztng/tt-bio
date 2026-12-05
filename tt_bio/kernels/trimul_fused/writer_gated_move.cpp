// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication forward channel-move gather writer (multi-core).
// Writes output [B, C, N, N] (N, C multiples of 32) from 32 post-WH tiles per (b, it, jt, ct) group.
// Shared by both `trimul_gated_move` and `trimul_move_fwd`.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t group_stride = get_arg_val<uint32_t>(4);
    const uint32_t group_wrap_hi = get_arg_val<uint32_t>(5);
    const uint32_t group_wrap_lo = get_arg_val<uint32_t>(6);

    constexpr uint32_t element_size = get_compile_time_arg_val(0);
    constexpr uint32_t cb_id_in = get_compile_time_arg_val(1);     // c_16
    constexpr uint32_t TILE_HEIGHT = get_compile_time_arg_val(2);  // 32
    constexpr uint32_t TILE_WIDTH = get_compile_time_arg_val(3);   // 32
    constexpr uint32_t FACE_HEIGHT = get_compile_time_arg_val(4);  // 16
    constexpr uint32_t FACE_WIDTH = get_compile_time_arg_val(5);   // 16
    constexpr uint32_t stage_cb_id = get_compile_time_arg_val(6);  // c_24
    constexpr auto dst_args = TensorAccessorArgs<7>();

    constexpr uint32_t NUM_FACES_W = TILE_WIDTH / FACE_WIDTH;                 // 2
    constexpr uint32_t face_height_width = FACE_HEIGHT * FACE_WIDTH;          // 256
    constexpr uint32_t tile_bytes = TILE_HEIGHT * TILE_WIDTH * element_size;  // 2048 or 4096
    constexpr uint32_t FACE_ROW_BYTES = FACE_WIDTH * element_size;            // 32 or 64
    constexpr uint32_t FACE_BYTES = face_height_width * element_size;         // 512 or 1024

    const auto s = TensorAccessor(dst_args, dst_addr);

    cb_reserve_back(stage_cb_id, 2);
    const uint32_t stage_base0 = get_write_ptr(stage_cb_id);
    noc_async_read_one_packet_set_state(get_noc_addr(stage_base0), FACE_ROW_BYTES);

    bool slot_dirty[2] = {false, false};

    const uint32_t C = Ct * TILE_HEIGHT;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    uint32_t group = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        uint32_t out_page = (b * C + ct * TILE_HEIGHT) * NtNt + it * Nt + jt;

        cb_wait_front(cb_id_in, TILE_HEIGHT);
        const uint32_t group_l1_base = get_read_ptr(cb_id_in);

        for (uint32_t c = 0; c < TILE_HEIGHT; ++c) {
            const uint32_t slot = c & 1u;
            const uint32_t stage_base = stage_base0 + slot * tile_bytes;
            if (slot_dirty[slot]) {
                noc_async_writes_flushed();
            }

            const uint32_t src_c = group_l1_base
                                 + (c / FACE_HEIGHT) * NUM_FACES_W * FACE_BYTES
                                 + (c % FACE_HEIGHT) * FACE_ROW_BYTES;
            uint32_t s0 = src_c;
            uint32_t s1 = src_c + FACE_BYTES;
            uint32_t d0 = stage_base;
            uint32_t d1 = stage_base + FACE_BYTES;
            for (uint32_t il = 0; il < FACE_HEIGHT; ++il) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += tile_bytes;
                s1 += tile_bytes;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            d0 = stage_base + 2 * FACE_BYTES;
            d1 = stage_base + 3 * FACE_BYTES;
            for (uint32_t il = FACE_HEIGHT; il < TILE_HEIGHT; ++il) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += tile_bytes;
                s1 += tile_bytes;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            noc_async_read_barrier();

            noc_async_write(stage_base, s.get_noc_addr(out_page), tile_bytes);
            out_page += NtNt;
            slot_dirty[slot] = true;
        }

        noc_async_write_barrier();
        slot_dirty[0] = false;
        slot_dirty[1] = false;
        cb_pop_front(cb_id_in, TILE_HEIGHT);

        group += group_stride;
        if (group == group_wrap_hi) {
            group = group_wrap_lo;
        }
    }
}
