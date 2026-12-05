// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm gather+writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Waits on C = Ct*32 BF16 channel tiles in cb_stage (c_24) for unit (b, it, jt),
// pipelines across 32 rows il = 0..31:
//   1. Gathers Ct row tiles from cb_stage -> cb_in (c_1, depth 2*Ct).
//   2. Drains previous row's Ct normalized BF16 tiles from cb_out (c_16, depth 2*Ct) -> DRAM [B, N, N, C].
//
// Common runtime args: dst_addr.
// Per-core runtime args: first_unit, num_units.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t C_TILES = Ct * 32;

    constexpr uint32_t cb_in = 1;
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_stage = 24;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BYTES = TILE_H * TILE_H * BF16_BYTES;   // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;        // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;   // 512

    constexpr auto dst_args = TensorAccessorArgs<2>();
    const auto sd = TensorAccessor(dst_args, dst_addr);

    constexpr uint32_t N = Nt * TILE_H;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t NtCt = Nt * Ct;

    auto gather_row = [&](uint32_t stage_base, uint32_t il) {
        cb_reserve_back(cb_in, Ct);
        uint32_t dst_tile = get_write_ptr(cb_in);
        const uint32_t il_off = (il / FACE_H) * NUM_FACES_W * FACE_BYTES
                              + (il % FACE_H) * FACE_ROW_BYTES;
        for (uint32_t ct = 0; ct < Ct; ++ct, dst_tile += TILE_BYTES) {
            const uint32_t src_ct = stage_base + ct * 32 * TILE_BYTES + il_off;
            uint32_t s0 = src_ct;
            uint32_t s1 = src_ct + FACE_BYTES;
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
        cb_push_back(cb_in, Ct);
    };

    auto write_row = [&](uint32_t out_page) {
        cb_wait_front(cb_out, Ct);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < Ct; ++t, rd += TILE_BYTES) {
            noc_async_write(rd, sd.get_noc_addr(out_page + t), TILE_BYTES);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Ct);
    };

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t b = u / NtNt;
        const uint32_t rem = u - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;

        cb_wait_front(cb_stage, C_TILES);
        const uint32_t stage_base = get_read_ptr(cb_stage);
        noc_async_read_one_packet_set_state(get_noc_addr(stage_base), FACE_ROW_BYTES);

        uint32_t out_page = ((b * N + it * TILE_H) * Nt + jt) * Ct;
        gather_row(stage_base, 0);
        for (uint32_t il = 1; il < TILE_H; ++il) {
            gather_row(stage_base, il);
            write_row(out_page);
            out_page += NtCt;
        }
        write_row(out_page);

        cb_pop_front(cb_stage, C_TILES);
    }
    noc_async_write_barrier();
}
