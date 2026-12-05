// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8/BF16 inverse channel-move gather+writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Waits on 32 BF16 channel tiles in cb_src (c_24 if IN_BFP8 else c_0), pipelined in 8 chunks of 4 rows:
//   1. L1 NOC gather 4 row tiles -> cb_in (c_1, depth 8).
//   2. Drain previous 4 transposed BF16 tiles from cb_out (c_16, depth 8) -> DRAM [B, N, N, C].
//
// Common runtime args: dst_addr.
// Per-core runtime args: first_group, num_groups, Nt, Ct.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);

#ifdef IN_BFP8
    constexpr uint32_t cb_src = 24;
#else
    constexpr uint32_t cb_src = 0;
#endif
    constexpr uint32_t cb_in = 1;
    constexpr uint32_t cb_out = 16;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t GRAN = 4;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BYTES = TILE_H * TILE_H * BF16_BYTES;   // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;        // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;   // 512

    constexpr auto dst_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(dst_args, dst_addr);

    const uint32_t N = Nt * TILE_H;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    auto gather_chunk = [&](uint32_t group_l1_base, uint32_t il0) {
        cb_reserve_back(cb_in, GRAN);
        uint32_t dst_tile = get_write_ptr(cb_in);
        for (uint32_t j = 0; j < GRAN; ++j, dst_tile += TILE_BYTES) {
            const uint32_t il = il0 + j;
            const uint32_t src_il = group_l1_base
                                  + (il / FACE_H) * NUM_FACES_W * FACE_BYTES
                                  + (il % FACE_H) * FACE_ROW_BYTES;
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
        cb_push_back(cb_in, GRAN);
    };

    auto write_chunk = [&](uint32_t& out_page) {
        cb_wait_front(cb_out, GRAN);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < GRAN; ++j, rd += TILE_BYTES) {
            noc_async_write(rd, s.get_noc_addr(out_page), TILE_BYTES);
            out_page += NtCt;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, GRAN);
    };

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        uint32_t out_page = ((b * N + it * TILE_H) * Nt + jt) * Ct + ct;

        cb_wait_front(cb_src, TILE_H);
        const uint32_t group_l1_base = get_read_ptr(cb_src);
        noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);

        gather_chunk(group_l1_base, 0);
        for (uint32_t il0 = GRAN; il0 < TILE_H; il0 += GRAN) {
            gather_chunk(group_l1_base, il0);
            write_chunk(out_page);
        }
        write_chunk(out_page);

        cb_pop_front(cb_src, TILE_H);
    }
    noc_async_write_barrier();
}
