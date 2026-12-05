// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move gather writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Per group of 32 post-WH BF16 tiles in cb_mid (c_16, double-buffered depth 64):
//   1. Gather ALL 32 channel tiles from cb_mid -> cb_gather (c_3, depth 32) with ONE L1 barrier,
//      immediately popping cb_mid so compute overlaps Stage 1(gi+1) in parallel!
//   2. Drain 32 repacked Bfp8_b tiles from cb_out_bfp8 (c_17) to DRAM in 4x8 chunks.
// Supports PACK_AB dual-output (a_bfp8, b_bfp8) for 100% 8-bank GDDR6 utilization.
//
// Common runtime args:
//   PACK_AB: dst_a_addr, dst_b_addr
//   single:  dst_addr
// Per-core runtime args: first_group, num_groups, Nt, Ct, group_stride.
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

    constexpr uint32_t cb_gather = 3;
    constexpr uint32_t cb_mid = 16;
    constexpr uint32_t cb_out_bfp8 = 17;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t GRAN_PACK = 8;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BF16_BYTES = TILE_H * TILE_H * BF16_BYTES;       // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;                 // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;            // 512

    constexpr auto dst_a_args = TensorAccessorArgs<0>();
    const auto sa = TensorAccessor(dst_a_args, dst_a_addr);
#ifdef PACK_AB
    constexpr auto dst_b_args = TensorAccessorArgs<dst_a_args.next_compile_time_args_offset()>();
    const auto sb = TensorAccessor(dst_b_args, dst_b_addr);
#endif
    const uint32_t bfp8_tile_bytes = get_tile_size(cb_out_bfp8);             // 1088

    const uint32_t C = Ct * TILE_H;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    uint32_t gidx = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi, gidx += group_stride) {
#ifdef PACK_AB
        const uint32_t which = gidx & 1u;
        const uint32_t group = gidx >> 1u;
#else
        const uint32_t group = gidx;
#endif
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        uint32_t out_page = (b * C + ct * TILE_H) * NtNt + it * Nt + jt;

        // 1. Gather all 32 channel tiles from cb_mid -> cb_gather in ONE burst (1 barrier).
        cb_wait_front(cb_mid, TILE_H);
        const uint32_t group_l1_base = get_read_ptr(cb_mid);
        noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);

        cb_reserve_back(cb_gather, TILE_H);
        uint32_t dst_tile = get_write_ptr(cb_gather);
        for (uint32_t c = 0; c < TILE_H; ++c, dst_tile += TILE_BF16_BYTES) {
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
        cb_push_back(cb_gather, TILE_H);
        cb_pop_front(cb_mid, TILE_H);

        // 2. Drain 32 repacked Bfp8_b tiles from cb_out_bfp8 -> DRAM in 4x8 chunks.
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
    }
    noc_async_write_barrier();
}
