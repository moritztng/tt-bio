// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move BACKWARD reader (multi-core).
// Reads da [B, C, N, N] (32 tiles) into scratch, then overlaps p+g DRAM reads from xw
// [B, N, N, Cw] on NOC0-READ with non-posted NOC0-WRITE L1 gather of da (8 tiles/chunk)
// for full-duplex NOC0 utilization.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t da_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t xw_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t p_off = get_common_arg_val<uint32_t>(2);
    const uint32_t g_off = get_common_arg_val<uint32_t>(3);
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t Ctw = get_arg_val<uint32_t>(4);

    constexpr uint32_t da_elem_size = get_compile_time_arg_val(0);
    constexpr uint32_t scratch_cb_id = get_compile_time_arg_val(1);  // c_24
    constexpr uint32_t in_cb_id = get_compile_time_arg_val(2);       // c_0
    constexpr uint32_t cb_p = get_compile_time_arg_val(3);           // c_1
    constexpr uint32_t cb_g = get_compile_time_arg_val(4);           // c_2
    constexpr uint32_t TILE_HEIGHT = get_compile_time_arg_val(5);    // 32
    constexpr uint32_t TILE_WIDTH = get_compile_time_arg_val(6);     // 32
    constexpr uint32_t FACE_HEIGHT = get_compile_time_arg_val(7);    // 16
    constexpr uint32_t FACE_WIDTH = get_compile_time_arg_val(8);     // 16
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(9);       // 0 or 1
    constexpr uint32_t cb_mask = get_compile_time_arg_val(10);       // c_3
    constexpr uint32_t cb_mscratch = get_compile_time_arg_val(11);   // c_4
    constexpr uint32_t cb_ones = get_compile_time_arg_val(12);       // c_5
    constexpr auto da_args = TensorAccessorArgs<13>();
    constexpr auto xw_args = TensorAccessorArgs<da_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<xw_args.next_compile_time_args_offset()>();

    constexpr uint32_t NUM_FACES_W = TILE_WIDTH / FACE_WIDTH;                 // 2
    constexpr uint32_t face_height_width = FACE_HEIGHT * FACE_WIDTH;          // 256
    constexpr uint32_t da_tile_bytes = TILE_HEIGHT * TILE_WIDTH * da_elem_size;
    constexpr uint32_t FACE_ROW_BYTES = FACE_WIDTH * da_elem_size;
    constexpr uint32_t FACE_BYTES = face_height_width * da_elem_size;
    constexpr uint32_t GATHER_GRAN = 8;

    const auto da_s = TensorAccessor(da_args, da_addr);
    const auto xw_s = TensorAccessor(xw_args, xw_addr);
    const auto mask_s = TensorAccessor(mask_args, mask_addr);
    const uint32_t pg_tile_bytes = get_tile_size(cb_p);

    const uint32_t N = Nt * TILE_HEIGHT;
    const uint32_t C = Ct * TILE_HEIGHT;
    const uint32_t NtNt = Nt * Nt;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t row_in = Nt * Ctw;
    const uint32_t groups_per_b = Nt * NtCt;

    cb_reserve_back(scratch_cb_id, TILE_HEIGHT);
    const uint32_t group_l1_base = get_write_ptr(scratch_cb_id);

    uint32_t mscratch_l1 = 0;
    if constexpr (HAS_MASK) {
        cb_reserve_back(cb_ones, 1);
        volatile tt_l1_ptr uint32_t* ones_p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t w = 0; w < 512; ++w) {
            ones_p[w] = 0x3F803F80u;  // bf16(1.0) x 2
        }
        cb_push_back(cb_ones, 1);
        cb_reserve_back(cb_mscratch, 1);
        mscratch_l1 = get_write_ptr(cb_mscratch);
    }

    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t group = first_group + gi;
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        uint32_t da_page = (b * C + ct * TILE_HEIGHT) * NtNt + it * Nt + jt;
        uint32_t da_dst = group_l1_base;
        if constexpr (HAS_MASK) {
            const uint32_t mask_page = (b * Nt + it) * Nt + jt;
            noc_async_read_page(mask_page, mask_s, mscratch_l1);
        }
        for (uint32_t k = 0; k < TILE_HEIGHT; ++k) {
            noc_async_read_page(da_page, da_s, da_dst);
            da_page += NtNt;
            da_dst += da_tile_bytes;
        }
        noc_async_read_barrier();

        const uint32_t base_in = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ctw;
        uint32_t pp = base_in + p_off + ct;
        uint32_t pg = base_in + g_off + ct;

        for (uint32_t il0 = 0; il0 < TILE_HEIGHT; il0 += GATHER_GRAN) {
            cb_reserve_back(cb_p, GATHER_GRAN);
            cb_reserve_back(cb_g, GATHER_GRAN);
            cb_reserve_back(in_cb_id, GATHER_GRAN);
            uint32_t lp = get_write_ptr(cb_p);
            uint32_t lg = get_write_ptr(cb_g);
            for (uint32_t g = 0; g < GATHER_GRAN; ++g) {
                noc_async_read_page(pp, xw_s, lp);
                noc_async_read_page(pg, xw_s, lg);
                lp += pg_tile_bytes;
                lg += pg_tile_bytes;
                pp += row_in;
                pg += row_in;
            }

            uint32_t dst_tile_base = get_write_ptr(in_cb_id);
            noc_async_write_one_packet_set_state<false>(get_noc_addr(dst_tile_base), FACE_ROW_BYTES);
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
                    noc_async_write_one_packet_with_state<false>(s0, d0);
                    noc_async_write_one_packet_with_state<false>(s1, d1);
                    s0 += da_tile_bytes;
                    s1 += da_tile_bytes;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                d0 = dst_tile_base + 2 * FACE_BYTES;
                d1 = dst_tile_base + 3 * FACE_BYTES;
                for (uint32_t cl = FACE_HEIGHT; cl < TILE_HEIGHT; ++cl) {
                    noc_async_write_one_packet_with_state<false>(s0, d0);
                    noc_async_write_one_packet_with_state<false>(s1, d1);
                    s0 += da_tile_bytes;
                    s1 += da_tile_bytes;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                dst_tile_base += da_tile_bytes;
            }
            if constexpr (HAS_MASK) {
                // Fill col 0 of mask tile (face 0 col 0 = j=0..15, face 2 col 0 = j=16..31)
                // while DRAM reads + NOC0-WRITE L1 gather are in flight.
                cb_reserve_back(cb_mask, GATHER_GRAN);
                uint32_t lm = get_write_ptr(cb_mask);
                volatile tt_l1_ptr uint16_t* msrc =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(mscratch_l1);
                for (uint32_t g = 0; g < GATHER_GRAN; ++g) {
                    const uint32_t il = il0 + g;
                    const uint32_t s0 = ((il >> 4) * 2) * 256 + (il & 15) * 16;
                    volatile tt_l1_ptr uint16_t* mdst =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lm + g * pg_tile_bytes);
                    for (uint32_t r = 0; r < 16; ++r) {
                        mdst[r * 16] = msrc[s0 + r];
                        mdst[512 + r * 16] = msrc[s0 + 256 + r];
                    }
                }
                cb_push_back(cb_mask, GATHER_GRAN);
            }
            noc_async_write_barrier();
            noc_async_read_barrier();
            cb_push_back(cb_p, GATHER_GRAN);
            cb_push_back(cb_g, GATHER_GRAN);
            cb_push_back(in_cb_id, GATHER_GRAN);
        }
    }
}
