// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm NOC1 odd-row gather + DRAM writer (tt_bio/rfd4/trimul_bmm_fused.py).
// Partner to reader_move_back_ln.cpp:
//   - Waits on sem_ready, gathers odd rows (1,3,...,31) -> cb_in1 (c_5) on NOC1 in parallel with BRISC
//     gathering even rows (0,2,...,30) -> cb_in0 (c_1) on NOC0, while streaming normalized rows
//     from cb_out (c_16) -> DRAM [B, N, N, C] with bank-staggered column order.
//
// Common runtime args: dst_addr.
// Per-core runtime args: first_unit, num_units, bank_shift.
// Compile-time args: Nt, Ct, STAGE_DEPTH, sem_ready_id, sem_done_id, TensorAccessorArgs<5>(dst).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    const uint32_t unit_stride = get_arg_val<uint32_t>(2);
    const uint32_t bank_shift = get_arg_val<uint32_t>(3);
    if (num_units == 0) {
        return;
    }

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t STAGE_DEPTH = get_compile_time_arg_val(2);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(3);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(4);
    constexpr uint32_t C_TILES = Ct * 32;

    constexpr uint32_t cb_in1 = 5;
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

    constexpr auto dst_args = TensorAccessorArgs<5>();
    const auto sd = TensorAccessor(dst_args, dst_addr);

    const uint32_t stage_base0 = get_read_ptr(cb_stage);
    volatile tt_l1_ptr uint32_t* sem_ready_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
    const uint64_t sem_done_noc = get_noc_addr(get_semaphore(sem_done_id));

    constexpr uint32_t N = Nt * TILE_H;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t NtCt = Nt * Ct;
    const uint32_t bs_ct = bank_shift % Ct;

    auto gather_odd_row = [&](uint32_t stage_base, uint32_t il) {
        cb_reserve_back(cb_in1, Ct);
        uint32_t dst_tile = get_write_ptr(cb_in1);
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
        cb_push_back(cb_in1, Ct);
    };

    auto write_row = [&](uint32_t out_page) {
        cb_wait_front(cb_out, Ct);
        const uint32_t rd_base = get_read_ptr(cb_out);
        uint32_t t = bs_ct;
        for (uint32_t tt = 0; tt < Ct; ++tt) {
            noc_async_write_page(out_page + t, sd, rd_base + t * TILE_BYTES);
            if (++t == Ct) t = 0;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Ct);
    };

    for (uint32_t ui = 0; ui < num_units; ++ui) {
        const uint32_t u = first_unit + ui * unit_stride;
        const uint32_t b = u / NtNt;
        const uint32_t rem = u - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;

        noc_semaphore_wait_min(sem_ready_ptr, ui + 1);
        const uint32_t stage_base =
            stage_base0 + ((STAGE_DEPTH >= 2) ? ((ui & 1u) * C_TILES * TILE_BYTES) : 0u);
        noc_async_read_one_packet_set_state(get_noc_addr(stage_base), FACE_ROW_BYTES);

        uint32_t out_page = ((b * N + it * TILE_H) * Nt + jt) * Ct;
        gather_odd_row(stage_base, 1);
        write_row(out_page);
        out_page += NtCt;
        for (uint32_t k = 1; k < 16; ++k) {
            gather_odd_row(stage_base, 2 * k + 1);
            write_row(out_page);
            out_page += NtCt;
            write_row(out_page);
            out_page += NtCt;
        }
        noc_semaphore_inc(sem_done_noc, 1);
        write_row(out_page);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
