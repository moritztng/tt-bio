// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul fused move_back + LayerNorm reader + NOC0 even-row gather (tt_bio/rfd4/trimul_bmm_fused.py).
// Optimizations:
//   - Generates fp32 1/C systolic-reduction scaler in cb_scaler (c_4) and pre-broadcasts
//     gamma/beta row 0 -> all 32 rows in L1 ONCE at startup.
//   - Dual-NOC 50/50 split L1 row gather: BRISC (NOC0) gathers even rows (0,2,...,30) -> cb_in0 (c_1)
//     while NCRISC (NOC1) simultaneously gathers odd rows (1,3,...,31) -> cb_in1 (c_5), doubling
//     L1 gather throughput with ZERO extra L1!
//
// Common runtime args: x_addr, gamma_addr, beta_addr.
// Per-core runtime args: first_unit, num_units.
// Compile-time args: Nt, Ct, SCALER_FP32, STAGE_DEPTH, sem_ready_id, sem_done_id, TensorAccessorArgs<6>(x,g,b).
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void bcast_bf16_tile_row0(uint32_t addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    uint32_t r0[8], r1[8];
    for (uint32_t k = 0; k < 8; ++k) {
        r0[k] = p[k];
        r1[k] = p[128 + k];
    }
    for (uint32_t row = 1; row < 16; ++row) {
        const uint32_t off = row * 8;
        for (uint32_t k = 0; k < 8; ++k) {
            p[off + k] = r0[k];
            p[128 + off + k] = r1[k];
        }
    }
    for (uint32_t row = 0; row < 16; ++row) {
        const uint32_t off = row * 8;
        for (uint32_t k = 0; k < 8; ++k) {
            p[256 + off + k] = r0[k];
            p[384 + off + k] = r1[k];
        }
    }
}

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t gamma_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t beta_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    const uint32_t unit_stride = get_arg_val<uint32_t>(2);
    if (num_units == 0) {
        return;
    }

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER_FP32 = get_compile_time_arg_val(2);
    constexpr uint32_t STAGE_DEPTH = get_compile_time_arg_val(3);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(4);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(5);

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BYTES = TILE_H * TILE_H * BF16_BYTES;   // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;        // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;   // 512
    constexpr uint32_t C_TILES = Ct * 32;

#ifdef IN_BFP8
    constexpr uint32_t cb_dst = 0;   // cb_raw (Bfp8_b)
#else
    constexpr uint32_t cb_dst = 24;  // cb_stage (Float16_b)
#endif
    constexpr uint32_t cb_in0 = 1;
    constexpr uint32_t cb_gamma = 2;
    constexpr uint32_t cb_beta = 3;
    constexpr uint32_t cb_scaler = 4;
    constexpr uint32_t cb_stage = 24;

    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, x_addr);
    const auto sg = TensorAccessor(g_args, gamma_addr);
    const auto sb = TensorAccessor(b_args, beta_addr);

    const uint32_t tb_x = get_tile_size(cb_dst);
    const uint64_t sem_ready_noc = get_noc_addr(get_semaphore(sem_ready_id));
    volatile tt_l1_ptr uint32_t* sem_done_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));

    // 1. Fill bf16 row-reduction scaler tile (all entries = 1.0 / C, packed 2 bf16 per u32).
    {
        cb_reserve_back(cb_scaler, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = SCALER_FP32;
        }
        cb_push_back(cb_scaler, 1);
    }

    // 2. Read gamma/beta row-0 tiles and broadcast row 0 across all 32 rows in L1 ONCE.
    {
        cb_reserve_back(cb_gamma, Ct);
        cb_reserve_back(cb_beta, Ct);
        const uint32_t wg0 = get_write_ptr(cb_gamma);
        const uint32_t wb0 = get_write_ptr(cb_beta);
        for (uint32_t t = 0; t < Ct; ++t) {
            noc_async_read_page(t, sg, wg0 + t * TILE_BYTES);
            noc_async_read_page(t, sb, wb0 + t * TILE_BYTES);
        }
        noc_async_read_barrier();
        for (uint32_t t = 0; t < Ct; ++t) {
            bcast_bf16_tile_row0(wg0 + t * TILE_BYTES);
            bcast_bf16_tile_row0(wb0 + t * TILE_BYTES);
        }
        cb_push_back(cb_gamma, Ct);
        cb_push_back(cb_beta, Ct);
    }

    constexpr uint32_t NtNt = Nt * Nt;
    auto read_unit = [&](uint32_t u) {
        const uint32_t b = u / NtNt;
        const uint32_t rem = u - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;

        cb_reserve_back(cb_dst, C_TILES);
        uint32_t dst = get_write_ptr(cb_dst);
        uint32_t page = (b * C_TILES) * NtNt + it * Nt + jt;
        for (uint32_t c = 0; c < C_TILES; ++c, dst += tb_x, page += NtNt) {
            noc_async_read_page(page, sx, dst);
        }
        noc_async_read_barrier();
        cb_push_back(cb_dst, C_TILES);
    };

    auto gather_even_rows = [&](uint32_t stage_base) {
        noc_async_read_one_packet_set_state(get_noc_addr(stage_base), FACE_ROW_BYTES);
        for (uint32_t il = 0; il < TILE_H; il += 2) {
            cb_reserve_back(cb_in0, Ct);
            uint32_t dst_tile = get_write_ptr(cb_in0);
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
            cb_push_back(cb_in0, Ct);
        }
    };

#ifdef IN_BFP8
    read_unit(first_unit);
    for (uint32_t ui = 0; ui < num_units; ++ui) {
        if (ui + 1 < num_units) {
            read_unit(first_unit + (ui + 1) * unit_stride);
        }
        cb_wait_front(cb_stage, C_TILES);
        const uint32_t stage_base = get_read_ptr(cb_stage);
        noc_semaphore_inc(sem_ready_noc, 1);
        gather_even_rows(stage_base);
        noc_semaphore_wait_min(sem_done_ptr, ui + 1);
        cb_pop_front(cb_stage, C_TILES);
    }
#else
    read_unit(first_unit);
    for (uint32_t ui = 0; ui < num_units; ++ui) {
        cb_wait_front(cb_stage, C_TILES);
        const uint32_t stage_base = get_read_ptr(cb_stage);
        noc_semaphore_inc(sem_ready_noc, 1);
        gather_even_rows(stage_base);
        if constexpr (STAGE_DEPTH >= 2) {
            if (ui + 1 < num_units) {
                read_unit(first_unit + (ui + 1) * unit_stride);
            }
        }
        noc_semaphore_wait_min(sem_done_ptr, ui + 1);
        cb_pop_front(cb_stage, C_TILES);
        if constexpr (STAGE_DEPTH < 2) {
            if (ui + 1 < num_units) {
                read_unit(first_unit + (ui + 1) * unit_stride);
            }
        }
    }
#endif
    noc_async_atomic_barrier();
}
