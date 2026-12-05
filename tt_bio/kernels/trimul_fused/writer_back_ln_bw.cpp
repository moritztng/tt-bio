// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused (out_norm_bw + move_fwd) writer (P=2, R=16 rows/unit).
// Waits for R * Ct tiles of dx^T in double-buffered cb_out, L1-gathers into C half-tiles (1 KB
// each, 8-slot ping-pong ring) and writes contiguously to dab [B, C, N, N] at offset part * 1024.
// At exit, writes packed per-core fp32 [dgamma | dbeta] partials into [n_cores, 1, 2*C] if DO_W=1.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t DO_W = get_compile_time_arg_val(2);

    constexpr uint32_t R = 16;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t C = Ct * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t ROW_STRIDE = Ct * TILE_BYTES;
    constexpr uint32_t BATCH = 8;
    constexpr uint32_t STAGE_SLOTS = 16;

    constexpr uint32_t cb_out = 16, cb_wo_gn = 20, cb_stage_out = 25;

    constexpr auto d_args = TensorAccessorArgs<3>();
    const auto sd = TensorAccessor(d_args, dst_addr);

    cb_reserve_back(cb_stage_out, STAGE_SLOTS);
    const uint32_t stage_base0 = get_write_ptr(cb_stage_out);
    noc_async_read_one_packet_set_state(get_noc_addr(stage_base0), FACE_ROW_BYTES);

    uint32_t half = 0;
    bool half_dirty[2] = {false, false};

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t off = part * HALF_BYTES;

        cb_wait_front(cb_out, R * Ct);
        const uint32_t base = get_read_ptr(cb_out);

        uint32_t out_page = (b * C) * NtNt + it * Nt + jt;
        for (uint32_t ct = 0; ct < Ct; ++ct) {
            const uint32_t ct_base = base + ct * TILE_BYTES;
            for (uint32_t cl0 = 0; cl0 < 32; cl0 += BATCH) {
                if (half_dirty[half]) {
                    noc_async_writes_flushed();
                }
                const uint32_t batch_base = stage_base0 + (half * BATCH) * HALF_BYTES;
                for (uint32_t k = 0; k < BATCH; ++k) {
                    const uint32_t cl = cl0 + k;
                    const uint32_t dst_half = batch_base + k * HALF_BYTES;
                    const uint32_t src_cl = ct_base
                                          + (cl / 16) * 2 * FACE_BYTES
                                          + (cl % 16) * FACE_ROW_BYTES;
                    uint32_t s0 = src_cl;
                    uint32_t s1 = src_cl + FACE_BYTES;
                    uint32_t d0 = dst_half;
                    uint32_t d1 = dst_half + FACE_BYTES;
                    for (uint32_t il = 0; il < R; ++il) {
                        noc_async_read_one_packet_with_state(s0, d0);
                        noc_async_read_one_packet_with_state(s1, d1);
                        s0 += ROW_STRIDE;
                        s1 += ROW_STRIDE;
                        d0 += FACE_ROW_BYTES;
                        d1 += FACE_ROW_BYTES;
                    }
                }
                noc_async_read_barrier();

                for (uint32_t k = 0; k < BATCH; ++k) {
                    noc_async_write(batch_base + k * HALF_BYTES, sd.get_noc_addr(out_page, off), HALF_BYTES);
                    out_page += NtNt;
                }
                half_dirty[half] = true;
                half ^= 1u;
            }
        }
        cb_pop_front(cb_out, R * Ct);
    }
    noc_async_write_barrier();

    if constexpr (DO_W) {
        constexpr auto p_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
        const uint32_t core = get_arg_val<uint32_t>(2);
        const auto sp = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1));
        const uint32_t ta = get_tile_size(cb_wo_gn);
        const uint32_t row_base = core * 2 * Ct;
        if (num_units > 0) {
            cb_wait_front(cb_wo_gn, Ct);
            uint32_t ra = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Ct; ++j) {
                noc_async_write(ra, sp.get_noc_addr(row_base + j), ta);
                ra += ta;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_wo_gn, Ct);

            cb_wait_front(cb_wo_gn, Ct);
            uint32_t rb = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Ct; ++j) {
                noc_async_write(rb, sp.get_noc_addr(row_base + Ct + j), ta);
                rb += ta;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_wo_gn, Ct);
        }
    }
}
