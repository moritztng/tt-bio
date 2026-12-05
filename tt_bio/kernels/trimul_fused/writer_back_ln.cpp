// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused move_back + out_norm writer (P=2, R=16 rows/unit).
// Full-duplex on NOC1: issues DRAM writes for row il BEFORE gathering row il+1 from cb_stage
// on NOC1 read port, overlapping L1 gather with in-flight DRAM writes before flushing.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t CT_R = get_compile_time_arg_val(2);
    constexpr uint32_t CT_W = Ct - CT_R;

    constexpr uint32_t R = 16;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t N = Nt * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t cb_in_w = 1, cb_sync = 12, cb_out = 16, cb_stage = 24;

    constexpr auto d_args = TensorAccessorArgs<3>();
    const auto sd = TensorAccessor(d_args, dst_addr);
    const uint32_t tb = get_tile_size(cb_out);

    auto issue_gather = [&](uint32_t stage, uint32_t il) {
        cb_reserve_back(cb_in_w, CT_W);
        uint32_t d_tile = get_write_ptr(cb_in_w);
        for (uint32_t ct = CT_R; ct < Ct; ++ct) {
            uint32_t s0 = stage + ct * 32 * HALF_BYTES + il * FACE_ROW_BYTES;
            uint32_t s1 = s0 + FACE_BYTES;
            uint32_t d0 = d_tile;
            uint32_t d1 = d_tile + FACE_BYTES;
            for (uint32_t cl = 0; cl < 16; ++cl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += HALF_BYTES;
                s1 += HALF_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            d0 = d_tile + 2 * FACE_BYTES;
            d1 = d_tile + 3 * FACE_BYTES;
            for (uint32_t cl = 16; cl < 32; ++cl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += HALF_BYTES;
                s1 += HALF_BYTES;
                d0 += FACE_ROW_BYTES;
                d1 += FACE_ROW_BYTES;
            }
            d_tile += TILE_BYTES;
        }
    };

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t i_base = b * N + it * 32 + part * R;

        uint32_t stage = 0;
        if constexpr (CT_W > 0) {
            cb_wait_front(cb_stage, 1);
            stage = get_read_ptr(cb_stage);
            noc_async_read_one_packet_set_state(get_noc_addr(stage), FACE_ROW_BYTES);
            issue_gather(stage, 0);
            noc_async_read_barrier();
            cb_push_back(cb_in_w, CT_W);
            if constexpr (R > 1) {
                issue_gather(stage, 1);
                noc_async_read_barrier();
                cb_push_back(cb_in_w, CT_W);
            }
        }

        for (uint32_t il = 0; il < R; ++il) {
            const uint32_t page = ((i_base + il) * Nt + jt) * Ct;
            cb_wait_front(cb_out, Ct);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < Ct; ++t) {
                noc_async_write_page(page + t, sd, rd);
                rd += tb;
            }
            if constexpr (CT_W > 0) {
                if (il + 2 < R) {
                    issue_gather(stage, il + 2);
                    noc_async_read_barrier();
                    cb_push_back(cb_in_w, CT_W);
                } else if (il + 2 == R) {
                    if constexpr (CT_R > 0) {
                        cb_wait_front(cb_sync, 1);
                        cb_pop_front(cb_sync, 1);
                    }
                    cb_pop_front(cb_stage, 1);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, Ct);
        }
    }
    noc_async_write_barrier();
}
