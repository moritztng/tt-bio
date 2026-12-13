// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused move_back + out_norm writer + secondary L1 gatherer.
// Gathers rows [BRISC_ROWS..15] from cb_stage -> cb_in1 using non-posted NOC1-WRITE while draining
// completed LayerNorm output rows from cb_out -> DRAM on NOC1.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    if (num_units == 0) {
        return;
    }

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Ct = get_compile_time_arg_val(2);
    constexpr uint32_t BRISC_ROWS = get_compile_time_arg_val(3);
    constexpr uint32_t USE_NOC_WRITE = get_compile_time_arg_val(4);

    constexpr uint32_t R = 16;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t N = Nt * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t BNtNt = B * NtNt;
    constexpr uint32_t cb_in1 = 1, cb_out = 16, cb_stage = 24;

    constexpr auto d_args = TensorAccessorArgs<5>();
    const auto sd = TensorAccessor(d_args, dst_addr);

    const uint32_t total_rows = num_units * R;
    uint32_t out_row = 0;

    auto drain_one_row = [&]() {
        const uint32_t out_u = first_unit + (out_row >> 4u);
        const uint32_t out_il = out_row & 15u;
        const uint32_t part = (out_u >= BNtNt) ? 1u : 0u;
        const uint32_t blk = out_u - part * BNtNt;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t page = (((b * N + it * 32 + part * R + out_il) * Nt) + jt) * Ct;
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < Ct; ++t) {
            noc_async_write_page(page + t, sd, rd);
            rd += TILE_BYTES;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Ct);
        ++out_row;
    };

    for (uint32_t ui = 0; ui < num_units; ++ui) {
        while (!cb_pages_available_at_front(cb_stage, 1)) {
            if (out_row < total_rows && cb_pages_available_at_front(cb_out, Ct)) {
                drain_one_row();
            }
        }
        cb_wait_front(cb_stage, 1);
        const uint32_t stage = get_read_ptr(cb_stage);
        const uint64_t stage_noc = get_noc_addr(stage);

        for (uint32_t il = 1; il < R; il += 2) {
            while (!cb_pages_reservable_at_back(cb_in1, Ct)) {
                if (out_row < total_rows && cb_pages_available_at_front(cb_out, Ct)) {
                    drain_one_row();
                }
            }
            cb_reserve_back(cb_in1, Ct);
            uint32_t d_tile = get_write_ptr(cb_in1);
            if constexpr (USE_NOC_WRITE) {
                noc_async_write_one_packet_set_state<false>(get_noc_addr(d_tile), FACE_ROW_BYTES);
            } else {
                noc_async_read_one_packet_set_state(stage_noc, FACE_ROW_BYTES);
            }
            for (uint32_t ct = 0; ct < Ct; ++ct) {
                uint32_t s0 = stage + ct * 32 * HALF_BYTES + il * FACE_ROW_BYTES;
                uint32_t s1 = s0 + FACE_BYTES;
                uint32_t d0 = d_tile;
                uint32_t d1 = d_tile + FACE_BYTES;
                for (uint32_t cl = 0; cl < 16; ++cl) {
                    if constexpr (USE_NOC_WRITE) {
                        noc_async_write_one_packet_with_state<false>(s0, d0);
                        noc_async_write_one_packet_with_state<false>(s1, d1);
                    } else {
                        noc_async_read_one_packet_with_state(s0, d0);
                        noc_async_read_one_packet_with_state(s1, d1);
                    }
                    s0 += HALF_BYTES;
                    s1 += HALF_BYTES;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                d0 = d_tile + 2 * FACE_BYTES;
                d1 = d_tile + 3 * FACE_BYTES;
                for (uint32_t cl = 16; cl < 32; ++cl) {
                    if constexpr (USE_NOC_WRITE) {
                        noc_async_write_one_packet_with_state<false>(s0, d0);
                        noc_async_write_one_packet_with_state<false>(s1, d1);
                    } else {
                        noc_async_read_one_packet_with_state(s0, d0);
                        noc_async_read_one_packet_with_state(s1, d1);
                    }
                    s0 += HALF_BYTES;
                    s1 += HALF_BYTES;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                d_tile += TILE_BYTES;
            }
            if constexpr (USE_NOC_WRITE) {
                noc_async_write_barrier();
            } else {
                noc_async_read_barrier();
            }
            cb_push_back(cb_in1, Ct);

            while (out_row < total_rows && cb_pages_available_at_front(cb_out, Ct)) {
                drain_one_row();
            }
        }
        cb_pop_front(cb_stage, 1);
    }

    while (out_row < total_rows) {
        cb_wait_front(cb_out, Ct);
        drain_one_row();
    }
    noc_async_write_barrier();
}
