// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_fused writer (tt_bio/opm_fused.py):
//   Copies c = 0..15 of the in-L1 opm_relayout on NOC 1 in parallel with Reader (c = 16..31 on NOC 0),
//   and streams cb_out (KT tiles per unit) to z_out in DRAM.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t JT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t jt0 = get_arg_val<uint32_t>(0);
    const uint32_t njt = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t nu = get_arg_val<uint32_t>(3);
    const uint32_t rot = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_O = tt::CBIndex::c_24;
    constexpr uint32_t cb_Y = tt::CBIndex::c_25;
    constexpr uint32_t cb_sync = tt::CBIndex::c_26;
    constexpr uint32_t cb_done = tt::CBIndex::c_27;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t TILES = 32;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t ROW_BYTES = 32;
    constexpr uint32_t FACE_H = 16;

    if (nu == 0 || njt == 0) {
        return;
    }

    const auto oz = TensorAccessor(out_args, out_addr);

    auto write_unit = [&](uint32_t k) {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        const uint32_t i = u / njt;
        const uint32_t jt = jt0 + (u % njt);
        const uint32_t page_base = (i * JT + jt) * KT;
        cb_wait_front(cb_out, KT);
        uint32_t src = get_read_ptr(cb_out);
        for (uint32_t kt = 0; kt < KT; ++kt, src += TILE_BYTES) {
            noc_async_write_page(page_base + kt, oz, src);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    };

    for (uint32_t k = 0; k < nu; ++k) {
        cb_wait_front(cb_O, TILES);
        const uint32_t base = get_read_ptr(cb_O);
        cb_reserve_back(cb_Y, TILES);
        const uint32_t out = get_write_ptr(cb_Y);

        // Wake Reader to copy c = 16..31 on NOC 0 in parallel.
        cb_reserve_back(cb_sync, 1);
        volatile tt_l1_ptr uint32_t* msg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sync));
        msg[0] = base;
        msg[1] = out;
        cb_push_back(cb_sync, 1);

        // Copy c = 0..15 on NOC 1.
        noc_async_read_one_packet_set_state(get_noc_addr(base), ROW_BYTES);
        for (uint32_t c = 0; c < 16; ++c) {
            uint32_t s0 = base + c * ROW_BYTES;
            uint32_t s1 = s0 + FACE_BYTES;
            const uint32_t t = out + c * TILE_BYTES;
            uint32_t d0 = t;
            uint32_t d1 = t + FACE_BYTES;
            for (uint32_t jl = 0; jl < FACE_H; ++jl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BYTES; s1 += TILE_BYTES; d0 += ROW_BYTES; d1 += ROW_BYTES;
            }
            d0 = t + 2 * FACE_BYTES;
            d1 = t + 3 * FACE_BYTES;
            for (uint32_t jl = FACE_H; jl < TILES; ++jl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TILE_BYTES; s1 += TILE_BYTES; d0 += ROW_BYTES; d1 += ROW_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_wait_front(cb_done, 1);
        cb_pop_front(cb_done, 1);

        cb_push_back(cb_Y, TILES);
        cb_pop_front(cb_O, TILES);

        if (k > 0) {
            write_unit(k - 1);
        }
    }
    write_unit(nu - 1);
    noc_async_write_barrier();
}
