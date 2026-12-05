// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 1 writer:
// - Streams dz tiles (cb_dz=16) sequentially to DRAM (when WRITE_DZ=1).
// - On last row of core (r == nrows - 1), streams NT*KT fp32 partial dpi tiles (cb_dpi_final=17)
//   to dpi_part[cid * ROW_TILES + t] (when DO_PI=1).
// - At end of each row i, extracts row 0 of the KT column-reduced fp32 tiles (cb_dpj_out=18) into
//   one contiguous C*4-byte fp32 ROW_MAJOR page (cb_dpj_stage=30) and writes it to dpj_rm[b*N + i] (when DO_PJ=1).
// Common runtime args: [dz_addr, dpi_part_addr, dpj_rm_addr].
// Per-core runtime args: [b, row0, nrows, cid].
#ifndef WRITE_DZ
#define WRITE_DZ 1
#endif
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_TILES = NT * KT;

    constexpr auto a0 = TensorAccessorArgs<4>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();
    constexpr auto a2 = TensorAccessorArgs<a1.next_compile_time_args_offset()>();

#if WRITE_DZ
    const auto sdz = TensorAccessor(a0, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t cb_dz = 16;
    const uint32_t dz_s = get_tile_size(cb_dz);
#endif
#if DO_PI
    const auto sdpi = TensorAccessor(a1, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_dpi_final = 17;
    const uint32_t dpi_s = get_tile_size(cb_dpi_final);
#endif
#if DO_PJ
    const auto sdpj = TensorAccessor(a2, get_common_arg_val<uint32_t>(2));
    constexpr uint32_t cb_dpj_out = 18;
    constexpr uint32_t cb_dpj_stage = 30;
    const uint32_t dpj_ts = get_tile_size(cb_dpj_out);
    cb_reserve_back(cb_dpj_stage, 1);
    const uint32_t stage_addr = get_write_ptr(cb_dpj_stage);
    volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr);
#endif

    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t cid = get_arg_val<uint32_t>(3);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t i = row0 + r;
        const uint32_t bi = b * N + i;
        const bool last_row = (r == nrows - 1);

#if WRITE_DZ || DO_PI
        const uint32_t dz_base = bi * ROW_TILES;
        const uint32_t dpi_base = cid * ROW_TILES;
        for (uint32_t t0 = 0; t0 < ROW_TILES; t0 += GRAN) {
#if WRITE_DZ
            cb_wait_front(cb_dz, GRAN);
            uint32_t rdz = get_read_ptr(cb_dz);
            for (uint32_t k = 0; k < GRAN; ++k, rdz += dz_s) {
                noc_async_write_page(dz_base + t0 + k, sdz, rdz);
            }
#endif
#if DO_PI
            if (last_row) {
                cb_wait_front(cb_dpi_final, GRAN);
                uint32_t rdpi = get_read_ptr(cb_dpi_final);
                for (uint32_t k = 0; k < GRAN; ++k, rdpi += dpi_s) {
                    noc_async_write_page(dpi_base + t0 + k, sdpi, rdpi);
                }
            }
#endif
#if WRITE_DZ
            noc_async_writes_flushed();
            cb_pop_front(cb_dz, GRAN);
#else
            if (last_row) {
                noc_async_writes_flushed();
            }
#endif
#if DO_PI
            if (last_row) {
                cb_pop_front(cb_dpi_final, GRAN);
            }
#endif
        }
#endif

#if DO_PJ
        cb_wait_front(cb_dpj_out, KT);
        const uint32_t base_dpj = get_read_ptr(cb_dpj_out);
        // Ensure previous row's staging page has flushed out of L1 before overwriting stage[].
        noc_async_writes_flushed();
        for (uint32_t ct = 0; ct < KT; ++ct) {
            // fp32 32x32 tile: face 0 row 0 at word offset 0..15, face 1 row 0 at word offset 256..271.
            volatile tt_l1_ptr uint32_t* tptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_dpj + ct * dpj_ts);
            const uint32_t out_off = ct * 32;
            for (uint32_t q = 0; q < 16; ++q) {
                stage[out_off + q] = tptr[q];
                stage[out_off + 16 + q] = tptr[256 + q];
            }
        }
        noc_async_write_page(bi, sdpj, stage_addr);
        noc_async_writes_flushed();
        cb_pop_front(cb_dpj_out, KT);
#endif
    }
    noc_async_write_barrier();
}
