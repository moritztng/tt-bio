// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 1 writer:
// - Streams bank-staggered dz tiles (cb_dz=16) to canonical DRAM pages (when WRITE_DZ=1).
// - On last row of core (r == nrows - 1), streams NT*KT fp32 partial dpi tiles (cb_dpi_final=17)
//   to canonical dpi_part[cid * ROW_TILES + jt*KT + ct] (when DO_PI=1).
// - At end of each row i, extracts row 0 of the KT column-reduced fp32 tiles (cb_dpj_out=18,
//   stored in ct_shift-rotated order) into canonical C*4-byte fp32 ROW_MAJOR stage buffer
//   (cb_dpj_stage=30) and writes dpj_rm[b*N + i] (when DO_PJ=1).
// Common runtime args: [dz_addr, dpi_part_addr, dpj_rm_addr].
// Per-core runtime args: [b, row0, nrows, cid, jt_shift, ct_shift].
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
    uint32_t* stage = reinterpret_cast<uint32_t*>(stage_addr);
#endif

    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t row0 = get_arg_val<uint32_t>(1);
    const uint32_t nrows = get_arg_val<uint32_t>(2);
    const uint32_t cid = get_arg_val<uint32_t>(3);
    const uint32_t jt_shift = get_arg_val<uint32_t>(4);
    const uint32_t ct_shift = get_arg_val<uint32_t>(5);

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t i = row0 + r;
        const uint32_t bi = b * N + i;
        const bool last_row = (r == nrows - 1);

#if WRITE_DZ || DO_PI
        const uint32_t dz_base = bi * ROW_TILES;
        const uint32_t dpi_base = cid * ROW_TILES;
        uint32_t jt = jt_shift;
        for (uint32_t jt_step = 0; jt_step < NT; ++jt_step) {
            const uint32_t jt_off = jt * KT;
            uint32_t ct = ct_shift;
            for (uint32_t ct0 = 0; ct0 < KT; ct0 += GRAN) {
#if WRITE_DZ
                cb_wait_front(cb_dz, GRAN);
                uint32_t rdz = get_read_ptr(cb_dz);
#endif
#if DO_PI
                uint32_t rdpi = 0;
                if (last_row) {
                    cb_wait_front(cb_dpi_final, GRAN);
                    rdpi = get_read_ptr(cb_dpi_final);
                }
#endif
                for (uint32_t k = 0; k < GRAN; ++k) {
                    const uint32_t t = jt_off + ct;
#if WRITE_DZ
                    noc_async_write_page(dz_base + t, sdz, rdz);
                    rdz += dz_s;
#endif
#if DO_PI
                    if (last_row) {
                        noc_async_write_page(dpi_base + t, sdpi, rdpi);
                        rdpi += dpi_s;
                    }
#endif
                    if (++ct == KT) {
                        ct = 0;
                    }
                }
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
            if (++jt == NT) {
                jt = 0;
            }
        }
#endif

#if DO_PJ
        cb_wait_front(cb_dpj_out, KT);
        const uint32_t base_dpj = get_read_ptr(cb_dpj_out);
        noc_async_writes_flushed();
        uint32_t ct = ct_shift;
        for (uint32_t ct_step = 0; ct_step < KT; ++ct_step) {
            // fp32 32x32 tile: face 0 row 0 at word offset 0..15, face 1 row 0 at word offset 256..271.
            const uint32_t* tptr = reinterpret_cast<const uint32_t*>(base_dpj + ct_step * dpj_ts);
            uint32_t* out_p = stage + ct * 32;
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                out_p[q] = tptr[q];
                out_p[16 + q] = tptr[256 + q];
            }
            if (++ct == KT) {
                ct = 0;
            }
        }
        asm volatile("" ::: "memory");
        noc_async_write_page(bi, sdpj, stage_addr);
        noc_async_writes_flushed();
        cb_pop_front(cb_dpj_out, KT);
#endif
    }
    noc_async_write_barrier();
}
