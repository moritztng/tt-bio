// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triangle attention tail of the STARTING block with a residual, writing the sum twice: into z in place, as
// writer.cpp does, and transposed into a fresh zt (zt[s, b] = z[b, s]), so the ending block that follows reads
// zt instead of running its own pair_transpose. Compute is the plain residual tail (TRANS 0); only the unit
// order changes: the reader walks a unit (bg, st) as its R row tiles (bg*R + r, st), r = 0..R-1 (reader.cpp
// TRANS = R). This kernel reads z row tile (b, st) for each of them (c_3), keeps the R sums compute returns in
// c_16 ([r][n], R*Nt pages), writes them back to z, then per channel tile n gathers row q of staged tile (r, n)
// into row r0 + r of tile q of c_18 (writer_t.cpp's shuffle, two 32 B face rows per move) and writes rows
// r0 .. r0+R-1 of the 32 zt tiles the block lands on (zt page (s*Bt + bt)*Nt + n, s = st*32 + q). Each zt row
// belongs to one unit, so units that share a tile (R < 32) never write each other's rows. A copy: the values
// written are compute's, bit for bit.
#include "api/dataflow/dataflow_api.h"
#ifndef TAIL_ABL
#define TAIL_ABL 0   // bench-only stage skips (triatt_qkv.TAIL_ABL), 0 in production
#endif
#ifndef ZTPIPE
#define ZTPIPE 0   // stream z writes during compute + consume reader-shuffled c_18 (ring depth ZTPIPE)
#endif
#ifndef TAIL_NBANK
#define TAIL_NBANK 0   // stagger channel tile n by core index (n = (ni + n0) % Nt)
#endif

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t Bt = get_compile_time_arg_val(2);
    constexpr uint32_t R = get_compile_time_arg_val(3);
    constexpr auto z_args = TensorAccessorArgs<4>();
    constexpr auto t_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto z = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto zt = TensorAccessor(t_args, get_common_arg_val<uint32_t>(1));
    const uint32_t u0 = get_arg_val<uint32_t>(0) / R;
    const uint32_t nunits = get_arg_val<uint32_t>(1) / R;
    const uint32_t n0 = TAIL_NBANK ? get_arg_val<uint32_t>(2) : 0;

    constexpr uint32_t z_cb = tt::CBIndex::c_3, stage_cb = tt::CBIndex::c_16, t_cb = tt::CBIndex::c_18;
    constexpr uint32_t ROW = 16 * 2, FACE = 16 * ROW;
    constexpr uint32_t SEG = R == 32 ? 0 : R * ROW;   // rows r0 .. r0+R-1: whole tile, else one run per face pair
    const uint32_t tb = get_tile_size(stage_cb);

    if constexpr (ZTPIPE) {
        const uint32_t stage = get_read_ptr(stage_cb);   // fixed base of the 1-block stage_cb (popped by reader)
        for (uint32_t u = u0; u < u0 + nunits; ++u) {
            const uint32_t bg = u / St, st = u % St, bt = bg * R / 32, r0 = bg * R % 32;
            const uint32_t off = (r0 >> 4) * 2 * FACE + (r0 & 15) * ROW;
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t row = ((bg * R + r) * St + st) * Nt;
                cb_reserve_back(z_cb, Nt);
                uint32_t zp = get_write_ptr(z_cb);
                for (uint32_t n = 0; n < Nt && !(TAIL_ABL & 32); ++n, zp += tb) noc_async_read_page(row + n, z, zp);
                noc_async_read_barrier();
                cb_push_back(z_cb, Nt);
                if (r >= 1) {   // stream previous row's z write while compute runs the current row
                    cb_wait_front(stage_cb, r * Nt);
                    const uint32_t wrow = ((bg * R + r - 1) * St + st) * Nt;
                    uint32_t sp = stage + (r - 1) * Nt * tb;
                    for (uint32_t n = 0; n < Nt && !(TAIL_ABL & 4); ++n, sp += tb) noc_async_write_page(wrow + n, z, sp);
                }
            }
            cb_wait_front(stage_cb, R * Nt);
            {
                const uint32_t wrow = ((bg * R + R - 1) * St + st) * Nt;
                uint32_t sp = stage + (R - 1) * Nt * tb;
                for (uint32_t n = 0; n < Nt && !(TAIL_ABL & 4); ++n, sp += tb) noc_async_write_page(wrow + n, z, sp);
            }
            noc_async_writes_flushed();   // all z writes out of stage_cb before reader can pop stage_cb on ni == Nt - 1
            for (uint32_t ni = 0; ni < Nt; ++ni) {
                const uint32_t n = TAIL_NBANK ? (ni + n0) % Nt : ni;
                cb_wait_front(t_cb, 32);
                uint32_t l1 = get_read_ptr(t_cb);
                for (uint32_t q = 0; q < 32 && !(TAIL_ABL & 4); ++q, l1 += tb) {
                    const uint64_t far = zt.get_noc_addr(((st * 32 + q) * Bt + bt) * Nt + n);
                    if constexpr (SEG == 0) {
                        noc_async_write(l1, far, 4 * FACE);
                    } else {
                        for (uint32_t f = 0; f < 2; ++f) noc_async_write(l1 + off + f * FACE, far + off + f * FACE, SEG);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(t_cb, 32);
            }
        }
        noc_async_write_barrier();
        return;
    }

    for (uint32_t u = u0; u < u0 + nunits; ++u) {
        const uint32_t bg = u / St, st = u % St, bt = bg * R / 32, r0 = bg * R % 32;
        const uint32_t off = (r0 >> 4) * 2 * FACE + (r0 & 15) * ROW;
        for (uint32_t r = 0; r < R; ++r) {   // the residual rows, one unit of compute each
            const uint32_t row = ((bg * R + r) * St + st) * Nt;
            cb_reserve_back(z_cb, Nt);
            uint32_t zp = get_write_ptr(z_cb);
            for (uint32_t n = 0; n < Nt && !(TAIL_ABL & 32); ++n, zp += tb) noc_async_read_page(row + n, z, zp);
            noc_async_read_barrier();
            cb_push_back(z_cb, Nt);
        }
        cb_wait_front(stage_cb, R * Nt);
        const uint32_t stage = get_read_ptr(stage_cb);
        uint32_t sp = stage;
        for (uint32_t r = 0; r < R; ++r) {
            const uint32_t row = ((bg * R + r) * St + st) * Nt;
            for (uint32_t n = 0; n < Nt && !(TAIL_ABL & 4); ++n, sp += tb) noc_async_write_page(row + n, z, sp);
        }
        for (uint32_t ni = 0; ni < Nt; ++ni) {
            const uint32_t n = TAIL_NBANK ? (ni + n0) % Nt : ni;
            cb_reserve_back(t_cb, 32);
            const uint32_t slot = get_write_ptr(t_cb);
            for (uint32_t r = 0; r < R && !(TAIL_ABL & 64); ++r) {
                const uint32_t src_tile = stage + (r * Nt + n) * tb, rr = r0 + r;
                const uint32_t dst_row = ((rr >> 4) * 2) * FACE + (rr & 15) * ROW;
                for (uint32_t q = 0; q < 32; ++q) {
                    const uint32_t src = src_tile + ((q >> 4) * 2) * FACE + (q & 15) * ROW;
                    const uint32_t dst = slot + q * tb + dst_row;
                    noc_async_read(get_noc_addr(src), dst, ROW);
                    noc_async_read(get_noc_addr(src + FACE), dst + FACE, ROW);
                }
            }
            noc_async_read_barrier();
            uint32_t l1 = slot;
            for (uint32_t q = 0; q < 32 && !(TAIL_ABL & 4); ++q, l1 += tb) {
                const uint64_t far = zt.get_noc_addr(((st * 32 + q) * Bt + bt) * Nt + n);
                if constexpr (SEG == 0) {
                    noc_async_write(l1, far, 4 * FACE);
                } else {
                    for (uint32_t f = 0; f < 2; ++f) noc_async_write(l1 + off + f * FACE, far + off + f * FACE, SEG);
                }
            }
            noc_async_writes_flushed();   // c_18 is refilled for the next n
        }
        noc_async_writes_flushed();
        cb_pop_front(stage_cb, R * Nt);
    }
    noc_async_write_barrier();
}
