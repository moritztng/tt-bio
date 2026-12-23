// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail, weights resident: writes this core's output rows, one block of Mb x Nt tiles.
// With SPLIT = 2 the Nt columns go to two tensors of Nt / 2 columns each (the gated in-projection's
// a and b); SPLIT = 1 passes the same tensor twice. T2_RES32 (SPLIT 1): c_2 is the float32 sum, written to o0,
// and c_21 its bfloat16 copy, written to the same pages of o1.
// T2STATS (compute_ln.cpp): per row tile, compute's mean and rstd tiles (c_24, fp32, column 0) become one 256-byte page
// of the ROW_MAJOR float32 stats tensor [B, S, S/32, 64] (32 means, then 32 rstd), page = the row tile's index, the
// layout trimul_in_t1 T1STATS reads. Common runtime arg 2: its address. c_25 is the staging page.
#include "api/dataflow/dataflow_api.h"
#ifndef T2STATS
#define T2STATS 0
#endif

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Mb = get_compile_time_arg_val(1);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(2);
    constexpr uint32_t Ns = Nt / SPLIT;
    // T2_ABL bit 32 (bench only): blocks are popped without writing them.
    constexpr uint32_t ABL_W = get_compile_time_arg_val(3);
    constexpr bool NOWRITE = ABL_W & 32;
    constexpr bool NO_G_RD_W = (ABL_W & 64) || (ABL_W & 256) || (ABL_W & 1024);
    constexpr bool NO_Z_RD_W = (ABL_W & 64) || (ABL_W & 256) || (ABL_W & 2048);
    constexpr auto o0_args = TensorAccessorArgs<4>();
    constexpr auto o1_args = TensorAccessorArgs<o0_args.next_compile_time_args_offset()>();
    const auto o0 = TensorAccessor(o0_args, get_common_arg_val<uint32_t>(0));
    const auto o1 = TensorAccessor(o1_args, get_common_arg_val<uint32_t>(1));
#if T2STATS
    constexpr auto st_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
    const auto st = TensorAccessor(st_args, get_common_arg_val<uint32_t>(2));
    constexpr uint32_t cb_st = tt::CBIndex::c_24, cb_sp = tt::CBIndex::c_25;
    cb_reserve_back(cb_sp, 1);   // the writer's own staging page: never pushed
    volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sp));
#endif
#ifdef T2_GW
    static_assert(!T2STATS, "T2_GW is mutually exclusive with T2STATS");
    constexpr auto g_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(3));
#endif
    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t out_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(out_cb);
#if defined(T2_OUT_Z_ALIAS) && T2_OUT_Z_ALIAS
    static_assert(SPLIT == 1, "T2_OUT_Z_ALIAS requires SPLIT == 1");
    static_assert(!T2STATS, "T2_OUT_Z_ALIAS conflicts with T2STATS");
    volatile tt_l1_ptr uint32_t* z_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    uint32_t z_blk_idx = 0;
#endif
    // Block b's first row tile and the step between its Mb rows. T2_RETILE (= St, compute_ln.cpp): arg 0 is the
    // first unit (b, it, jt) and a unit is 32 / Mb blocks of the pair rows it * 32 + i of column tile jt, St apart.
#ifdef T2_RETILE
    constexpr uint32_t St = T2_RETILE, RS = St, BPU = 32 / Mb;
    auto first_row = [&](uint32_t b) {
        const uint32_t u = m0 + b / BPU;
        return ((u / St) * 32 + (b % BPU) * Mb) * St + u % St;   // u / St = bb * St + it
    };
#else
    constexpr uint32_t RS = 1;
    auto first_row = [&](uint32_t b) { return m0 + b * Mb; };
#endif
#ifdef T2_ZW
    // T2's z read moved off the reader (reader_ln.cpp T2_ZW): z of block b + 1 is read into c_7 (two blocks deep)
    // while compute works on block b, from o0, the tensor this writer then writes in place. Block b + 1's rows are
    // not block b's, so the read never sees a written row.
    constexpr uint32_t z_cb = tt::CBIndex::c_7;
    const uint32_t tz = get_tile_size(z_cb);
    auto read_z = [&](uint32_t m) {
        cb_reserve_back(z_cb, Mb * Nt);
        uint32_t w = get_write_ptr(z_cb);
        constexpr uint32_t MN = Mb * Nt;
        for (uint32_t t = 0; t < (NO_Z_RD_W ? 0 : MN); ++t, w += tz) {
            noc_async_read_page((m + t / Nt * RS) * Nt + t % Nt, o0, w);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
        }
    };
    if (nblocks) {
        read_z(first_row(0));
        noc_async_read_barrier();
        cb_push_back(z_cb, Mb * Nt);
    }
#endif
#ifdef T2_GW
    // T2_GW: g read moved off the reader onto the writer (parallel NOC_1 stream, read-only tensor).
    constexpr uint32_t g_cb = tt::CBIndex::c_5;
    const uint32_t tg = get_tile_size(g_cb);
    auto read_g = [&](uint32_t m) {
        cb_reserve_back(g_cb, Mb * Nt);
        uint32_t w = get_write_ptr(g_cb);
        constexpr uint32_t MG = Mb * Nt;
        for (uint32_t t = 0; t < (NO_G_RD_W ? 0 : MG); ++t, w += tg) {
            noc_async_read_page((m + t / Nt * RS) * Nt + t % Nt, g, w);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MG) noc_async_read_barrier();
#endif
        }
    };
    if (nblocks) {
        read_g(first_row(0));
        noc_async_read_barrier();
        cb_push_back(g_cb, Mb * Nt);
    }
#endif
    auto write_block = [&](uint32_t m, uint32_t b, uint32_t next_m, bool has_next) {
#if defined(T2_ZW) || defined(T2_GW)
        const bool more = has_next;
#ifdef T2_ZW
        if (more) read_z(next_m);
#endif
#ifdef T2_GW
        if (more) read_g(next_m);
#endif
#endif
        cb_wait_front(out_cb, Mb * Nt);
        uint32_t r = get_read_ptr(out_cb);
        for (uint32_t i = 0; i < Mb; ++i) {
            const uint32_t row = (m + i * RS) * Ns;
            if constexpr (NOWRITE) continue;
            for (uint32_t c = 0; c < Ns; ++c, r += tb) {
                noc_async_write_page(row + c, o0, r);
#if defined(T2_WPACE) && T2_WPACE > 0
                if constexpr (SPLIT == 1) {
                    const uint32_t n = i * Ns + c + 1;
                    if ((n % T2_WPACE) == 0 && n < Mb * Ns) noc_async_writes_flushed();
                }
#endif
            }
            if constexpr (SPLIT == 2) {
                for (uint32_t c = 0; c < Ns; ++c, r += tb) noc_async_write_page(row + c, o1, r);
            }
        }
#ifdef T2_RES32
        constexpr uint32_t copy_cb = tt::CBIndex::c_21;
        const uint32_t tc = get_tile_size(copy_cb);
        cb_wait_front(copy_cb, Mb * Nt);
        uint32_t rc = get_read_ptr(copy_cb);
        for (uint32_t t = 0; t < (NOWRITE ? 0 : Mb * Nt); ++t, rc += tc) noc_async_write_page((m + t / Nt * RS) * Nt + t % Nt, o1, rc);
#endif
#if defined(T2_ZW) || defined(T2_GW)
        if (more) {
            noc_async_read_barrier();
#ifdef T2_ZW
            cb_push_back(z_cb, Mb * Nt);
#endif
#ifdef T2_GW
            cb_push_back(g_cb, Mb * Nt);
#endif
        }
#endif
        noc_async_writes_flushed();
        cb_pop_front(out_cb, Mb * Nt);
#if defined(T2_OUT_Z_ALIAS) && T2_OUT_Z_ALIAS
        noc_semaphore_set(z_sem, ++z_blk_idx);
#endif
#if T2STATS
        for (uint32_t i = 0; i < Mb; ++i) {
            cb_wait_front(cb_st, 2);
            volatile tt_l1_ptr uint32_t* mn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_st));
            volatile tt_l1_ptr uint32_t* rs = mn + 1024;
            // column 0 of a 32 x 32 fp32 tile: rows 0..15 in face 0, rows 16..31 in face 2, 16 values a face row
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t at = (row >> 4) * 512 + (row & 15) * 16;
                page[row] = mn[at];
                page[32 + row] = rs[at];
            }
            if constexpr (!NOWRITE) {
                noc_async_write_page(m + i * RS, st, reinterpret_cast<uint32_t>(page));
                noc_async_write_barrier();
            }
            cb_pop_front(cb_st, 2);
        }
#endif
#ifdef T2_RES32
        cb_pop_front(copy_cb, Mb * Nt);
#endif
    };
#if defined(T2_RETILE) && defined(T2_RETILE_TAIL)
    const uint32_t tu = get_arg_val<uint32_t>(2);
    const uint32_t t_row0 = get_arg_val<uint32_t>(3);
    const uint32_t t_nb = get_arg_val<uint32_t>(4);
    auto tail_row = [&](uint32_t b) { return ((tu / St) * 32 + t_row0 + b * Mb) * St + tu % St; };
    for (uint32_t b = 0; b < nblocks; ++b) {
        const bool has_n = (b + 1 < nblocks) || (t_nb > 0);
        const uint32_t nm = (b + 1 < nblocks) ? first_row(b + 1) : (t_nb > 0 ? tail_row(0) : 0);
        write_block(first_row(b), b, nm, has_n);
    }
    for (uint32_t b = 0; b < t_nb; ++b) {
        const bool has_n = b + 1 < t_nb;
        write_block(tail_row(b), b, has_n ? tail_row(b + 1) : 0, has_n);
    }
#else
    for (uint32_t b = 0; b < nblocks; ++b) {
        const bool has_n = b + 1 < nblocks;
        write_block(first_row(b), b, has_n ? first_row(b + 1) : 0, has_n);
    }
#endif
    noc_async_write_barrier();
}
