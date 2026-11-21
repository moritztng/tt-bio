// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triatt_ln reader (tt_bio/triatt_ln.py). Once: this core's column group of the [K, NWF] qkvgb weight,
// columns n0 .. n0 + NW - 1 (runtime arg 4; the tail past NWF is left unread, compute's result there is
// never written), into c_0 (resident),
// gamma / beta (Kt tiles, row 0 carries the [K] vector) into c_8 / c_9, the 1/K reduce scaler into
// c_10 and an fp32 eps tile into c_11, as trimul T1. Then this core's row tiles r0 .. r0 + n - 1 of
// the raw pair x, Kt tiles each (row tile r is pages r * Kt ..), RB row tiles per barrier, into c_7.
// TR (runtime arg 2): x is z and the kernel norms z^T without writing it. A unit u = (bt, jt, half) is the 16
// row tiles b = bt*32 + half*16 + k (k < 16) of z^T at column tile jt; their rows are rows half*16 + k of the 32
// z tiles (s = jt*32 + q, bt), i.e. faces 2*half and 2*half+1 of each, one contiguous KB. Per channel tile the
// 32 half tiles land in a c_3 stage and are shuffled as pair_transpose's writer does: row k of stage tile q ->
// row q of row tile k. Writer and compute see the same rows in the same order (writer.cpp row_of).
#include "api/dataflow/dataflow_api.h"
#ifndef ABL_R
#define ABL_R 0   // bench-only (triatt_ln.ABL bit 8): skip the DRAM reads of x
#endif
#ifndef HM
#define HM 0      // triatt_ln.BIAS_HEADS: plain rows run in TR's 16-row units too (writer.cpp row_of), r0 is a unit
#endif
#ifndef WMC
#define WMC 0     // triatt_ln.WMC: column groups as raster ranges, weights multicast from each group's first core
#endif
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t NW = get_compile_time_arg_val(1);
    constexpr uint32_t RB = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);   // packed bf16 pair, 1/K
    constexpr uint32_t EPS = get_compile_time_arg_val(4);      // fp32 bits
    constexpr uint32_t NWF = get_compile_time_arg_val(5);      // weight tiles a row, all groups
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto wt = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(2));
    const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(3));
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t w_cb = tt::CBIndex::c_0;
    constexpr uint32_t x_cb = tt::CBIndex::c_7;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_8;
    constexpr uint32_t beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(x_cb);

    generate_reduce_scaler(scaler_cb, SCALER);
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
    cb_reserve_back(w_cb, Kt * NW);
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    const uint32_t n0 = get_arg_val<uint32_t>(4);
    const uint32_t nw = (NWF - n0 < NW) ? NWF - n0 : NW;
    // WMC (triatt_ln.WMC): the column group is a raster range of the grid; its first core reads the weight, gamma and
    // beta and multicasts them (common/weight_mcast.hpp send_rects, semaphores 1 and 2), the rest receive them. Arg A
    // (after the partner list) = 0 read alone, 1 send (rectangles from A + 1), 2 receive (sender x << 16 | y at A + 1).
    const uint32_t A = 8 + 2 * (get_arg_val<uint32_t>(7) - 1);
    const uint32_t role = WMC ? get_arg_val<uint32_t>(A) : 0;
    if (role == 2) {
        weight_mcast::receive_from<1, 2>(get_arg_val<uint32_t>(A + 1));
    } else {
        uint32_t w = get_write_ptr(w_cb);
        for (uint32_t k = 0; k < Kt; ++k)
            for (uint32_t j = 0; j < NW; ++j, w += tb)
                if (j < nw) noc_async_read_page(k * NWF + n0 + j, wt, w);
        w = get_write_ptr(gamma_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tb) noc_async_read_page(t, gm, w);
        w = get_write_ptr(beta_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tb) noc_async_read_page(t, bt, w);
        noc_async_read_barrier();
        if (role == 1) {
            const uint32_t addr[3] = {get_write_ptr(w_cb), get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[3] = {Kt * NW * tb, Kt * tb, Kt * tb};
            weight_mcast::send_rects<1, 2>(addr, bytes, 3, A + 1);
        }
    }
    cb_push_back(w_cb, Kt * NW);
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);

    if (get_arg_val<uint32_t>(2)) {
        constexpr uint32_t ROW = 32, FACE = 16 * ROW, HALF = 2 * FACE;
        const uint32_t MT = get_arg_val<uint32_t>(3);        // row tiles per b = column tiles of z
        const uint32_t stage = get_write_ptr(tt::CBIndex::c_3);
        auto row = [](uint32_t r) { return ((r >> 4) * 2) * FACE + (r & 15) * ROW; };
        for (uint32_t u = r0; u < r0 + nrows; ++u) {
            const uint32_t half = u & 1, jt = (u >> 1) % MT, bt = (u >> 1) / MT;
            cb_reserve_back(x_cb, 16 * Kt);
            const uint32_t dst = get_write_ptr(x_cb);
            for (uint32_t n = 0; n < Kt; ++n) {
                for (uint32_t q = 0; q < 32; ++q)
                    if constexpr (!ABL_R)
                        noc_async_read(x.get_noc_addr(((jt * 32 + q) * MT + bt) * Kt + n) + half * HALF, stage + q * HALF, HALF);
                noc_async_read_barrier();
                for (uint32_t k = 0; k < 16; ++k) {
                    const uint32_t tile = dst + (k * Kt + n) * tb;
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint32_t src = stage + q * HALF + k * ROW;
                        noc_async_read(get_noc_addr(src), tile + row(q), ROW);
                        noc_async_read(get_noc_addr(src + FACE), tile + row(q) + FACE, ROW);
                    }
                }
                noc_async_read_barrier();
            }
            cb_push_back(x_cb, 16 * Kt);
        }
        return;
    }
    // Row i is row tile r0 + (i + s) % nrows (runtime arg 5, triatt_ln.STAGGER), as writer.cpp row_of.
    const uint32_t s = get_arg_val<uint32_t>(5);
    auto read_rows = [&](uint32_t i, uint32_t n, uint32_t step) {
        cb_reserve_back(x_cb, n * Kt);
        uint32_t dst = get_write_ptr(x_cb);
        for (uint32_t k = 0; k < n; ++k) {
            uint32_t ir = i + k * step + s;
            if (ir >= nrows) ir -= nrows;
            const uint32_t MT = get_arg_val<uint32_t>(3), u = r0 + ir / 16;
            const uint32_t page = (HM ? ((u >> 1) / MT * 32 + (u & 1) * 16 + ir % 16) * MT + (u >> 1) % MT : r0 + ir) * Kt;
            for (uint32_t t = 0; t < Kt; ++t, dst += tb)
                if constexpr (!ABL_R) noc_async_read_page(page + t, x, dst);
        }
        noc_async_read_barrier();
        cb_push_back(x_cb, n * Kt);
    };
    const uint32_t lns = get_arg_val<uint32_t>(6);
    if (!lns) {
        for (uint32_t i = 0; i < nrows; i += RB) read_rows(i, (nrows - i < RB) ? (nrows - i) : RB, 1);
        return;
    }
    // LN_SHARE (runtime arg 6 = 2 + own, arg 7 = G column groups, args 8.. = the G - 1 partners' NOC x, y in group
    // order): the G cores of a row block each read and norm row G p + own of each group of G rows p, the partners
    // (same rows) the others. Compute pushes an empty page to c_6 once an own xn is in c_1; this core then bumps every
    // partner's semaphore 0, waits until all partners with a row in p have bumped it and copies their xn, in row order,
    // out of their c_1 slot (the k-th row a core norms sits in slot k % 2 of the 2 x Kt ring, at the same L1 address
    // on every core) into c_5. A partner norms into that slot again two groups later, after projecting the rows of
    // p + 1, whose xn it had only once every core had bumped for p + 1, i.e. had finished copying p. x for the next
    // group is read before the handshake, so the norm of p + 1 never waits on it. Here and not in the writer: bf16
    // outputs are bound by the writer's DRAM writes.
    const uint32_t own = lns - 2, G = get_arg_val<uint32_t>(7);
    const uint32_t bytes = Kt * get_tile_size(tt::CBIndex::c_1);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    uint32_t want = 0;
    if (own < nrows) read_rows(own, 1, G);
    for (uint32_t p = 0; G * p < nrows; ++p) {
        if (G * p + G + own < nrows) read_rows(G * p + G + own, 1, G);
        if (G * p + own < nrows) {
            cb_wait_front(tt::CBIndex::c_6, 1);
            cb_pop_front(tt::CBIndex::c_6, 1);
            for (uint32_t j = 0; j + 1 < G; ++j)
                noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(8 + 2 * j), get_arg_val<uint32_t>(9 + 2 * j),
                                               get_semaphore(0)), 1);
        }
        for (uint32_t j = 0; j + 1 < G; ++j) want += G * p + j + (j >= own) < nrows;
        noc_semaphore_wait_min(sem, want);
        for (uint32_t j = 0; j + 1 < G; ++j) {
            if (G * p + j + (j >= own) >= nrows) continue;
            const uint64_t xn_far = get_noc_addr(get_arg_val<uint32_t>(8 + 2 * j), get_arg_val<uint32_t>(9 + 2 * j),
                                                 get_read_ptr(tt::CBIndex::c_1));
            cb_reserve_back(tt::CBIndex::c_5, Kt);
            noc_async_read(xn_far + (p & 1) * bytes, get_write_ptr(tt::CBIndex::c_5), bytes);
            noc_async_read_barrier();
            cb_push_back(tt::CBIndex::c_5, Kt);
        }
    }
}
