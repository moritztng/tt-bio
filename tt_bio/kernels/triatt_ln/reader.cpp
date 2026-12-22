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
#ifndef ABL_RW
#define ABL_RW 0  // bench-only (triatt_ln.ABL bit 16): skip the DRAM reads of w/gamma/beta
#endif
#ifndef R_PACE
#define R_PACE 0  // tiles per noc_async_read_barrier in plain x reads (0 = whole burst)
#endif
#ifndef TR_B8
#define TR_B8 0   // triatt_ln.TR_B8: TR shuffle for bfloat8_b x (bit-exact: row k -> row q keeps face exps)
#endif
#ifndef HM
#define HM 0      // triatt_ln.BIAS_HEADS: plain rows run in TR's 16-row units too (writer.cpp row_of), r0 a row of them
#endif
#ifndef W_MCAST
#define W_MCAST 0 // 1: core (0,0) reads w/gamma/beta from DRAM once and multicasts to grid (g == 1, !lns)
#endif
#ifndef W_STREAM
#define W_STREAM 0 // 1: stream w in 4 head chunks (Q,K,V,G+B) across g=1 via weight_mcast
#endif
#ifndef WS_H
#define WS_H 0
#endif
#ifndef WS_WC
#define WS_WC 0
#endif
#ifndef WS_BUFS
#define WS_BUFS 1
#endif
#ifndef WS_MB
#define WS_MB 2
#endif
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#if W_MCAST
#include "../common/weight_mcast.hpp"
#endif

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
    const uint32_t tb = get_tile_size(x_cb);   // x's own tile: 1088 B when the pair is bfloat8_b
    const uint32_t wb = get_tile_size(w_cb);   // w is bf16, or bfloat8_b under triatt_ln_w8
    const uint32_t gb = get_tile_size(gamma_cb); // gamma and beta are always bf16

#if defined(LN_MMRED) && LN_MMRED
    cb_reserve_back(scaler_cb, 1);
    {
        volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(scaler_cb));
        for (uint32_t i = 0; i < 512; ++i) sc[i] = SCALER;
    }
    cb_push_back(scaler_cb, 1);
#else
    generate_reduce_scaler(scaler_cb, SCALER);
#endif
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
    const uint32_t n0 = get_arg_val<uint32_t>(4);
    const uint32_t nw = (NWF - n0 < NW) ? NWF - n0 : NW;
    const bool w_sender = !W_MCAST || get_arg_val<uint32_t>(8);
#if W_STREAM
    const uint32_t w_base_const = get_write_ptr(w_cb);
    const uint32_t max_batches = get_arg_val<uint32_t>(9);
    uint32_t ws_seq = 2;
    uint32_t ws_chunk_idx = 0;
    uint32_t ws_batches_done = 0;
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    if constexpr (!ABL_RW) {
        if (w_sender) {
            uint32_t w = get_write_ptr(gamma_cb);
            for (uint32_t t = 0; t < Kt; ++t, w += gb) noc_async_read_page(t, gm, w);
            w = get_write_ptr(beta_cb);
            for (uint32_t t = 0; t < Kt; ++t, w += gb) noc_async_read_page(t, bt, w);
            noc_async_read_barrier();
            const uint32_t addr[] = {get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * gb, Kt * gb};
            weight_mcast::send<4>(addr, bytes, 2);
        } else {
            weight_mcast::receive<4>();
        }
    }
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);
    auto stream_w_chunks = [&](bool active) {
        for (uint32_t c = 0; c < 4; ++c) {
            const uint32_t n0_c = c * WS_H;
            const uint32_t cw = (c == 3) ? WS_WC : WS_H;
            const uint32_t slot = (WS_BUFS > 1) ? (ws_chunk_idx % WS_BUFS) : 0;
            const uint32_t w_dst = w_base_const + slot * Kt * WS_WC * wb;
            ++ws_chunk_idx;
            if (active) cb_reserve_back(w_cb, Kt * WS_WC);
            if constexpr (!ABL_RW) {
                if (w_sender) {
                    for (uint32_t k = 0; k < Kt; ++k) {
                        for (uint32_t j = 0; j < cw; ++j) {
                            noc_async_read_page(k * NWF + n0_c + j, wt, w_dst + (k * cw + j) * wb);
                        }
                    }
                    noc_async_read_barrier();
                    weight_mcast::send_seq<4>(w_dst, Kt * cw * wb, ws_seq++);
                } else {
                    weight_mcast::receive_seq<4>(ws_seq++);
                }
            }
            if (active) cb_push_back(w_cb, Kt * WS_WC);
        }
        ++ws_batches_done;
    };
#else
    cb_reserve_back(w_cb, Kt * NW);
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    const uint32_t w_base = get_write_ptr(w_cb);
    if constexpr (!ABL_RW) {
        if (w_sender) {
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t j = 0; j < nw; ++j) {
                    noc_async_read_page(k * NWF + n0 + j, wt, w_base + (k * NW + j) * wb);
                }
            }
            uint32_t w = get_write_ptr(gamma_cb);
            for (uint32_t t = 0; t < Kt; ++t, w += gb) noc_async_read_page(t, gm, w);
            w = get_write_ptr(beta_cb);
            for (uint32_t t = 0; t < Kt; ++t, w += gb) noc_async_read_page(t, bt, w);
            noc_async_read_barrier();
        }
#if W_MCAST
        if (w_sender) {
            const uint32_t addr[] = {w_base, get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * NW * wb, Kt * gb, Kt * gb};
            weight_mcast::send<4>(addr, bytes, 3);
        } else {
            weight_mcast::receive<4>();
        }
#endif
    }
    cb_push_back(w_cb, Kt * NW);
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);
#endif

    if (get_arg_val<uint32_t>(2)) {
#if TR_B8
        constexpr uint32_t EFACE = 16, EHALF = 32, MROW = 16, MFACE = 256, MHALF = 512;
        const uint32_t MT = get_arg_val<uint32_t>(3);
        const uint32_t stage_e = get_write_ptr(tt::CBIndex::c_3);
        const uint32_t stage_m = stage_e + 32 * EHALF;
        const uint32_t t_end = r0 + nrows, lim = get_local_cb_interface(x_cb).fifo_limit;
        const uint32_t ring = get_local_cb_interface(x_cb).fifo_size;
        for (uint32_t t = r0; t < t_end;) {
            const uint32_t u = t >> 4, k0 = t & 15, k1 = (t_end - (t - k0) < 16) ? t_end - (t - k0) : 16, nk = k1 - k0;
            const uint32_t half = u & 1, jt = (u >> 1) % MT, bt = (u >> 1) / MT;
            cb_reserve_back(x_cb, nk * Kt);
            const uint32_t dst = get_write_ptr(x_cb);
            for (uint32_t n = 0; n < Kt; ++n) {
                for (uint32_t q = 0; q < 32; ++q) {
                    if constexpr (ABL_R) continue;
                    const uint64_t src = x.get_noc_addr(((jt * 32 + q) * MT + bt) * Kt + n);
                    noc_async_read(src + half * EHALF, stage_e + q * EHALF, EHALF);
                    noc_async_read(src + 64 + half * MHALF, stage_m + q * MHALF, MHALF);
                }
                noc_async_read_barrier();
                for (uint32_t k = k0; k < k1; ++k) {
                    uint32_t tile = dst + ((k - k0) * Kt + n) * tb;
                    if (tile >= lim) tile -= ring;
                    auto* de = reinterpret_cast<uint8_t*>(tile);
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint32_t fq = (q >> 4) * 2, rq = q & 15;
                        const auto* se = reinterpret_cast<const uint8_t*>(stage_e + q * EHALF);
                        de[fq * EFACE + rq] = se[k];
                        de[(fq + 1) * EFACE + rq] = se[EFACE + k];
                        const auto* s0 = reinterpret_cast<const uint32_t*>(stage_m + q * MHALF + k * MROW);
                        const auto* s1 = reinterpret_cast<const uint32_t*>(stage_m + q * MHALF + MFACE + k * MROW);
                        auto* d0 = reinterpret_cast<uint32_t*>(tile + 64 + fq * MFACE + rq * MROW);
                        auto* d1 = reinterpret_cast<uint32_t*>(tile + 64 + (fq + 1) * MFACE + rq * MROW);
                        d0[0] = s0[0]; d0[1] = s0[1]; d0[2] = s0[2]; d0[3] = s0[3];
                        d1[0] = s1[0]; d1[1] = s1[1]; d1[2] = s1[2]; d1[3] = s1[3];
                    }
                }
            }
            for (uint32_t k = 0; k < nk; ++k) cb_push_back(x_cb, Kt);
#if W_STREAM
            for (uint32_t ub = 0; ub < nk; ub += WS_MB) stream_w_chunks(true);
#endif
            t += nk;
        }
#if W_STREAM
        while (ws_batches_done < max_batches) stream_w_chunks(false);
#endif
        return;
#else
        constexpr uint32_t ROW = 32, FACE = 16 * ROW, HALF = 2 * FACE;
        const uint32_t MT = get_arg_val<uint32_t>(3);        // row tiles per b = column tiles of z
        const uint32_t stage = get_write_ptr(tt::CBIndex::c_3);
        auto row = [](uint32_t r) { return ((r >> 4) * 2) * FACE + (r & 15) * ROW; };
        // Rows t = r0 .. r0 + nrows - 1 (16 a unit, row k = t % 16 of unit u = t / 16; triatt_ln.SPLIT): a core's
        // range may start and end inside a unit, in whole 2-row (64 B) pieces, so it reads rows k0 .. k1 - 1 of each
        // half tile. A segment's rows land at ring offsets past the reservation, wrapped by hand, and go out one row
        // (Kt pages) a push, so every push lands on or before the ring's end as cb_push_back requires.
        const uint32_t t_end = r0 + nrows, lim = get_local_cb_interface(x_cb).fifo_limit;
        const uint32_t ring = get_local_cb_interface(x_cb).fifo_size;
        for (uint32_t t = r0; t < t_end;) {
            const uint32_t u = t >> 4, k0 = t & 15, k1 = (t_end - (t - k0) < 16) ? t_end - (t - k0) : 16, nk = k1 - k0;
            const uint32_t half = u & 1, jt = (u >> 1) % MT, bt = (u >> 1) / MT;
            cb_reserve_back(x_cb, nk * Kt);
            const uint32_t dst = get_write_ptr(x_cb);
            for (uint32_t n = 0; n < Kt; ++n) {
                for (uint32_t q = 0; q < 32; ++q) {
                    if constexpr (ABL_R) continue;
                    const uint64_t src = x.get_noc_addr(((jt * 32 + q) * MT + bt) * Kt + n) + half * HALF + k0 * ROW;
                    if (nk == 16) {
                        noc_async_read(src, stage + q * HALF, HALF);
                    } else {
                        noc_async_read(src, stage + q * HALF + k0 * ROW, nk * ROW);
                        noc_async_read(src + FACE, stage + q * HALF + FACE + k0 * ROW, nk * ROW);
                    }
                }
                noc_async_read_barrier();
                for (uint32_t k = k0; k < k1; ++k) {
                    uint32_t tile = dst + ((k - k0) * Kt + n) * tb;
                    if (tile >= lim) tile -= ring;
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint32_t src = stage + q * HALF + k * ROW;
                        noc_async_read(get_noc_addr(src), tile + row(q), ROW);
                        noc_async_read(get_noc_addr(src + FACE), tile + row(q) + FACE, ROW);
                    }
                }
                noc_async_read_barrier();
            }
            for (uint32_t k = 0; k < nk; ++k) cb_push_back(x_cb, Kt);
#if W_STREAM
            for (uint32_t ub = 0; ub < nk; ub += WS_MB) stream_w_chunks(true);
#endif
            t += nk;
        }
#if W_STREAM
        while (ws_batches_done < max_batches) stream_w_chunks(false);
#endif
        return;
#endif
    }
    // Row i is row tile r0 + (i + s) % nrows (runtime arg 5, triatt_ln.STAGGER), as writer.cpp row_of.
    const uint32_t s = get_arg_val<uint32_t>(5);
    auto read_rows = [&](uint32_t i, uint32_t n, uint32_t step) {
        cb_reserve_back(x_cb, n * Kt);
        uint32_t dst_row = get_write_ptr(x_cb);
        uint32_t r_inflight = 0;
        for (uint32_t k = 0; k < n; ++k, dst_row += Kt * tb) {
            uint32_t ir = i + k * step + s;
            if (ir >= nrows) ir -= nrows;
            const uint32_t MT = get_arg_val<uint32_t>(3), t_idx = r0 + ir, u = t_idx >> 4;
            const uint32_t page = (HM ? ((u >> 1) / MT * 32 + (u & 1) * 16 + (t_idx & 15)) * MT + (u >> 1) % MT : r0 + ir) * Kt;
            for (uint32_t t = 0; t < Kt; ++t) {
                if constexpr (!ABL_R) {
                    noc_async_read_page(page + t, x, dst_row + t * tb);
                    if constexpr (R_PACE > 0) {
                        if (++r_inflight == R_PACE) { noc_async_read_barrier(); r_inflight = 0; }
                    }
                }
            }
        }
        if constexpr (R_PACE > 0) {
            if (r_inflight) noc_async_read_barrier();
        } else {
            noc_async_read_barrier();
        }
        cb_push_back(x_cb, n * Kt);
    };
    const uint32_t lns = get_arg_val<uint32_t>(6);
    if (!lns) {
#if W_STREAM
        for (uint32_t bi = 0; bi < max_batches; ++bi) {
            const uint32_t i = bi * WS_MB;
            if (i < nrows) read_rows(i, (nrows - i < WS_MB) ? (nrows - i) : WS_MB, 1);
            stream_w_chunks(i < nrows);
        }
#else
        for (uint32_t i = 0; i < nrows; i += RB) read_rows(i, (nrows - i < RB) ? (nrows - i) : RB, 1);
#endif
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
