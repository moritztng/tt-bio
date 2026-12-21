// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul input side T1 writer, in the order compute produces: per unit (b, xt, yt) first the 32 row
// tiles of g_out (NTG tiles each, z's own [.., S, S, N] layout, one page write per tile), then
// gin_moved's writer as is: per channel tile q of [a | b], 32 tiles in il order, gathered face row by
// face row into the [B, C, S, S] tiles of a (q < CT) and b. One launch writes the channel group reader.cpp
// names; with IL < 32 a unit holds rows h * IL .. of an x tile: IL = 16 writes that half's two faces (1 KB),
// IL = 8 the unit's 8 rows of two faces (two 256 B writes).
// ABL (bench-only define, trimul_tail.T1_ABL; 0 in every model path): bits that skip one stage's
// work while keeping its circular-buffer traffic, to time each stage by difference (perf/spd_trimul/in_t1.py --abl).
//   1 layer_norm, 2 g_out matmul, 4 [a | b] matmuls, 8 gate multiply, 16 z reads, 32 writer gather, 64 writer writes,
//   16384 / 32768 the gather's write-pattern probes (gather.hpp: a / b written as 512 B or whole tiles a pair, wrong bytes).
// T1B8 (lever trimul_t1b8): a and b leave compute as bfp8 tiles. bfp8 keeps one exponent per 16-value face row,
// the unit this gather moves, so the re-tiling is lossless: 16 mantissa bytes per face row by NOC as before, and
// the face row's exponent byte by a core store (the NOC cannot move a single unaligned byte). At IL 8 the items
// come in face-pair pairs (unit.hpp) and the second writes both items' exponents (gather.hpp).
// T1SPLIT (trimul_tail.T1_SPLIT): compute sends the launch's even channel tiles to reader.cpp (c_21), which gathers
// and writes them; this writer takes the odd ones and g_out. The gather is gather.hpp on both cores.
#ifndef ABL
#define ABL 0
#endif
#ifndef T1B8
#define T1B8 0
#endif
#ifndef T1B8_B
#define T1B8_B 0
#endif
// T1XOUT (trimul_tail.T1_LN1): this launch also stores xn, which compute sends first in each unit, row tile
// by row tile in z's own layout, for the later channel-group launches to read instead of renormalising z.
#ifndef T1XOUT
#define T1XOUT 0
#endif
#ifndef T1SPLIT
#define T1SPLIT 0
#endif
// T1GMASK (trimul_tail.t1_fgate with a mask): the gather folds the 0/1 pair mask into `a` (gather.hpp GM) from the
// unit's mask tile, read into c_28.
#ifndef T1GMASK
#define T1GMASK 0
#endif
#ifndef T1WSTREAM
#define T1WSTREAM 0
#endif
#ifndef T1_WPAIR
#define T1_WPAIR 0
#endif
#ifndef T1_PAIR4
#define T1_PAIR4 0
#endif
#ifndef T1_GOUT_FL
#define T1_GOUT_FL 0
#endif
#ifndef T1OR
#define T1OR 0
#endif
#ifndef T1OR_WR_MODE
#define T1OR_WR_MODE 2
#endif
#ifndef T1OR_ZO_OP
#define T1OR_ZO_OP 0
#endif
static_assert(!(T1OR && T1_GOUT_FL >= 4), "T1OR reuses go_cb for z_out row writes");
static_assert(!(T1OR && T1XOUT), "T1OR and T1XOUT are mutually exclusive");
static_assert(!(T1OR && T1WSTREAM), "T1OR and T1WSTREAM are mutually exclusive");
#include "api/dataflow/dataflow_api.h"
#include "gather.hpp"
#include "unit.hpp"

void kernel_main() {
#ifdef T1PROF
    t1_prof::begin();
#endif
    constexpr uint32_t CT2 = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);    // output tiles gathered per read barrier
    constexpr uint32_t NG = get_compile_time_arg_val(3);    // g_out channel tiles of this launch, 0: none
    constexpr uint32_t Q0 = get_compile_time_arg_val(4);
    constexpr uint32_t QN = get_compile_time_arg_val(5);
    constexpr uint32_t N0 = get_compile_time_arg_val(6);
    constexpr uint32_t NTGT = get_compile_time_arg_val(7);  // g_out channel tiles in all
    constexpr uint32_t IL = get_compile_time_arg_val(8);    // row tiles per unit, 32, 16 or 8
    constexpr uint32_t H = 32 / IL;
    constexpr auto a_args = TensorAccessorArgs<9>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    const auto oa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto ob = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
    const auto og = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
#if T1XOUT
    constexpr uint32_t Kt = get_compile_time_arg_val(g_args.next_compile_time_args_offset());
    constexpr auto xn_args = TensorAccessorArgs<g_args.next_compile_time_args_offset() + 1>();
    const auto oxn = TensorAccessor(xn_args, get_common_arg_val<uint32_t>(3));
    constexpr uint32_t xo_cb = tt::CBIndex::c_20;
#endif
#if T1GMASK
    static_assert(!T1XOUT, "T1GMASK: one channel group");
    constexpr auto m_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto mk = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
    const uint32_t mscratch = get_write_ptr(tt::CBIndex::c_28);
#endif
#if T1OR
#if T1GMASK
    constexpr uint32_t T1OR_WR_OFF = m_args.next_compile_time_args_offset();
    constexpr uint32_t T1OR_ZO_CA = 4;
#else
    constexpr uint32_t T1OR_WR_OFF = g_args.next_compile_time_args_offset();
    constexpr uint32_t T1OR_ZO_CA = 3;
#endif
    constexpr uint32_t Kt_or = get_compile_time_arg_val(T1OR_WR_OFF);
    constexpr auto zo_args = TensorAccessorArgs<T1OR_WR_OFF + 1>();
    const auto ozo = TensorAccessor(zo_args, get_common_arg_val<uint32_t>(T1OR_ZO_CA));
#else
    constexpr uint32_t Kt_or = 0;
#endif
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
#ifdef T1_USTRIDE
    constexpr uint32_t USTRIDE = T1_USTRIDE;
#else
    constexpr uint32_t USTRIDE = 1;
#endif
#ifdef T1_Q_ORDER
    constexpr uint32_t QORD = T1_Q_ORDER;
#else
    constexpr uint32_t QORD = 0;
#endif
    auto map_q = [](uint32_t qi) -> uint32_t {
        if constexpr (QORD == 1 && QN % 2 == 0) {
            return (qi >> 1) + (qi & 1u) * (QN / 2);
        } else if constexpr (QORD == 2 && QN % 4 == 0) {
            const uint32_t blk = qi >> 2;
            const uint32_t rem = qi & 3u;
            return (rem < 2 ? 0 : QN / 2) + blk * 2 + (rem & 1u);
        } else if constexpr (QORD == 4 && QN % 4 == 0) {
            const uint32_t blk = qi >> 2;
            const uint32_t rem = qi & 3u;
            return (rem < 2 ? QN / 2 : 0) + blk * 2 + (rem & 1u);
        } else {
            return qi;
        }
    };

    constexpr uint32_t out_cb = tt::CBIndex::c_2;
    constexpr uint32_t go_cb = tt::CBIndex::c_19;
    constexpr uint32_t stage_cb = tt::CBIndex::c_24;
    constexpr uint32_t SS = St * St;
    constexpr uint32_t S = St * 32;
    constexpr uint32_t TB = t1_gather::TB;
    constexpr bool WR_GM = T1GMASK && !(T1SPLIT && QORD == 1);
    constexpr bool WR_B8 = T1B8 || T1B8_B;
    t1_gather::Gather<NB, IL, ABL, WR_B8, WR_GM, T1_WPAIR, (QN + T1SPLIT) / (1 + T1SPLIT)> gather;
    gather.init(stage_cb, tt::CBIndex::c_26);
    [[maybe_unused]] uint32_t last_mk_page = ~0u;
    [[maybe_unused]] const uint32_t go_base = (NG || T1OR) ? get_read_ptr(go_cb) : 0u;
    [[maybe_unused]] uint32_t go_slot = 0u;
    [[maybe_unused]] uint32_t go_inflight_tr = 0u;
    [[maybe_unused]] uint32_t go_next_tr = 2u;

    for (uint32_t ui = 0; ui < nunits; ++ui) {
        const uint32_t u = u0 + ui * USTRIDE;
        const auto [b, xt, h, yt] = t1_unit::decode<St, H, WR_B8 && IL == 8, T1_PAIR4>(u);
        const uint32_t cube = xt * St + yt;
        T1P_INC(UNITS);
#if T1XOUT
        {
            uint32_t page = ((b * S + xt * 32 + h * IL) * St + yt) * Kt;   // z's row tile pages
            for (uint32_t il = 0; il < IL; ++il, page += St * Kt) {
                cb_wait_front(xo_cb, Kt);
                uint32_t r = get_read_ptr(xo_cb);
                for (uint32_t dt = 0; dt < Kt; ++dt, r += TB) noc_async_write_page(page + dt, oxn, r);
                noc_async_writes_flushed();
                cb_pop_front(xo_cb, Kt);
            }
        }
#endif
#if T1OR
        {
            uint32_t zpg = ((b * S + xt * 32 + h * IL) * St + yt) * Kt_or;
            const uint32_t tzo = get_tile_size(go_cb);
            if constexpr (T1OR_WR_MODE >= 1) {
                for (uint32_t il = 0; il < IL; ++il, zpg += St * Kt_or) {
                    const uint32_t tr = go_next_tr;
                    go_next_tr ^= 1u;
                    const bool have_prev = (go_inflight_tr != 0u);
                    T1P_T(tw);
                    cb_wait_front(go_cb, have_prev ? 2 * Kt_or : Kt_or);
                    T1P_ADD(GOUT_WAIT, tw);
                    T1P_T(tgw);
                    const uint32_t r_slot = go_slot ^ (have_prev ? 1u : 0u);
                    uint32_t r = go_base + r_slot * Kt_or * tzo;
                    noc_async_write_set_trid(tr);
                    for (uint32_t dt = 0; dt < Kt_or; ++dt, r += tzo) {
                        if constexpr (!(ABL & 64)) {
                            if constexpr (T1OR_ZO_OP)
                                noc_async_write_one_packet_with_trid(r, ozo.get_noc_addr(zpg + dt), tzo, tr);
                            else
                                noc_async_write_page(zpg + dt, ozo, r);
                        }
                    }
                    if (have_prev) {
                        noc_async_write_flushed_with_trid(go_inflight_tr);
                        cb_pop_front(go_cb, Kt_or);
                        go_slot ^= 1u;
                    }
                    go_inflight_tr = tr;
                    T1P_ADD(GOUT_WR, tgw);
                }
                if constexpr (T1OR_WR_MODE == 1 || !(NG == Kt_or)) {
                    T1P_T(tgw_end);
                    noc_async_write_flushed_with_trid(go_inflight_tr);
                    cb_pop_front(go_cb, Kt_or);
                    go_slot ^= 1u;
                    go_inflight_tr = 0u;
                    noc_async_write_set_trid(0);
                    T1P_ADD(GOUT_WR, tgw_end);
                }
            } else {
                for (uint32_t il = 0; il < IL; ++il, zpg += St * Kt_or) {
                    cb_wait_front(go_cb, Kt_or);
                    uint32_t r = get_read_ptr(go_cb);
                    for (uint32_t dt = 0; dt < Kt_or; ++dt, r += tzo) {
                        if constexpr (!(ABL & 64))
                            noc_async_write_page(zpg + dt, ozo, r);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(go_cb, Kt_or);
                }
            }
        }
#endif
        if constexpr (NG) {
            // trimul_tail.t1_g_page: row tile (b, xt*32 + il, yt), channel tile n.
            const uint32_t page0 = ((b * S + xt * 32 + h * IL) * St + yt) * NTGT + N0;
            const uint32_t tg = get_tile_size(go_cb);    // bf16, or bfp8 under trimul_t1g8
#if T1WSTREAM
            constexpr uint32_t GSBW = NG % 4 == 0 ? 4 : (NG % 2 == 0 ? 2 : 1);
            constexpr bool WS_DBL = ((T1_GOUT_FL == 1) || (T1_GOUT_FL == 3)) && (IL % 2 == 0);
            constexpr bool WS_TRID = (T1_GOUT_FL == 2) || (T1_GOUT_FL == 3);
            for (uint32_t n0 = 0; n0 < NG; n0 += GSBW) {
                uint32_t page = page0 + n0;
                if constexpr (WS_DBL) {
                    for (uint32_t il = 0; il < IL; il += 2, page += 2 * St * NTGT) {
                        cb_wait_front(go_cb, GSBW);
                        uint32_t r0 = get_read_ptr(go_cb);
                        for (uint32_t n = 0; n < GSBW; ++n, r0 += tg) {
                            if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                                if constexpr (WS_TRID)
                                    noc_async_write_one_packet_with_trid(r0, og.get_noc_addr(page + n), tg, 2);
                                else
                                    noc_async_write_page(page + n, og, r0);
                            }
                        }
                        cb_wait_front(go_cb, 2 * GSBW);
                        uint32_t r1 = get_read_ptr(go_cb) + GSBW * tg;
                        const uint32_t p1 = page + St * NTGT;
                        for (uint32_t n = 0; n < GSBW; ++n, r1 += tg) {
                            if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                                if constexpr (WS_TRID)
                                    noc_async_write_one_packet_with_trid(r1, og.get_noc_addr(p1 + n), tg, 2);
                                else
                                    noc_async_write_page(p1 + n, og, r1);
                            }
                        }
                        if constexpr (WS_TRID) noc_async_write_flushed_with_trid(2);
                        else noc_async_writes_flushed();
                        cb_pop_front(go_cb, 2 * GSBW);
                    }
                } else {
                    for (uint32_t il = 0; il < IL; ++il, page += St * NTGT) {
                        cb_wait_front(go_cb, GSBW);
                        uint32_t r = get_read_ptr(go_cb);
                        for (uint32_t n = 0; n < GSBW; ++n, r += tg)
                            if constexpr (!(ABL & 64) && !(ABL & 8192)) noc_async_write_page(page + n, og, r);
                        noc_async_writes_flushed();
                        cb_pop_front(go_cb, GSBW);
                    }
                }
            }
#else
            uint32_t page = page0;
            constexpr bool GO_TRID = (T1_GOUT_FL == 2) || (T1_GOUT_FL == 3);
            constexpr bool GO_DBL = (T1_GOUT_FL == 1) || (T1_GOUT_FL == 3);
            constexpr bool GO_OR_PP = (T1OR && T1OR_WR_MODE >= 2 && NG == Kt_or);
            constexpr bool GO_PP = (T1_GOUT_FL == 4) || (T1_GOUT_FL == 5) || GO_OR_PP;
            if constexpr (GO_PP) {
                for (uint32_t il = 0; il < IL; ++il, page += St * NTGT) {
                    const uint32_t tr = go_next_tr;
                    go_next_tr ^= 1u;
                    const bool have_prev = (go_inflight_tr != 0u);
                    T1P_T(tw);
                    cb_wait_front(go_cb, have_prev ? 2 * NG : NG);
                    T1P_ADD(GOUT_WAIT, tw);
                    T1P_T(tgw);
                    const uint32_t r_slot = go_slot ^ (have_prev ? 1u : 0u);
                    uint32_t r = go_base + r_slot * NG * tg;
                    noc_async_write_set_trid(tr);
                    for (uint32_t n = 0; n < NG; ++n, r += tg) {
                        if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                            if constexpr (T1OR && T1OR_ZO_OP)
                                noc_async_write_one_packet_with_trid(r, og.get_noc_addr(page + n), tg, tr);
                            else
                                noc_async_write_page(page + n, og, r);
                        }
                    }
                    if (have_prev) {
                        noc_async_write_flushed_with_trid(go_inflight_tr);
                        cb_pop_front(go_cb, NG);
                        go_slot ^= 1u;
                    }
                    go_inflight_tr = tr;
                    T1P_ADD(GOUT_WR, tgw);
                }
                if constexpr (T1_GOUT_FL == 4 || GO_OR_PP) {
                    T1P_T(tgw_end);
                    noc_async_write_flushed_with_trid(go_inflight_tr);
                    cb_pop_front(go_cb, NG);
                    go_slot ^= 1u;
                    go_inflight_tr = 0u;
                    T1P_ADD(GOUT_WR, tgw_end);
                }
                noc_async_write_set_trid(0);
            } else if constexpr (GO_DBL) {
                static_assert(IL % 2 == 0, "T1_GOUT_FL double-buffer requires even IL");
                for (uint32_t il = 0; il < IL; il += 2, page += 2 * St * NTGT) {
                    T1P_T(tw0);
                    cb_wait_front(go_cb, NG);
                    T1P_ADD(GOUT_WAIT, tw0);
                    T1P_T(tgw0);
                    uint32_t r0 = get_read_ptr(go_cb);
                    for (uint32_t n = 0; n < NG; ++n, r0 += tg) {
                        if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                            if constexpr (GO_TRID)
                                noc_async_write_one_packet_with_trid(r0, og.get_noc_addr(page + n), tg, 2);
                            else
                                noc_async_write_page(page + n, og, r0);
                        }
                    }
                    T1P_ADD(GOUT_WR, tgw0);
                    T1P_T(tw1);
                    cb_wait_front(go_cb, 2 * NG);
                    T1P_ADD(GOUT_WAIT, tw1);
                    T1P_T(tgw1);
                    uint32_t r1 = get_read_ptr(go_cb) + NG * tg;
                    const uint32_t p1 = page + St * NTGT;
                    for (uint32_t n = 0; n < NG; ++n, r1 += tg) {
                        if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                            if constexpr (GO_TRID)
                                noc_async_write_one_packet_with_trid(r1, og.get_noc_addr(p1 + n), tg, 2);
                            else
                                noc_async_write_page(p1 + n, og, r1);
                        }
                    }
                    if constexpr (GO_TRID) noc_async_write_flushed_with_trid(2);
                    else noc_async_writes_flushed();
                    T1P_ADD(GOUT_WR, tgw1);
                    cb_pop_front(go_cb, 2 * NG);
                }
            } else {
                for (uint32_t il = 0; il < IL; ++il, page += St * NTGT) {
                    T1P_T(tw);
                    cb_wait_front(go_cb, NG);
                    T1P_ADD(GOUT_WAIT, tw);
                    T1P_T(tgw);
                    uint32_t r = get_read_ptr(go_cb);
                    for (uint32_t n = 0; n < NG; ++n, r += tg) {
                        if constexpr (!(ABL & 64) && !(ABL & 8192)) {
                            if constexpr (GO_TRID)
                                noc_async_write_one_packet_with_trid(r, og.get_noc_addr(page + n), tg, 2);
                            else
                                noc_async_write_page(page + n, og, r);
                        }
                    }
                    if constexpr (GO_TRID) noc_async_write_flushed_with_trid(2);
                    else noc_async_writes_flushed();
                    T1P_ADD(GOUT_WR, tgw);
                    cb_pop_front(go_cb, NG);
                }
            }
            if constexpr (GO_TRID) noc_async_write_set_trid(0);
#endif
        }
#if T1GMASK
#if !(T1SPLIT && defined(T1_Q_ORDER) && T1_Q_ORDER == 1)
        {
            T1P_T(tk);
            const uint32_t mk_pg = (b * St + xt) * St + yt;
            if (mk_pg != last_mk_page) {
                noc_async_read_page(mk_pg, mk, mscratch);
                noc_async_read_barrier();
                last_mk_page = mk_pg;
            }
            gather.mask(mscratch, h * IL);
            T1P_ADD(MASK, tk);
        }
#endif
#endif
        for (uint32_t qi = T1SPLIT; qi < QN; qi += 1 + T1SPLIT) {
            const uint32_t q = Q0 + map_q(qi);
            using R = t1_q::Route<CT2, Q0, QN>;
            const uint32_t page = (b * R::CT + R::ch(q)) * 32 * SS + cube;
            const uint32_t slot = qi / (1 + T1SPLIT);
            if (R::is_a(q)) gather.tile(out_cb, oa, page, h * IL, SS, slot, true);
            else gather.tile(out_cb, ob, page, h * IL, SS, slot);
        }
    }
    if constexpr (T1_GOUT_FL == 5 && NG) {
        if (go_inflight_tr) {
            noc_async_write_flushed_with_trid(go_inflight_tr);
            cb_pop_front(go_cb, NG);
        }
    }
    gather.fini();
    T1P_T(tf);
    noc_async_write_barrier();
    T1P_ADD(FIN, tf);
#ifdef T1PROF
    constexpr auto p_args = TensorAccessorArgs<T1PROF>();
    t1_prof::dump(TensorAccessor(p_args, get_common_arg_val<uint32_t>(T1PROF_CA), 64), 1, gather.stage0);
#endif
}
