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
//   1 layer_norm, 2 g_out matmul, 4 [a | b] matmuls, 8 gate multiply, 16 z reads, 32 writer gather, 64 writer writes.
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
#ifndef T1_RSTD_OUT
#define T1_RSTD_OUT 0
#endif
#include "api/dataflow/dataflow_api.h"
#include "gather.hpp"
#include "unit.hpp"

void kernel_main() {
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
    t1_gather::Gather<NB, IL, ABL, T1B8, T1GMASK> gather;
    gather.init(stage_cb, tt::CBIndex::c_26);
#if T1_RSTD_OUT > 0
    static_assert(NG == 0, "T1_RSTD_OUT skips g_out (NG must be 0)");
    constexpr uint32_t stg_cb = tt::CBIndex::c_18;
    cb_reserve_back(stg_cb, 1);  // writer's private staging page (<= 1024 B): never pushed
    const uint32_t stg_addr = get_write_ptr(stg_cb);
    volatile tt_l1_ptr uint32_t* stg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stg_addr);
#endif

    for (uint32_t ui = 0; ui < nunits; ++ui) {
        const uint32_t u = u0 + ui * USTRIDE;
        const auto [b, xt, h, yt] = t1_unit::decode<St, H, T1B8 && IL == 8>(u);
        const uint32_t cube = xt * St + yt;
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
#if T1_RSTD_OUT > 0
        {
            uint32_t m_base = (b * S + xt * 32 + h * IL) * St + yt;
#ifdef T1_LN_BATCH
            for (uint32_t b0 = 0; b0 < IL; b0 += 4) {
#if T1_RSTD_OUT == 2
                cb_wait_front(go_cb, 4);
                volatile tt_l1_ptr uint32_t* mn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(go_cb));
                for (uint32_t r = 0; r < 4; ++r, mn += 1024) {
                    volatile tt_l1_ptr uint32_t* dst = stg + r * 64;
                    for (uint32_t row = 0; row < 32; ++row) {
                        dst[row] = mn[(row >> 4) * 512 + (row & 15) * 16];
                    }
                }
                cb_pop_front(go_cb, 4);
                cb_wait_front(go_cb, 4);
                volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(go_cb));
                for (uint32_t r = 0; r < 4; ++r, rs += 1024) {
                    volatile tt_l1_ptr uint32_t* dst = stg + r * 64 + 32;
                    for (uint32_t row = 0; row < 32; ++row) {
                        dst[row] = rs[(row >> 4) * 512 + (row & 15) * 16];
                    }
                    if constexpr (!(ABL & 64))
                        noc_async_write_page(m_base + (b0 + r) * St, og, stg_addr + r * 256);
                }
                cb_pop_front(go_cb, 4);
                noc_async_writes_flushed();
#else
                cb_wait_front(go_cb, 4);
                volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(go_cb));
                for (uint32_t r = 0; r < 4; ++r, rs += 1024) {
                    volatile tt_l1_ptr uint32_t* dst = stg + r * 32;
                    for (uint32_t row = 0; row < 32; ++row) {
                        dst[row] = rs[(row >> 4) * 512 + (row & 15) * 16];
                    }
                    if constexpr (!(ABL & 64))
                        noc_async_write_page(m_base + (b0 + r) * St, og, stg_addr + r * 128);
                }
                cb_pop_front(go_cb, 4);
                noc_async_writes_flushed();
#endif
            }
#else
            for (uint32_t il = 0; il < IL; ++il) {
                cb_wait_front(go_cb, T1_RSTD_OUT);
                volatile tt_l1_ptr uint32_t* t0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(go_cb));
#if T1_RSTD_OUT == 2
                volatile tt_l1_ptr uint32_t* t1 = t0 + 1024;
                for (uint32_t row = 0; row < 32; ++row) {
                    const uint32_t at = (row >> 4) * 512 + (row & 15) * 16;
                    stg[row] = t0[at];
                    stg[32 + row] = t1[at];
                }
#else
                for (uint32_t row = 0; row < 32; ++row) {
                    stg[row] = t0[(row >> 4) * 512 + (row & 15) * 16];
                }
#endif
                cb_pop_front(go_cb, T1_RSTD_OUT);
                if constexpr (!(ABL & 64)) noc_async_write_page(m_base + il * St, og, stg_addr);
                noc_async_writes_flushed();
            }
#endif
        }
#endif
        if constexpr (NG) {
            // trimul_tail.t1_g_page: row tile (b, xt*32 + il, yt), channel tile n.
            uint32_t page = ((b * S + xt * 32 + h * IL) * St + yt) * NTGT + N0;
            const uint32_t tg = get_tile_size(go_cb);    // bf16, or bfp8 under trimul_t1g8
            for (uint32_t il = 0; il < IL; ++il, page += St * NTGT) {
                cb_wait_front(go_cb, NG);
                uint32_t r = get_read_ptr(go_cb);
                for (uint32_t n = 0; n < NG; ++n, r += tg)
                    if constexpr (!(ABL & 64)) noc_async_write_page(page + n, og, r);
                noc_async_writes_flushed();
                cb_pop_front(go_cb, NG);
            }
        }
#if T1GMASK
        noc_async_read_page((b * St + xt) * St + yt, mk, mscratch);
        noc_async_read_barrier();
        gather.mask(mscratch, h * IL);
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
    noc_async_write_barrier();
}
