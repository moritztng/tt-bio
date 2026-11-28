// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triangle attention tail, weights resident: [z +] (o * sigmoid(g)) @ Wo. A unit is one output row
// tile (b, jt): the Kt head tiles (b, h, jt) of the head-major o and g ([B, H, S, 32], one tile per
// head); with a residual the writer reads z (writer.cpp). Wo ([Kt*32, Nt*32],
// row-major tile order) goes to c_0 once and stays. G3D reads g as the projection wrote it,
// [.., B, S, Kt*32] (a biased block's gate, which has no head-major form), so its tile (b, jt, h).
// OBIAS loads the Nt bias tiles ([32, Nt*32], every row b) to c_7 once. TRANS = R (the ending block's tail
// into z^T, writer_t.cpp; 0 off) walks a unit (bg, jt) as its R row tiles (bg*R + r, jt), r = 0..R-1.
// TAILMC (lever triatt_tail_wmc): core 0 reads Wo and the bias rows and multicasts them (common/weight_mcast.hpp,
// common args 4..; per-core arg 2 marks the sender).
#include "api/dataflow/dataflow_api.h"
#include "../common/weight_mcast.hpp"
#ifndef TAIL_ABL
#define TAIL_ABL 0   // bench-only stage skips (triatt_qkv.TAIL_ABL), 0 in production
#endif
#ifndef TAILMC
#define TAILMC 0
#endif

#ifndef TPIPE
#define TPIPE 0   // lever triatt_tail_t_pipe (TRANS only), = the c_3 / c_18 ring depth: this RISC shuffles the stage
#endif
#ifndef ZTPIPE
#define ZTPIPE 0   // startzt pipelining: this RISC shuffles stage_cb into c_18 (ring depth ZTPIPE) while writer_zt writes z/zt
#endif
#ifndef TAIL_NBANK
#define TAIL_NBANK 0   // stagger channel tile n by core index (n = (ni + n0) % Nt) to break 1-of-8 DRAM bank convoy
#endif

#ifndef GP
#define GP 0   // head-major g with a head pitch of St + GP row tiles (triatt_ln.head_pitch)
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr uint32_t G3D = get_compile_time_arg_val(3);
    constexpr uint32_t OBIAS = get_compile_time_arg_val(4);
    constexpr uint32_t TRANS = get_compile_time_arg_val(5);
    constexpr uint32_t RB = TRANS ? TRANS : 1;   // b rows per TRANS unit, never a zero divisor
    constexpr auto o_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto o = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto w = TensorAccessor(w_args, get_common_arg_val<uint32_t>(2));
    const auto bias = TensorAccessor(b_args, get_common_arg_val<uint32_t>(3));
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t n0 = TAIL_NBANK ? get_arg_val<uint32_t>(2 + TAILMC) : 0;

    constexpr uint32_t w_cb = tt::CBIndex::c_0;
    constexpr uint32_t o_cb = tt::CBIndex::c_1;
    constexpr uint32_t g_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(o_cb);
    const uint32_t tbg = get_tile_size(g_cb);   // bfp8 under lever triatt_ln_b8g

    constexpr uint32_t b_cb = tt::CBIndex::c_7;
    const bool sender = !TAILMC || get_arg_val<uint32_t>(2);
    cb_reserve_back(w_cb, Kt * Nt);
    if constexpr (OBIAS) cb_reserve_back(b_cb, Nt);
    if (sender) {
        uint32_t wp = get_write_ptr(w_cb);
        for (uint32_t t = 0; t < Kt * Nt; ++t, wp += tb) noc_async_read_page(t, w, wp);
        if constexpr (OBIAS) {
            uint32_t bp = get_write_ptr(b_cb);
            for (uint32_t t = 0; t < Nt; ++t, bp += tb) noc_async_read_page(t, bias, bp);
        }
        noc_async_read_barrier();
    }
    if constexpr (TAILMC) {
        if (sender) {
            const uint32_t addr[] = {get_write_ptr(w_cb), OBIAS ? get_write_ptr(b_cb) : 0};
            const uint32_t bytes[] = {Kt * Nt * tb, Nt * tb};
            weight_mcast::send<4>(addr, bytes, 1 + OBIAS);
        } else {
            weight_mcast::receive<4>();
        }
    }
    cb_push_back(w_cb, Kt * Nt);
    if constexpr (OBIAS) cb_push_back(b_cb, Nt);

    // TPIPE / ZTPIPE: the stage of R row tiles, Nt channel tiles each, goes into z^T's orientation one channel tile at a time:
    // row q of staged tile (r, n) -> row r0 + r of tile q of c_18 (two 32 B face rows a move), writer_t.cpp's shuffle.
    constexpr bool SHUF = (TPIPE || ZTPIPE) && TRANS;
    constexpr uint32_t stage_cb = tt::CBIndex::c_16, t_cb = tt::CBIndex::c_18;
    constexpr uint32_t ROW = 16 * 2, FACE = 16 * ROW;
    auto shuffle = [&](uint32_t blk) {
        const uint32_t r0 = blk / St * RB % 32;   // blk = bg * St + st, writer_t.cpp's unit
        cb_wait_front(stage_cb, RB * Nt);
        const uint32_t stage = get_read_ptr(stage_cb);
        for (uint32_t ni = 0; ni < Nt; ++ni) {
            const uint32_t n = TAIL_NBANK ? (ni + n0) % Nt : ni;
            cb_reserve_back(t_cb, 32);
            const uint32_t slot = get_write_ptr(t_cb);
            for (uint32_t r = 0; r < RB && !(TAIL_ABL & 64); ++r) {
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
            // pop stage_cb before pushing the last channel tile so writer_zt (ZTPIPE) sees stage_cb empty before next block
            if (ni + 1 == Nt) cb_pop_front(stage_cb, RB * Nt);
            cb_push_back(t_cb, 32);
        }
    };

    for (uint32_t v = u0; v < u0 + nunits; ++v) {
        const uint32_t b = TRANS ? v / RB / St * RB + v % RB : v / St;
        const uint32_t jt = TRANS ? v / RB % St : v % St;
        const uint32_t u = b * St + jt;
        cb_reserve_back(g_cb, Kt);
        cb_reserve_back(o_cb, Kt);
        uint32_t gp = get_write_ptr(g_cb), op = get_write_ptr(o_cb);
        uint32_t page = b * Kt * St + jt;
        uint32_t gpage = b * Kt * (St + GP) + jt;
        for (uint32_t h = 0; h < Kt; ++h, page += St, gpage += St + GP, gp += tbg, op += tb) {
            if constexpr (TAIL_ABL & 8) continue;
            noc_async_read_page(G3D ? u * Kt + h : gpage, g, gp);
            noc_async_read_page(page, o, op);
        }
        noc_async_read_barrier();
        cb_push_back(g_cb, Kt);
        cb_push_back(o_cb, Kt);
        // the previous block's stage once this block's first row tile is in (compute projects it meanwhile)
        if constexpr (SHUF) {
            if (v % RB == 0 && v > u0) shuffle(v / RB - 1);
        }
    }
    if constexpr (SHUF) {
        if (nunits) shuffle((u0 + nunits) / RB - 1);
    }
}
