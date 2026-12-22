// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_swiglu_ws hidden-split reader (`pair_swiglu_hsplit`). A group of N cores computes the whole transition for its
// row tiles, core i holding hidden chunk i's [w1 | w2] and w3 in L1. Per row tile:
//   WS_HS_FIRST  reads the raw x row (KT pages) into c_5 for the LayerNorm prologue; the residual is that raw row.
//   otherwise    receives the normed x row into c_0 from the previous core, and under WS_HS_MID relays it to the next
//                core before handing it to compute; then receives the previous core's float32 partial (CT tiles) into c_20.
// Every transfer is a push into a ring the receiver announced: the receiver bumps the sender's READY semaphore when it
// has reserved a slot, the sender writes the slot and bumps the receiver's VALID semaphore. Counters only grow, so a
// waiter compares against the row number and nobody decrements a word another core may be incrementing.
// At start a receiver writes its c_0 and c_20 base addresses into the previous core's semaphores 4 and 5.
//
// Compile-time args: KT, CT, SCALER, EPS, DX (c_0 ring depth in rows of the NEXT core), H (hidden tiles of this
// core's chunk), then accessors for x, w12, w3
// (+ gamma, beta under WS_HS_FIRST). Common args: x, gamma, beta addresses, then (w12, w3) of every chunk. Per-core
// args: first row tile, count, chunk index j, previous core NOC (x << 16 | y), next core NOC (x << 16 | y), then under
// WS_HS_WMC: 0 (read the chunk alone), 1 + send_rects' rectangles (read it and multicast it along the band row), or
// 2 + the sender's NOC xy (receive it; semaphores 6 and 7).
#include "api/dataflow/dataflow_api.h"
#ifdef WS_HS_FIRST
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#endif
#ifdef WS_HS_WMC
#include "../common/weight_mcast.hpp"
#endif

namespace hs {
constexpr uint32_t X_READY = 0, X_VALID = 1, P_READY = 2, P_VALID = 3, NEXT_X = 4, NEXT_P = 5, W_READY = 6, W_VALID = 7;
inline volatile tt_l1_ptr uint32_t* sem(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}
inline uint64_t at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 0xffff, addr); }
}  // namespace hs

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t SCALER = get_compile_time_arg_val(2);
    constexpr uint32_t EPS = get_compile_time_arg_val(3);
    constexpr uint32_t DX = get_compile_time_arg_val(4);
    constexpr uint32_t H = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w12_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w3_args = TensorAccessorArgs<w12_args.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    const uint32_t j = get_arg_val<uint32_t>(2);
    const auto s12 = TensorAccessor(w12_args, get_common_arg_val<uint32_t>(3 + 2 * j));
    const auto s3 = TensorAccessor(w3_args, get_common_arg_val<uint32_t>(4 + 2 * j));
    [[maybe_unused]] const uint32_t prev = get_arg_val<uint32_t>(3), next = get_arg_val<uint32_t>(4);
    constexpr uint32_t cb_w12 = 1, cb_w3 = 2, n12 = KT * 2 * H, n3 = H * CT;
    constexpr uint32_t cb_x = 0, cb_raw = 5, cb_part = 20;

    if (count == 0) {   // an idle core, or a group without rows: none of its cores talks to a neighbour
        return;
    }
#ifndef WS_HS_FIRST
    // Announce where this core's rings live; the previous core's writer (or relay) waits for both words.
    noc_inline_dw_write(hs::at(prev, get_semaphore(hs::NEXT_X)), get_write_ptr(cb_x));
    noc_inline_dw_write(hs::at(prev, get_semaphore(hs::NEXT_P)), get_write_ptr(cb_part));
#endif

    // This core's hidden chunk, resident for the call.
    const uint32_t t12 = get_tile_size(cb_w12), t3 = get_tile_size(cb_w3);
    cb_reserve_back(cb_w12, n12);
    cb_reserve_back(cb_w3, n3);
    const uint32_t a12 = get_write_ptr(cb_w12), a3 = get_write_ptr(cb_w3);
#ifdef WS_HS_WMC
    const uint32_t wmc = get_arg_val<uint32_t>(5);
#else
    constexpr uint32_t wmc = 0;
#endif
    uint32_t w = a12;
    if (wmc != 2) {   // a receiver takes its chunk from its band row's first core instead
        for (uint32_t p = 0; p < n12; ++p, w += t12) noc_async_read_page(p, s12, w);
        w = a3;
        for (uint32_t p = 0; p < n3; ++p, w += t3) noc_async_read_page(p, s3, w);
    }
#ifdef WS_HS_FIRST
    constexpr uint32_t cb_gamma = 8, cb_beta = 9, cb_scaler = 10, cb_eps = 11;
    constexpr auto g_args = TensorAccessorArgs<w3_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));
    const auto sb = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
#if defined(LN_MMRED) && LN_MMRED
    // every element 1/K: ln_prologue.hpp's LN_MMRED row means are x @ this tile (the mean lands in every column)
    cb_reserve_back(cb_scaler, 1);
    volatile tt_l1_ptr uint32_t* sc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
    for (uint32_t i = 0; i < 512; ++i) sc[i] = SCALER;   // a bf16 tile, two values a word
    cb_push_back(cb_scaler, 1);
#else
    generate_reduce_scaler(cb_scaler, SCALER);
#endif
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) e[i] = EPS;
    cb_push_back(cb_eps, 1);
    cb_reserve_back(cb_gamma, KT);
    cb_reserve_back(cb_beta, KT);
    const uint32_t tg = get_tile_size(cb_gamma);
    w = get_write_ptr(cb_gamma);
    for (uint32_t p = 0; p < KT; ++p, w += tg) noc_async_read_page(p, sg, w);
    w = get_write_ptr(cb_beta);
    for (uint32_t p = 0; p < KT; ++p, w += tg) noc_async_read_page(p, sb, w);
    noc_async_read_barrier();
    cb_push_back(cb_gamma, KT);
    cb_push_back(cb_beta, KT);
#else
    noc_async_read_barrier();
#endif
#ifdef WS_HS_WMC
    if (wmc == 1) {
        const uint32_t addr[2] = {a12, a3}, bytes[2] = {n12 * t12, n3 * t3};
        weight_mcast::send_rects<hs::W_READY, hs::W_VALID>(addr, bytes, 2, 6);
    } else if (wmc == 2) {
        weight_mcast::receive_from<hs::W_READY, hs::W_VALID>(get_arg_val<uint32_t>(6));
    }
#endif
    cb_push_back(cb_w12, n12);
    cb_push_back(cb_w3, n3);

#ifdef WS_HS_FIRST
    const uint32_t tx = get_tile_size(cb_raw);
    for (uint32_t r = first; r < first + count; ++r) {
        cb_reserve_back(cb_raw, KT);
        w = get_write_ptr(cb_raw);
        for (uint32_t k = 0; k < KT; ++k, w += tx) noc_async_read_page(r * KT + k, sx, w);
        noc_async_read_barrier();
        cb_push_back(cb_raw, KT);
    }
#else
    const uint32_t xbytes = KT * get_tile_size(cb_x);
#ifdef WS_HS_MID
    volatile tt_l1_ptr uint32_t* next_x = hs::sem(hs::NEXT_X);
    noc_semaphore_wait_min(next_x, 1);
    const uint32_t nx_base = *next_x;
#endif
    for (uint32_t i = 0; i < count; ++i) {
        // the normed x row
        cb_reserve_back(cb_x, KT);
        noc_semaphore_inc(hs::at(prev, get_semaphore(hs::X_READY)), 1);
#if defined(HS_PIPE) && (HS_PIPE > 0)
        // Reserve partial slot and signal P_READY before waiting on X_VALID/relay so prev streams fc3 in parallel.
        cb_reserve_back(cb_part, CT);
        noc_semaphore_inc(hs::at(prev, get_semaphore(hs::P_READY)), 1);
#endif
        noc_semaphore_wait_min(hs::sem(hs::X_VALID), i + 1);
#ifdef WS_HS_MID
        noc_semaphore_wait_min(hs::sem(hs::X_READY), i + 1);   // the next core reserved its slot i
        noc_async_write(get_write_ptr(cb_x), hs::at(next, nx_base + (i % DX) * xbytes), xbytes);
        noc_async_write_barrier();
        noc_semaphore_inc(hs::at(next, get_semaphore(hs::X_VALID)), 1);
#endif
        cb_push_back(cb_x, KT);
#if defined(HS_PIPE) && (HS_PIPE > 0)
        noc_semaphore_wait_min(hs::sem(hs::P_VALID), i + 1);
        cb_push_back(cb_part, CT);
#else
        // the previous cores' float32 partial
        cb_reserve_back(cb_part, CT);
        noc_semaphore_inc(hs::at(prev, get_semaphore(hs::P_READY)), 1);
        noc_semaphore_wait_min(hs::sem(hs::P_VALID), i + 1);
        cb_push_back(cb_part, CT);
#endif
    }
#endif
}
