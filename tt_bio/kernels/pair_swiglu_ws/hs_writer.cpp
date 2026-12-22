// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_swiglu_ws hidden-split writer (`pair_swiglu_hsplit`; protocol in hs_reader.cpp). Per row tile:
//   WS_HS_FIRST  relays the normed x row compute packed into c_0 to the next core's c_0 ring, then hands compute a token
//                (c_29) so it pops c_0 only after the copy has left;
//   not LAST     pushes compute's float32 partial (c_16, a tile at a time) into the next core's c_20 ring;
//   WS_HS_LAST   writes the bfloat16 result (c_16) to the output's pages [r*CT, (r+1)*CT).
// Compile-time args: KT, CT, DX, DP (the next core's c_0 / c_20 ring depths in rows), then the output accessor.
// Common args: output address. Per-core args: first row tile, count, next core NOC (x << 16 | y).
#include "api/dataflow/dataflow_api.h"

namespace hs {
constexpr uint32_t X_READY = 0, X_VALID = 1, P_READY = 2, P_VALID = 3, NEXT_X = 4, NEXT_P = 5;
inline volatile tt_l1_ptr uint32_t* sem(uint32_t id) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id));
}
inline uint64_t at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 0xffff, addr); }
}  // namespace hs

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t CT = get_compile_time_arg_val(1);
    constexpr uint32_t DX = get_compile_time_arg_val(2);
    constexpr uint32_t DP = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = 0, cb_out = 16, cb_tok = 29;
    const uint32_t first = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1);
    [[maybe_unused]] const uint32_t next = get_arg_val<uint32_t>(2);
    if (count == 0) {
        return;
    }
    const uint32_t to = get_tile_size(cb_out);
#ifdef WS_HS_LAST
    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
#if defined(HS_PIPE) && (HS_PIPE > 0) && defined(WS_HS_WBLK) && (WS_HS_WBLK > 1)
    static_assert(CT % WS_HS_WBLK == 0, "CT must be divisible by WS_HS_WBLK");
    for (uint32_t r = first; r < first + count; ++r) {
        for (uint32_t c = 0; c < CT; c += WS_HS_WBLK) {
            cb_wait_front(cb_out, WS_HS_WBLK);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < WS_HS_WBLK; ++k, rd += to) noc_async_write_page(r * CT + c + k, so, rd);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, WS_HS_WBLK);
        }
    }
    noc_async_write_barrier();
#elif defined(HS_PIPE) && (HS_PIPE > 0)
    for (uint32_t r = first; r < first + count; ++r) {
        cb_wait_front(cb_out, CT);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < CT; ++c, rd += to) noc_async_write_page(r * CT + c, so, rd);
        noc_async_writes_flushed();
        cb_pop_front(cb_out, CT);
    }
    noc_async_write_barrier();
#else
    for (uint32_t r = first; r < first + count; ++r) {
        cb_wait_front(cb_out, CT);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < CT; ++c, rd += to) noc_async_write_page(r * CT + c, so, rd);
        noc_async_write_barrier();
        cb_pop_front(cb_out, CT);
    }
#endif
#else
    volatile tt_l1_ptr uint32_t* next_p = hs::sem(hs::NEXT_P);
    noc_semaphore_wait_min(next_p, 1);
    const uint32_t np_base = *next_p, pbytes = CT * to;
#ifdef WS_HS_FIRST
    volatile tt_l1_ptr uint32_t* next_x = hs::sem(hs::NEXT_X);
    noc_semaphore_wait_min(next_x, 1);
    const uint32_t nx_base = *next_x, xbytes = KT * get_tile_size(cb_x);
    const uint32_t x_slot = get_read_ptr(cb_x);   // c_0 is one row deep here: every row sits at its base
#endif
    for (uint32_t i = 0; i < count; ++i) {
#ifdef WS_HS_FIRST
        // c_29 is one tile deep and compute pops c_0 before the token, so once the slot is free row i-1 has left c_0
        // and the row the wait finds is row i (a wait on c_0 alone could see row i-1 not yet popped).
        cb_reserve_back(cb_tok, 1);
        cb_wait_front(cb_x, KT);
        noc_semaphore_wait_min(hs::sem(hs::X_READY), i + 1);
        noc_async_write(x_slot, hs::at(next, nx_base + (i % DX) * xbytes), xbytes);
        noc_async_write_barrier();
        noc_semaphore_inc(hs::at(next, get_semaphore(hs::X_VALID)), 1);
        cb_push_back(cb_tok, 1);
#endif
        noc_semaphore_wait_min(hs::sem(hs::P_READY), i + 1);
        const uint64_t dst = hs::at(next, np_base + (i % DP) * pbytes);
#if defined(WS_HS_WBLK) && (WS_HS_WBLK > 1)
        static_assert(CT % WS_HS_WBLK == 0, "CT must be divisible by WS_HS_WBLK");
        for (uint32_t c = 0; c < CT; c += WS_HS_WBLK) {
            cb_wait_front(cb_out, WS_HS_WBLK);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < WS_HS_WBLK; ++k, rd += to) {
                noc_async_write(rd, dst + (c + k) * to, to);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, WS_HS_WBLK);
        }
#else
        for (uint32_t c = 0; c < CT; ++c) {
            cb_wait_front(cb_out, 1);
            noc_async_write(get_read_ptr(cb_out), dst + c * to, to);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
#endif
        noc_async_write_barrier();
        noc_semaphore_inc(hs::at(next, get_semaphore(hs::P_VALID)), 1);
    }
#endif
}
