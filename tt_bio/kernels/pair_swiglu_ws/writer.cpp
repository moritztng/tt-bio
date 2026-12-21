// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_swiglu_ws writer. Drains c_16, CT tiles per row tile, to pages [r*CT, (r+1)*CT) of the output; under WS_RES32
// also c_25 (the bfloat16 copy of the float32 output) to the same pages of x (common runtime arg 1), but not under
// WS_RES_NOCOPY, where the output is x. Under WS_ROWLIST only the host list's row tiles (common args 2-4), as the
// reader.
#include "api/dataflow/dataflow_api.h"
#ifdef WS_ROWLIST
#include "../common/row_list.hpp"
#endif

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto so = TensorAccessor(o_args, out_addr);
    const uint32_t to = get_tile_size(cb_out);
#ifdef WS_STATS
    constexpr auto st_args = TensorAccessorArgs<WS_STATS_ARGS>();
    const auto st = TensorAccessor(st_args, get_common_arg_val<uint32_t>(2));
    constexpr uint32_t cb_st = tt::CBIndex::c_28, cb_sp = tt::CBIndex::c_29;
    cb_reserve_back(cb_sp, 1);
    volatile tt_l1_ptr uint32_t* st_page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sp));
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
    constexpr uint32_t cb_outb = 25;
    constexpr auto b_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto sb = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
    const uint32_t tb = get_tile_size(cb_outb);
#endif
#ifdef WS_PB
    // WS_PB: compile args from WS_PB_ARGS: NT (n / 32), HO (heads per output), HV (real heads), the bias accessor; common args
    // from 2: one address per output [B, HV, n, n]. Head h of the 32 goes to output h / HO, head h % HO, if real.
    constexpr uint32_t PB_NT = get_compile_time_arg_val(WS_PB_ARGS), PB_HO = get_compile_time_arg_val(WS_PB_ARGS + 1),
                       PB_HV = get_compile_time_arg_val(WS_PB_ARGS + 2), cb_pb = 30, PB_NOUT = 32 / PB_HO;
    constexpr auto pb_args = TensorAccessorArgs<WS_PB_ARGS + 3>();
    const auto sp0 = TensorAccessor(pb_args, get_common_arg_val<uint32_t>(2));
    const auto sp1 = TensorAccessor(pb_args, get_common_arg_val<uint32_t>(PB_NOUT > 1 ? 3 : 2));
#ifdef WS_PB_PAIR
    // WS_PB_PAIR (Blackhole, whose DRAM takes 64 B writes): the core walks its row tiles as (pair row i / 2, jb, i & 1),
    // as the reader, and c_29 holds the even row's 32 B per head half until the odd row completes the 64 B
    const uint32_t stage = (get_write_ptr(29) + 63) & ~63u;
#endif
#endif
#ifdef WS_ROWLIST
    const auto rows = row_list_read<WS_ROWLIST, WS_LIST_BYTES>(first, get_common_arg_val<uint32_t>(2),
                                                               get_write_ptr(27));
    const uint32_t nrows = row_list_count(first, get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4));
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = rows[i];
#else
    const uint32_t stagger =
#ifdef WS_STAGGER
        (count > 1) ? ((first / count) % count) : 0u;
#else
        0u;
#endif
    for (uint32_t qi = 0; qi < count; ++qi) {
        const uint32_t qj = qi + stagger;
        const uint32_t q = first + (qj >= count ? qj - count : qj);
#ifdef WS_PB_PAIR
        const uint32_t r = (((q >> 1) / PB_NT) * 2 + (q & 1)) * PB_NT + (q >> 1) % PB_NT;
#else
        const uint32_t r = q;
#endif
#endif
        cb_wait_front(cb_out, CT);
        uint32_t rd = get_read_ptr(cb_out);
#ifndef WS_NO_WRITE  // time attribution only (ws_attr.py)
        for (uint32_t c = 0; c < CT; ++c, rd += to) {
            noc_async_write_page(r * CT + c, so, rd);
        }
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
        cb_wait_front(cb_outb, CT);
        uint32_t rb = get_read_ptr(cb_outb);
        for (uint32_t c = 0; c < CT; ++c, rb += tb) {
            noc_async_write_page(r * CT + c, sb, rb);
        }
#endif
#ifdef WS_WFL
        noc_async_writes_flushed();
#else
        noc_async_write_barrier();
#endif
        cb_pop_front(cb_out, CT);
#ifdef WS_STATS
        {
            cb_wait_front(cb_st, 2);
            volatile tt_l1_ptr uint32_t* mn = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_st));
            volatile tt_l1_ptr uint32_t* rs = mn + 1024;
            for (uint32_t row = 0; row < 32; ++row) {
                const uint32_t at = (row >> 4) * 512 + (row & 15) * 16;
                st_page[row] = mn[at];
                st_page[32 + row] = rs[at];
            }
            noc_async_write_page(r, st, reinterpret_cast<uint32_t>(st_page));
            noc_async_write_barrier();
            cb_pop_front(cb_st, 2);
        }
#endif
#if defined(WS_RES32) && !defined(WS_RES_NOCOPY) && !defined(WS_GRES)
        cb_pop_front(cb_outb, CT);
#endif
#ifdef WS_PB
        {   // row h of the row tile's P tile is row ii of head h's bias tile (b, ib, jb): 16 bf16 a face row, 32 B
            constexpr uint32_t n = PB_NT * 32;
            const uint32_t jb = r % PB_NT, i = (r / PB_NT) % n, b = r / (PB_NT * n), ib = i >> 5, ii = i & 31;
            const uint32_t doff = (ii >> 4) * 1024 + (ii & 15) * 32;
            cb_wait_front(cb_pb, 1);
            const uint32_t src = get_read_ptr(cb_pb);
            auto emit_out = [&](const auto& sp, uint32_t o) {
                for (uint32_t hh = 0; hh < PB_HV; ++hh) {
                    const uint32_t h = o * PB_HO + hh;
                    const uint64_t dst = sp.get_noc_addr(((b * PB_HV + hh) * PB_NT + ib) * PB_NT + jb, doff);
                    const uint32_t s0 = src + (h >> 4) * 1024 + (h & 15) * 32;
#ifdef WS_PB_PAIR
                    const uint32_t st = stage + h * 128 + (ii & 1) * 32;
                    __builtin_memcpy(reinterpret_cast<void*>(st), reinterpret_cast<const void*>(s0), 32);
                    __builtin_memcpy(reinterpret_cast<void*>(st + 64), reinterpret_cast<const void*>(s0 + 512), 32);
                    if (ii & 1) {   // dst is the odd row: its pair starts 32 B below
                        noc_async_write(st - 32, dst - 32, 64);
                        noc_async_write(st + 32, dst + 480, 64);
                    }
#else
                    noc_async_write(s0, dst, 32);
                    noc_async_write(s0 + 512, dst + 512, 32);
#endif
                }
            };
#ifndef WS_NO_PB_WRITE  // time attribution only
            if constexpr (PB_NOUT == 1) {
                emit_out(sp0, 0);
            } else if constexpr (PB_NOUT == 2) {
                emit_out(sp0, 0);
                emit_out(sp1, 1);
            } else {
                for (uint32_t o = 0; o < PB_NOUT; ++o) {
                    emit_out(TensorAccessor(pb_args, get_common_arg_val<uint32_t>(2 + o)), o);
                }
            }
#endif
#ifdef WS_WFL
            noc_async_writes_flushed();
#else
            noc_async_write_barrier();
#endif
            cb_pop_front(cb_pb, 1);
        }
#endif
    }
    noc_async_write_barrier();
}
