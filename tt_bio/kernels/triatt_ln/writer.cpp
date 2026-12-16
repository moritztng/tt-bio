// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triatt_ln writer (tt_bio/triatt_ln.py): row tile r's NW output tiles, n = c * H + h for the four
// head-major chunks q, k, v, g ([B, H, S, 32]: page ((r / MT) * H + h) * MT + r % MT, the
// HEAD_MAJOR_MT transform of kernels/triatt) and the last tile the [B, S, 32] pair bias (page r).
// H = 0 (apb_ln, triatt_ln.ln_proj): the NW tiles go row-major to one [B, S, NW * 32] tensor.
// A core of column group n0 (runtime arg 4) writes output tiles n0 .. n0 + NW - 1 of the NWF a row tile
// carries; the ones past NWF are padding and are dropped, and with NQ so are those from runtime arg 6 on
// (the next group's: a bfp8 split at 2H leaves group 0 one v tile it computes bf16 but does not own).
#include "api/dataflow/dataflow_api.h"

#ifndef HM
#define HM 0      // triatt_ln.BIAS_HEADS: the bias goes head-major to [1, hm, S, S] (runtime arg 8 = hm, 0 off this group)
#endif

// Row tile of the i-th row this core writes. Plain: r0 + i. TR (runtime arg 2, reader.cpp): r0 is the first row
// of 16-row units, row t is row k = t % 16 of unit u = t / 16 = (bt, jt, half), i.e. row tile
// (bt * 32 + half * 16 + k) * MT + jt of z^T. A core's rows may start and end inside a unit (triatt_ln.SPLIT).
// Plain rows rotate by s (runtime arg 7, triatt_ln.STAGGER, 0 under TR): row i is r0 + (i + s) % nrows. HM takes TR's
// units for plain rows as well (r0 a unit, row k of unit u then a row tile of x itself), s 0.
inline uint32_t row_of(uint32_t r0, uint32_t i) {
    if (!HM && !get_arg_val<uint32_t>(2)) {
        const uint32_t ir = i + get_arg_val<uint32_t>(7);
        return r0 + (ir >= get_arg_val<uint32_t>(1) ? ir - get_arg_val<uint32_t>(1) : ir);
    }
    const uint32_t MT = get_arg_val<uint32_t>(3), t = r0 + i, u = t >> 4;
    return ((u >> 1) / MT * 32 + (u & 1) * 16 + (t & 15)) * MT + (u >> 1) % MT;
}

#ifndef ABL_W
#define ABL_W 0   // bench-only (triatt_ln.ABL bit 4): skip the DRAM writes
#endif
#ifndef HP
#define HP 0      // triatt_ln.head_pitch: head-major outputs at a head pitch of MT + 1 row tiles
#endif
#ifndef WB
#define WB 1      // triatt_ln.WB: rows per writer batch (one flush, one pop); divides 16 and OUT_ROWS
#endif
#ifndef BG_L1
#define BG_L1 0   // triatt_ln.BIAS_L1: HM gathers the bias rows with core loads instead of NOC self-reads
#endif
#ifndef NQ
#define NQ 0      // triatt_ln_b8: the first nq tiles (runtime arg 5: q, k, v) come bfp8 from c_2, the rest bf16 from c_4
#endif

// The H = 0 build has one output accessor and must never instantiate the five-accessor body. Outside a
// template `if constexpr` checks its untaken branch, and inside one a body whose accessor offsets do not
// depend on a template parameter is checked at definition, so write() picks the layout and write_heads
// takes its first offset CTA as a parameter.
template <uint32_t NW, uint32_t NWF>
void write_rows(uint32_t r0, uint32_t nrows, uint32_t out_cb, uint32_t tb, uint32_t n0) {
    // apb_ln: row tile r's NW tiles are pages r * NW .. of the row-major [B, S, n] result.
    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto oo = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = row_of(r0, i);
        cb_wait_front(out_cb, NW);
        uint32_t src = get_read_ptr(out_cb);
        for (uint32_t j = 0; j < NW && n0 + j < NWF; ++j, src += tb) if constexpr (!ABL_W) noc_async_write_page(r * NWF + n0 + j, oo, src);
        noc_async_writes_flushed();
        cb_pop_front(out_cb, NW);
    }
}

template <uint32_t H, uint32_t MT, uint32_t NW, uint32_t CTA>
void write_heads(uint32_t r0, uint32_t nrows, uint32_t out_cb, uint32_t tb, uint32_t n0) {
    constexpr auto q_args = TensorAccessorArgs<CTA>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto oq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto ok = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto ov = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    const auto og = TensorAccessor(g_args, get_common_arg_val<uint32_t>(3));
    const auto ob = TensorAccessor(b_args, get_common_arg_val<uint32_t>(4));
    const uint32_t nq = NQ ? get_arg_val<uint32_t>(5) : 0, n_end = NQ ? get_arg_val<uint32_t>(6) : 4 * H + 1;
    const uint32_t hi_cb = NQ ? (uint32_t)tt::CBIndex::c_4 : out_cb;   // g, bias (NQ) or nothing
    const uint32_t tb_hi = get_tile_size(hi_cb);
    // HM: the bias tile arrives transposed (h rows, j columns) for the 16 b of a unit in turn. Row h of the tile for
    // b = half * 16 + k is row k of head h's output tile (h, bt, jt), so it goes to row k of faces 2 * half and
    // 2 * half + 1, the half's contiguous KB. A head's KB is gathered in a c_15 stage (two, alternating by unit, so
    // a stage is rewritten only after the row flush that follows its writes) and written once the unit is whole.
    constexpr uint32_t ROW = 32, FACE = 16 * ROW, HALF = 2 * FACE;
    const uint32_t hm = HM ? get_arg_val<uint32_t>(8) : 0;
    const uint32_t stage = HM ? get_write_ptr(tt::CBIndex::c_15) : 0;
    const uint32_t per = NQ ? nq : NW, per_hi = NW - nq;
    for (uint32_t i0 = 0; i0 < nrows; i0 += WB) {
        // WB rows a batch (triatt_ln.WB): one flush and one pop per batch, so up to WB rows of writes are in flight.
        const uint32_t bw = (nrows - i0 < WB) ? nrows - i0 : WB;
        cb_wait_front(out_cb, bw * per);
        if constexpr (NQ) cb_wait_front(hi_cb, bw * per_hi);
        const uint32_t rd = get_read_ptr(out_cb), rd_hi = NQ ? get_read_ptr(hi_cb) : 0;
        for (uint32_t i = i0; i < i0 + bw; ++i) {
        const uint32_t r = row_of(r0, i);
        uint32_t src = rd + (i - i0) * per * tb;
        constexpr uint32_t P = MT + HP;
        const uint32_t base = (r / MT) * H * P + r % MT;
        for (uint32_t j = 0, n = n0; j < NW && n < n_end; ++j, ++n) {
            if (NQ && j == nq) src = rd_hi + (i - i0) * per_hi * tb_hi;
            const uint32_t page = base + (n % H) * P;
            const uint32_t s = src;
            src += (NQ && j >= nq) ? tb_hi : tb;
            if constexpr (ABL_W) continue;
            switch (n / H) {
                case 0: noc_async_write_page(page, oq, s); break;
                case 1: noc_async_write_page(page, ok, s); break;
                case 2: noc_async_write_page(page, ov, s); break;
                case 3: noc_async_write_page(page, og, s); break;
                default:
                    if constexpr (HM) {
                        const uint32_t k = (r0 + i) & 15, st = stage + (((r0 + i) >> 4) & 1) * hm * HALF;
                        for (uint32_t h = 0; h < hm; ++h) {
                            const uint32_t at = s + (h >> 4) * HALF + (h & 15) * ROW, to = st + h * HALF + k * ROW;
                            if constexpr (BG_L1) {
                                // the 2 x 32 B by core loads: no NOC round trip, no read barrier
                                volatile tt_l1_ptr uint32_t* a = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at);
                                volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
                                for (uint32_t w = 0; w < ROW / 4; ++w) {
                                    b[w] = a[w];
                                    b[FACE / 4 + w] = a[FACE / 4 + w];
                                }
                            } else {
                                noc_async_read(get_noc_addr(at), to, ROW);
                                noc_async_read(get_noc_addr(at + FACE), to + FACE, ROW);
                            }
                        }
                    } else {
                        noc_async_write_page(r, ob, s);
                    }
            }
        }
        if (HM && hm) {
            if constexpr (!BG_L1) noc_async_read_barrier();
            const uint32_t t = r0 + i;
            if ((t & 15) == 15 || i + 1 == nrows) {
                // the unit's rows k0 .. k of this core: the whole half tile, or that run of rows in both its faces
                const uint32_t u = t >> 4, bt = (u >> 1) / MT, jt = (u >> 1) % MT, k = t & 15;
                const uint32_t k0 = (r0 > (t & ~15u)) ? r0 & 15 : 0, len = (k + 1 - k0) * ROW;
                const uint32_t st = stage + (u & 1) * hm * HALF + k0 * ROW;
                for (uint32_t h = 0; h < hm; ++h) {
                    if constexpr (ABL_W) continue;
                    const uint64_t d = ob.get_noc_addr((h * MT + bt) * MT + jt) + (u & 1) * HALF + k0 * ROW;
                    if (len == FACE) {
                        noc_async_write(st + h * HALF, d, HALF);
                    } else {
                        noc_async_write(st + h * HALF, d, len);
                        noc_async_write(st + h * HALF + FACE, d + FACE, len);
                    }
                }
            }
        }
        }
        noc_async_writes_flushed();
        cb_pop_front(out_cb, bw * per);
        if constexpr (NQ) cb_pop_front(hi_cb, bw * per_hi);
    }
}

template <uint32_t H, uint32_t MT, uint32_t NW, uint32_t NWF>
void write(uint32_t r0, uint32_t nrows, uint32_t out_cb, uint32_t tb, uint32_t n0) {
    if constexpr (H == 0) {
        write_rows<NW, NWF>(r0, nrows, out_cb, tb, n0);
    } else {
        static_assert(NWF == 4 * H + 1);
        write_heads<H, MT, NW, 4>(r0, nrows, out_cb, tb, n0);
    }
}

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);    // head tiles per chunk; 0: plain [B, S, NW * 32] output
    constexpr uint32_t MT = get_compile_time_arg_val(1);   // row tiles per batch
    constexpr uint32_t NW = get_compile_time_arg_val(2);   // output tiles per row tile, this group
    constexpr uint32_t NWF = get_compile_time_arg_val(3);  // output tiles per row tile, all groups
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    constexpr uint32_t out_cb = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(out_cb);
    write<H, MT, NW, NWF>(r0, nrows, out_cb, tb, get_arg_val<uint32_t>(4));
    noc_async_write_barrier();
}
