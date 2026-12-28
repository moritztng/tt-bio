// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// T1's gather of one [a | b] channel tile: the IL tiles at the front of `src_cb` (compute's il order) moved face row
// by face row into the [B, C, S, S] tiles of a or b, NB output tiles per read barrier through a 2 * NB tile staging
// CB, then written to DRAM. writer.cpp runs it for every channel tile, or under T1SPLIT for the odd ones while
// reader.cpp runs it for the even ones from its own CBs: the tiles land in the same bytes either way.
// SKIP: the ABL bits 32 (gather) and 64 (writes) of writer.cpp (ABL itself is a macro there), and two bench-only
// write-pattern probes at bfp8 IL 8 that write wrong bytes on purpose: 16384 one 512 B write a tile a pair, 32768 one
// whole 1088 B tile a pair, 65536 skip 32 B exponent writes under T1_WPAIR, 131072 one 1088 B tile per 4 items (h==3). B8: bfp8 a / b, at IL 32
// (whole tiles), IL 16 or IL 8. A bfp8 tile keeps one exponent byte per face row, so an 8-row item owns 8 of a face's 16
// exponent bytes, which DRAM cannot take alone (16 B write alignment). At IL 8 the item order pairs the two items of a
// face pair (T1PAIR, unit.hpp), the first leaves its exponent bytes in a hold CB, and the second writes them for both:
// 32 B a tile at offset (r0 / 16) * 32. Mantissas go as 128 B rows like bf16's 256 B.
// At IL 16 there is nothing to pair: rows r0 .. r0 + 15 are exactly two whole faces, so the item owns 32 contiguous
// exponent bytes at (r0 / 16) * 32 and their 512 mantissa bytes at EB + (r0 / 16) * 2 * FB8, one write each and no
// hold CB. The staging is the IL 32 one with the destination row r0 + il instead of il.
// GM (T1GMASK, trimul_tail.t1_fgate with a mask): a 0/1 pair mask folded into `a` by the gather, for the compute that
// has no room for the multiply. `mask()` takes the unit's bf16 mask tile in this core's L1; a face row the mask zeroes
// is then read from the mask tile's own row (16 zeros) instead of compute's tile, the same NOC traffic and no core
// work, and a face row the mask zeroes in part is read as usual and its masked values stored as zero before the write.
#pragma once

#include "api/dataflow/dataflow_api.h"

// T1WFL (trimul_tail.T1_WFL): end each channel tile on a write flush (the staging is free to reuse once its bytes have
// left L1) instead of a write barrier (every write acknowledged by DRAM). The kernels still barrier once at the end.
#ifndef T1WFL
#define T1WFL 0
#endif
#ifndef T1_WPAIR_OP
#define T1_WPAIR_OP 0
#endif
#ifndef T1_PAIR4
#define T1_PAIR4 0
#endif
#ifndef T1_GOUT_FL
#define T1_GOUT_FL 0
#endif
#ifndef T1_WPAIR_TRID
#define T1_WPAIR_TRID 0
#endif
#ifndef T1_GATH_WR
#define T1_GATH_WR 0
#endif
#ifndef T1_WPAIR4_TILE
#define T1_WPAIR4_TILE 0
#endif
#ifndef T1_EXP_SWAR
#define T1_EXP_SWAR 0
#endif
#ifndef T1_IL32_ONE_PKT
#define T1_IL32_ONE_PKT 0
#endif

// T1PROF (bench-only, trimul_tail.T1_PROF): T1's reader and writer add up wall-clock cycles per stage (t1_prof::K)
// and each dumps its 16 counters as one 64 B page of a uint32 [512, 16] DRAM tensor, row (noc0 y * 16 + x) * 2 + risc.
// Off, every macro below is empty and the kernels compile as before.
#ifdef T1PROF
namespace t1_prof {
enum K : uint32_t { TOTAL, WAIT_SRC, GATH, GATH_BAR, WR_FLUSH, WR_ISSUE, WR_BAR, GOUT_WAIT, GOUT_WR, Z_RESV, Z_ISSUE,
                    Z_BAR, MASK, FIN, TILES, UNITS };
inline uint32_t acc[16];
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void begin() {
    for (uint32_t k = 0; k < 16; ++k) acc[k] = 0;
    acc[TOTAL] = now();
}
// `scratch`: 64 B of this core's L1 that nothing else touches any more.
template <class Acc>
inline void dump(const Acc& out, uint32_t risc, uint32_t scratch) {
    acc[TOTAL] = now() - acc[TOTAL];
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    for (uint32_t k = 0; k < 16; ++k) p[k] = acc[k];
    noc_async_write(scratch, out.get_noc_addr((my_y[0] * 16 + my_x[0]) * 2 + risc), 64);
    noc_async_write_barrier();
}
}  // namespace t1_prof
#define T1P_T(v) const uint32_t v = t1_prof::now()
#define T1P_ADD(k, v) (t1_prof::acc[t1_prof::k] += t1_prof::now() - (v))
#define T1P_INC(k) (++t1_prof::acc[t1_prof::k])
#else
#define T1P_T(v)
#define T1P_ADD(k, v)
#define T1P_INC(k)
#endif

namespace t1_gather {

constexpr uint32_t TB = 2048, FB = 512, RB = 32;
// bfp8_b tile: 64 exponent bytes (face-major, one per face row), then 4 faces x 16 rows x 16 mantissa bytes.
constexpr uint32_t TB8 = 1088, EB = 64, FB8 = 256, RB8 = 16;
constexpr uint32_t HB = 32;   // held exponent bytes of one output tile: two faces, 16 rows

// 4 x 4 byte transpose: byte k of out[j] = byte j of w[k].
inline void transpose4(const uint32_t* w, uint32_t* out) {
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t sh = 8 * j;
        out[j] = ((w[0] >> sh) & 0xFFu) | (((w[1] >> sh) & 0xFFu) << 8) | (((w[2] >> sh) & 0xFFu) << 16) |
                 (((w[3] >> sh) & 0xFFu) << 24);
    }
}

template <uint32_t NB, uint32_t IL, uint32_t SKIP, bool B8, bool GM = false, uint32_t WPAIR = 0, uint32_t SLOTS = 0>
struct Gather {
    static_assert(!B8 || IL == 32 || IL == 16 || IL == 8,
                  "bfp8 gathers whole tiles, 16-row face halves, or paired 8-row items");
    static constexpr uint32_t SB = B8 ? TB8 : TB;   // staged tile stride
    uint32_t stage0, hold0;
    bool dirty[2];
    bool any_dirty;
    uint8_t slot_dirty;
    uint32_t mk0, mzero[2], mmix[2];   // GM: the mask tile; per face side, bit il: row r0 + il all zero / zero in part

    // The left face row of row r in a bf16 tile at `t`; the right one is FB further.
    static uint32_t face_row(uint32_t t, uint32_t r) { return t + (r >> 4) * 2 * FB + (r & 15) * RB; }

    // GM: the unit's mask tile `mk` (bf16, rows x, columns y), rows r0 .. r0 + IL - 1. Before the unit's `tile` calls.
    void mask(uint32_t mk, uint32_t r0) {
        mk0 = mk;
        for (uint32_t side = 0; side < 2; ++side) {
            uint32_t z = 0, m = 0;
            for (uint32_t il = 0; il < IL; ++il) {
                volatile tt_l1_ptr uint32_t* p =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(face_row(mk, r0 + il) + side * FB);
                const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
                const uint32_t w4 = p[4], w5 = p[5], w6 = p[6], w7 = p[7];
                if ((w0 & w1 & w2 & w3 & w4 & w5 & w6 & w7) == 0x3F803F80u) continue;
                if (((w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) & 0x7FFF7FFFu) == 0u) {
                    z |= 1u << il;
                    continue;
                }
                uint32_t n = 0;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t w = p[k];
                    n += ((w & 0x7FFFu) != 0) + (((w >> 16) & 0x7FFFu) != 0);
                }
                if (n == 0) z |= 1u << il;
                else if (n != 16) m |= 1u << il;
            }
            mzero[side] = z;
            mmix[side] = m;
        }
    }

    // `hold_cb`: IL 8 bfp8 only, HB bytes per output tile of every channel tile this core gathers.
    void init(uint32_t stage_cb, uint32_t hold_cb = 0, bool skip_stage = false) {
        constexpr uint32_t TILE_SLOTS = (B8 && IL == 8 && WPAIR > 0 && T1_WPAIR4_TILE > 0)
            ? (T1_WPAIR4_TILE > SLOTS ? SLOTS : T1_WPAIR4_TILE)
            : 0u;
#ifndef T1_DIRECT_L1
        if (!skip_stage) {
            constexpr uint32_t SN = (B8 && IL == 8 && WPAIR > 0)
                ? (TILE_SLOTS * 17u + (SLOTS - TILE_SLOTS) * 8u)
                : (NB == 32 ? 32 : 2 * NB);
            cb_reserve_back(stage_cb, SN);
            stage0 = get_write_ptr(stage_cb);
#if !defined(T1_DIRECT_L1) && !defined(T1_DIRECT_L1_B8) && (T1_GATH_WR == 1 || T1_GATH_WR == 2)
            const uint64_t local_stage = get_noc_addr(stage0);
            ncrisc_noc_write_set_state<false, true>(noc_index, write_reg_cmd_buf, local_stage, B8 ? RB8 : RB);
            ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 1);
#endif
        } else {
            stage0 = 0;
        }
#endif
        if constexpr (B8 && IL == 8) {
            if constexpr (!WPAIR || !T1_PAIR4 || TILE_SLOTS < SLOTS) {
                cb_reserve_back(hold_cb, 1);
                hold0 = get_write_ptr(hold_cb);
            } else {
                hold0 = 0;
            }
        }
        dirty[0] = dirty[1] = false;
        any_dirty = false;
        slot_dirty = 0;
        mk0 = 0;
    }

    void fini() {
#if !defined(T1_DIRECT_L1) && !defined(T1_DIRECT_L1_B8) && (T1_GATH_WR == 1 || T1_GATH_WR == 2)
        if (stage0) {
            ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0);
            ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
        }
#elif !defined(T1_DIRECT_L1) && T1_WPAIR_TRID
        noc_async_write_set_trid(0);
#endif
    }

    // Channel tile `page` (its first output tile, channel c = 0) of unit rows r0 .. r0 + IL - 1; `out` is a or b.
    // `slot`: this core's index of the channel tile, for the exponent hold (bfp8 IL 8). `masked` (GM): the tile is
    // one of `a`, which takes the mask.
    template <class Acc>
    void tile(uint32_t src_cb, const Acc& out, uint32_t page, uint32_t r0, uint32_t SS, uint32_t slot = 0,
              [[maybe_unused]] bool masked = false) {
        // Bits il whose left / right face row comes from the mask tile's zeros, and those fixed after the read.
        [[maybe_unused]] const uint32_t zl = GM && masked ? mzero[0] : 0, zr = GM && masked ? mzero[1] : 0;
        [[maybe_unused]] const uint32_t xl = GM && masked ? mmix[0] : 0, xr = GM && masked ? mmix[1] : 0;
        // The staged tile keeps the unit's rows where the output has them, so one write (IL >= 16) or one per
        // face pair column (IL = 8 or 4) moves them.
        [[maybe_unused]] const uint32_t off0 = IL == 32 ? 0 : (r0 >> 4) * 2 * FB + (r0 & 15) * RB;
        [[maybe_unused]] const uint32_t wlen = IL == 32 ? TB : (IL == 16 ? 2 * FB : IL * RB);
        T1P_INC(TILES);
        T1P_T(tw);
        cb_wait_front(src_cb, IL);
        T1P_ADD(WAIT_SRC, tw);
        const uint32_t src = get_read_ptr(src_cb);
#ifdef T1_DIRECT_L1
        // Both destinations are interleaved L1. Route each face row directly from
        // compute's channel-major tile to its final bank. A unit owns disjoint rows
        // of a page even when another core is writing the rest of that page.
        static_assert(!B8 && !GM && !SKIP);
        for (uint32_t c = 0; c < 32; ++c, page += SS) {
            const uint64_t dst = out.get_noc_addr(page);
            noc_async_write_one_packet_set_state<false>(dst, RB);
            for (uint32_t il = 0; il < IL; ++il) {
                const uint32_t s = face_row(src + il * TB, c);
                const uint32_t d = face_row(static_cast<uint32_t>(dst), r0 + il);
                noc_async_write_one_packet_with_state<false>(s, d);
                noc_async_write_one_packet_with_state<false>(s + FB, d + FB);
            }
        }
        // The program barriers at exit. Only local source reuse needs a flush here.
        noc_async_writes_flushed();
        cb_pop_front(src_cb, IL);
#elif defined(T1_DIRECT_L1_B8)
        if constexpr (B8 && IL == 16 && !(SKIP & 32)) {
            if constexpr (GM) if (masked && (xl | xr)) {
                for (uint32_t side = 0; side < 2; ++side) {
                    const uint32_t mm = side ? xr : xl;
                    if (!mm) continue;
                    for (uint32_t il = 0; il < IL; ++il) {
                        if (!(mm >> il & 1u)) continue;
                        volatile tt_l1_ptr uint16_t* m =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face_row(mk0, r0 + il) + side * FB);
                        uint8_t zidx[16];
                        uint32_t nz = 0;
                        for (uint32_t k = 0; k < 16; ++k)
                            if (!m[k]) zidx[nz++] = static_cast<uint8_t>(k);
                        for (uint32_t c = 0; c < 32; ++c) {
                            volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                                src + il * TB8 + EB + ((c >> 4) * 2 + side) * FB8 + (c & 15) * RB8);
                            for (uint32_t i = 0; i < nz; ++i) d[zidx[i]] = 0;
                        }
                    }
                }
                asm volatile("" ::: "memory");
            }
            const uint32_t eo = (r0 >> 4) * HB;
            const uint32_t mo_off = EB + (r0 >> 4) * 2 * FB8;
            // SWAR 4x4 exponent transpose into contiguous stage0[c * 32], then send 32 B exp packets.
            for (uint32_t c = 0; c < 32; c += 4) {
                const uint32_t bo = (c >> 4) * 32 + (c & 15);
                uint32_t* d0p = reinterpret_cast<uint32_t*>(stage0 + (c + 0) * HB);
                uint32_t* d1p = reinterpret_cast<uint32_t*>(stage0 + (c + 1) * HB);
                uint32_t* d2p = reinterpret_cast<uint32_t*>(stage0 + (c + 2) * HB);
                uint32_t* d3p = reinterpret_cast<uint32_t*>(stage0 + (c + 3) * HB);
                for (uint32_t side = 0; side < 2; ++side) {
                    const uint32_t so = bo + side * 16;
                    const uint32_t doff = side * 4;
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + so);
                    #pragma GCC unroll 4
                    for (uint32_t iq = 0; iq < 4; ++iq) {
                        const uint32_t* srow = sp + (iq * 4) * (TB8 / 4);
                        const uint32_t w0 = srow[0];
                        const uint32_t w1 = srow[TB8 / 4];
                        const uint32_t w2 = srow[2 * TB8 / 4];
                        const uint32_t w3 = srow[3 * TB8 / 4];
                        const uint32_t a0 = (w0 & 0x00FF00FFu) | ((w1 & 0x00FF00FFu) << 8);
                        const uint32_t a1 = ((w0 >> 8) & 0x00FF00FFu) | (w1 & 0xFF00FF00u);
                        const uint32_t b0 = (w2 & 0x00FF00FFu) | ((w3 & 0x00FF00FFu) << 8);
                        const uint32_t b1 = ((w2 >> 8) & 0x00FF00FFu) | (w3 & 0xFF00FF00u);
                        d0p[doff + iq] = (a0 & 0x0000FFFFu) | ((b0 & 0x0000FFFFu) << 16);
                        d1p[doff + iq] = (a1 & 0x0000FFFFu) | ((b1 & 0x0000FFFFu) << 16);
                        d2p[doff + iq] = (a0 >> 16) | (b0 & 0xFFFF0000u);
                        d3p[doff + iq] = (a1 >> 16) | (b1 & 0xFFFF0000u);
                    }
                }
                asm volatile("" ::: "memory");
                if constexpr (!(SKIP & 64) && !(SKIP & 2048) && !(SKIP & 4096)) {
                    for (uint32_t j = 0; j < 4; ++j) {
                        const uint64_t edst = out.get_noc_addr(page + (c + j) * SS, eo);
                        noc_async_write_one_packet(stage0 + (c + j) * HB, edst, HB);
                    }
                }
            }
            const bool has_z = GM && masked && ((zl | zr) != 0);
            if constexpr (!(SKIP & 64) && !(SKIP & 2048) && !(SKIP & 4096)) {
                for (uint32_t c = 0; c < 32; ++c, page += SS) {
                    const uint64_t dst = out.get_noc_addr(page);
                    noc_async_write_one_packet_set_state<false>(dst, RB8);
                    uint32_t s = src + EB + (c >> 4) * 2 * FB8 + (c & 15) * RB8;
                    uint32_t d = static_cast<uint32_t>(dst) + mo_off;
                    if (has_z) {
                        for (uint32_t il = 0; il < IL; ++il, s += TB8, d += RB8) {
                            const uint32_t mr = face_row(mk0, r0 + il);
                            noc_async_write_one_packet_with_state<false>(zl >> il & 1u ? mr : s, d);
                            noc_async_write_one_packet_with_state<false>(zr >> il & 1u ? mr + FB : s + FB8, d + FB8);
                        }
                    } else {
                        for (uint32_t il = 0; il < IL; ++il, s += TB8, d += RB8) {
                            noc_async_write_one_packet_with_state<false>(s, d);
                            noc_async_write_one_packet_with_state<false>(s + FB8, d + FB8);
                        }
                    }
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(src_cb, IL);
#else
#ifdef T1_DIRECT_L1_A
        if constexpr (!B8) if (masked) {
            // `a` is in interleaved L1: bypass local gather staging and send face rows directly to target L1 bank.
            if constexpr (GM && !(SKIP & 32)) {
                auto m32 = [](uint32_t mw) -> uint32_t {
                    return ((mw & 0xFFFFu) ? 0xFFFFu : 0u) | ((mw >> 16) ? 0xFFFF0000u : 0u);
                };
                for (uint32_t side = 0; side < 2 && (xl | xr); ++side)
                    for (uint32_t il = 0; il < IL; ++il) {
                        if (!((side ? xr : xl) >> il & 1u)) continue;
                        const uint32_t* mp =
                            reinterpret_cast<const uint32_t*>(face_row(mk0, r0 + il) + side * FB);
                        uint32_t mb[8], nz_idx[8], z_idx[8];
                        uint32_t nnz = 0, nz = 0;
                        for (uint32_t k = 0; k < 8; ++k) {
                            const uint32_t m = m32(mp[k]);
                            mb[k] = m;
                            if (m == 0) z_idx[nz++] = k;
                            else if (m != 0xFFFFFFFFu) nz_idx[nnz++] = k;
                        }
                        for (uint32_t c = 0; c < 32; ++c) {
                            uint32_t* sp =
                                reinterpret_cast<uint32_t*>(face_row(src + il * TB, c) + side * FB);
                            for (uint32_t i = 0; i < nnz; ++i) sp[nz_idx[i]] &= mb[nz_idx[i]];
                            for (uint32_t i = 0; i < nz; ++i) sp[z_idx[i]] = 0;
                        }
                    }
                asm volatile("" ::: "memory");
            }
            const uint32_t d_off0 = (r0 >> 4) * 2 * FB + (r0 & 15) * RB;
            const bool has_z = GM && ((zl | zr) != 0);
            for (uint32_t c = 0; c < 32; ++c, page += SS) {
                const uint64_t dst = out.get_noc_addr(page);
                noc_async_write_one_packet_set_state<false>(dst, RB);
                uint32_t s = src + (c >> 4) * 2 * FB + (c & 15) * RB;
                uint32_t d = static_cast<uint32_t>(dst) + d_off0;
                if constexpr (!(SKIP & 64) && !(SKIP & 2048)) {
                    if (has_z) {
                        for (uint32_t il = 0; il < IL; ++il, s += TB) {
                            if constexpr (IL == 32) d = face_row(static_cast<uint32_t>(dst), r0 + il);
                            const uint32_t mr = face_row(mk0, r0 + il);
                            noc_async_write_one_packet_with_state<false>(zl >> il & 1u ? mr : s, d);
                            noc_async_write_one_packet_with_state<false>(zr >> il & 1u ? mr + FB : s + FB, d + FB);
                            if constexpr (IL < 32) d += RB;
                        }
                    } else {
                        for (uint32_t il = 0; il < IL; ++il, s += TB) {
                            if constexpr (IL == 32) d = face_row(static_cast<uint32_t>(dst), r0 + il);
                            noc_async_write_one_packet_with_state<false>(s, d);
                            noc_async_write_one_packet_with_state<false>(s + FB, d + FB);
                            if constexpr (IL < 32) d += RB;
                        }
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(src_cb, IL);
            return;
        }
#endif
        [[maybe_unused]] const uint32_t page0 = page;
        [[maybe_unused]] const uint32_t hold = hold0 + slot * 32 * HB;
        [[maybe_unused]] const uint32_t hl = (r0 >> 3) & 1u;   // first or second item of the face pair
        if constexpr (B8 && IL == 8 && WPAIR > 0) {
            // Pair-combined mantissa hold (exact, bit-identical to base): stage_cb holds SLOTS * 32 * 512 B in
            // DRAM face-pair layout (face 0 rows 0..15 at +0, face 1 rows 0..15 at +256). hl == 0 gathers rows 0..7
            // and writes nothing; hl == 1 gathers rows 8..15 and writes 512 B mantissa + 32 B exponents per tile.
            // WPAIR == 1: batched writes + per-tile barrier/flush.
            // WPAIR == 2: interleaved mant+exp per tile + deferred flush at the next pair's hl == 0.
            // T1_PAIR4: all 4 items h=0..3 contiguous; hold stores 64 B/tile and writes 64 B exponents once at h==3.
            // T1_WPAIR4_TILE=K: first K slots hold full 1088 B bfp8 tiles in stage_cb and write 1088 B once at h==3.
            // T1_WPAIR_OP: 0 plain noc_async_write, 1 one_packet(+trid=0 when T1_GOUT_FL==2), 2 separate 512B/exp loops.
            static_assert(SLOTS > 0, "T1_WPAIR requires SLOTS > 0");
            constexpr uint32_t TILE_SLOTS = (T1_WPAIR4_TILE > 0)
                ? (T1_WPAIR4_TILE > SLOTS ? SLOTS : T1_WPAIR4_TILE)
                : 0u;
            static_assert(TILE_SLOTS == 0 || T1_PAIR4, "T1_WPAIR4_TILE requires T1_PAIR4=1");
            constexpr uint32_t EHB = T1_PAIR4 ? 2 * HB : HB;
            const uint32_t hq = (r0 >> 4) & 1u;
            const bool is_tile_slot = (TILE_SLOTS > 0) && (slot < TILE_SLOTS);
            const uint32_t m_stride = is_tile_slot ? TB8 : (2 * FB8);
            const uint32_t h_stride = is_tile_slot ? TB8 : EHB;
            const uint32_t hold_p4 = is_tile_slot
                ? (stage0 + slot * 32 * TB8)
                : (T1_PAIR4 ? (hold0 + (slot - TILE_SLOTS) * 32 * EHB) : hold);
            const bool need_flush = is_tile_slot ? (!hq && !hl) : !hl;
            const bool has_z_gath = GM && masked && ((zl | zr) != 0);
            if constexpr (T1_WPAIR_TRID) {
                static_assert(SLOTS <= 8, "T1_WPAIR_TRID uses trids 4..11 (max 8 slots)");
                if (need_flush && ((slot_dirty >> (slot & 7u)) & 1u)) {
                    T1P_T(tf);
                    noc_async_write_flushed_with_trid(4u + (slot & 7u));
                    slot_dirty &= static_cast<uint8_t>(~(1u << (slot & 7u)));
                    T1P_ADD(WR_FLUSH, tf);
                }
            } else if (need_flush && any_dirty) {
                T1P_T(tf);
#if T1_GOUT_FL == 2 || T1_GOUT_FL == 3 || T1_GOUT_FL == 4 || T1_GOUT_FL == 5
                noc_async_write_flushed_with_trid(0);
#else
                noc_async_writes_flushed();
#endif
                any_dirty = false;
                T1P_ADD(WR_FLUSH, tf);
            }
            T1P_T(tg);
            const uint32_t mslot = is_tile_slot
                ? (stage0 + slot * 32 * TB8 + EB + hq * (2 * FB8))
                : (stage0 + TILE_SLOTS * 32 * TB8 + (slot - TILE_SLOTS) * 32 * (2 * FB8));
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
            const uint64_t local_stage = get_noc_addr(stage0);
            if constexpr (!(SKIP & 32)) {
                ncrisc_noc_write_set_state<false, true>(noc_index, write_cmd_buf, local_stage, RB8);
                ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 1);
                ncrisc_noc_write_set_state<false, true>(noc_index, write_reg_cmd_buf, local_stage, RB8);
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 1);
            }
#elif T1_GATH_WR == 3
            // Direct BabyRISC 4-word L1 copy: zero NoC packets/cmdbuf stalls, overlaps with DRAM traffic.
#elif T1_GATH_WR == 0
            noc_async_read_one_packet_set_state(get_noc_addr(stage0), RB8);
#endif
            for (uint32_t c = 0; c < 32 && !(SKIP & 32); ++c) {
                const uint32_t st = mslot + c * m_stride;
                uint32_t s0 = src + EB + (c >> 4) * 2 * FB8 + (c & 15) * RB8;
                uint32_t d0 = st + hl * 8 * RB8;
                if (has_z_gath) {
                    for (uint32_t il = 0; il < 8; ++il, s0 += TB8, d0 += RB8) {
                        const uint32_t mr = face_row(mk0, r0 + il);
                        const uint32_t sl = (zl >> il & 1u) ? mr : s0;
                        const uint32_t sr = (zr >> il & 1u) ? mr + FB : s0 + FB8;
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_cmd_buf, sl, d0);
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_reg_cmd_buf, sr, d0 + FB8);
#elif T1_GATH_WR == 3
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sl);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sr);
                        const uint32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
                        const uint32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
                        volatile tt_l1_ptr uint32_t* q0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0);
                        volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0 + FB8);
                        q0[0] = a0; q0[1] = a1; q0[2] = a2; q0[3] = a3;
                        q1[0] = b0; q1[1] = b1; q1[2] = b2; q1[3] = b3;
#else
                        noc_async_read_one_packet_with_state(sl, d0);
                        noc_async_read_one_packet_with_state(sr, d0 + FB8);
#endif
                    }
                } else {
                    for (uint32_t il = 0; il < 8; ++il, s0 += TB8, d0 += RB8) {
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_cmd_buf, s0, d0);
                        ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                            noc_index, write_reg_cmd_buf, s0 + FB8, d0 + FB8);
#elif T1_GATH_WR == 3
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s0);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s0 + FB8);
                        const uint32_t a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
                        const uint32_t b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
                        volatile tt_l1_ptr uint32_t* q0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0);
                        volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d0 + FB8);
                        q0[0] = a0; q0[1] = a1; q0[2] = a2; q0[3] = a3;
                        q1[0] = b0; q1[1] = b1; q1[2] = b2; q1[3] = b3;
#else
                        noc_async_read_one_packet_with_state(s0, d0);
                        noc_async_read_one_packet_with_state(s0 + FB8, d0 + FB8);
#endif
                    }
                }
            }
            // Exponent 4x4 transpose overlapped with the in-flight local mantissa reads/writes.
            if constexpr (!(SKIP & 32)) {
                const uint32_t hq_off = T1_PAIR4 ? hq * HB : 0u;
#if T1_EXP_SWAR
                for (uint32_t side = 0; side < 2; ++side)
                    for (uint32_t c = 0; c < 32; c += 4) {
                        const uint32_t so = ((c >> 4) * 2 + side) * 16 + (c & 15);
                        const uint32_t doff = hq_off + side * 16 + hl * 8;
                        uint32_t* d0p = reinterpret_cast<uint32_t*>(hold_p4 + (c + 0) * h_stride + doff);
                        uint32_t* d1p = reinterpret_cast<uint32_t*>(hold_p4 + (c + 1) * h_stride + doff);
                        uint32_t* d2p = reinterpret_cast<uint32_t*>(hold_p4 + (c + 2) * h_stride + doff);
                        uint32_t* d3p = reinterpret_cast<uint32_t*>(hold_p4 + (c + 3) * h_stride + doff);
                        #pragma GCC unroll 2
                        for (uint32_t iq = 0; iq < 2; ++iq) {
                            const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + (iq * 4) * TB8 + so);
                            const uint32_t w0 = sp[0], w1 = sp[TB8 / 4], w2 = sp[2 * TB8 / 4], w3 = sp[3 * TB8 / 4];
                            const uint32_t a0 = (w0 & 0x00FF00FFu) | ((w1 & 0x00FF00FFu) << 8);
                            const uint32_t a1 = ((w0 >> 8) & 0x00FF00FFu) | (w1 & 0xFF00FF00u);
                            const uint32_t b0 = (w2 & 0x00FF00FFu) | ((w3 & 0x00FF00FFu) << 8);
                            const uint32_t b1 = ((w2 >> 8) & 0x00FF00FFu) | (w3 & 0xFF00FF00u);
                            d0p[iq] = (a0 & 0x0000FFFFu) | ((b0 & 0x0000FFFFu) << 16);
                            d1p[iq] = (a1 & 0x0000FFFFu) | ((b1 & 0x0000FFFFu) << 16);
                            d2p[iq] = (a0 >> 16) | (b0 & 0xFFFF0000u);
                            d3p[iq] = (a1 >> 16) | (b1 & 0xFFFF0000u);
                        }
                    }
                asm volatile("" ::: "memory");
#else
                for (uint32_t side = 0; side < 2; ++side)
                    for (uint32_t c = 0; c < 32; c += 4) {
                        const uint32_t so = ((c >> 4) * 2 + side) * 16 + (c & 15);
                        for (uint32_t i0 = 0; i0 < 8; i0 += 4) {
                            uint32_t w[4], o[4];
                            for (uint32_t k = 0; k < 4; ++k)
                                w[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + (i0 + k) * TB8 + so);
                            transpose4(w, o);
                            for (uint32_t j = 0; j < 4; ++j)
                                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                    hold_p4 + (c + j) * h_stride + hq_off + side * 16 + hl * 8 + i0) = o[j];
                        }
                    }
#endif
            }
            T1P_ADD(GATH, tg);
            T1P_T(tb);
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
            if constexpr (!(SKIP & 32)) {
                static_assert(noc_mode == DM_DEDICATED_NOC, "T1_GATH_WR requires DM_DEDICATED_NOC");
                constexpr uint32_t nw = 2u * 32u * 8u;
                noc_nonposted_writes_num_issued[noc_index] += nw;
                noc_nonposted_writes_acked[noc_index] += nw;
                if constexpr (T1_GATH_WR == 2) {
                    if (!hl && !(GM && (xl | xr))) noc_async_write_flushed_with_trid(1);
                    else noc_async_write_barrier_with_trid(1);
                } else {
                    noc_async_write_barrier_with_trid(1);
                }
                ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0);
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
            }
#elif T1_GATH_WR == 3
            if constexpr (!(SKIP & 32)) asm volatile("" ::: "memory");
#else
            noc_async_read_barrier();
#endif
            T1P_ADD(GATH_BAR, tb);
            T1P_T(tm);
            if constexpr (GM && !(SKIP & 32)) {
                for (uint32_t side = 0; side < 2 && (xl | xr); ++side)
                    for (uint32_t il = 0; il < 8; ++il) {
                        if (!((side ? xr : xl) >> il & 1u)) continue;
                        const uint32_t r = r0 + il;
                        volatile tt_l1_ptr uint16_t* m =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face_row(mk0, r) + side * FB);
                        for (uint32_t c = 0; c < 32; ++c) {
                            const uint32_t st = mslot + c * m_stride;
                            volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                                st + side * FB8 + (r & 15) * RB8);
                            for (uint32_t k = 0; k < 16; ++k)
                                if (!m[k]) d[k] = 0;
                        }
                    }
                asm volatile("" ::: "memory");
            }
            T1P_ADD(GATH, tm);
            if (hl && (!is_tile_slot || hq == 1)) {
                T1P_T(tw2);
                const bool do_out = !(SKIP & 64) && !(masked && (SKIP & 2048)) && !(!masked && (SKIP & 4096));
                if (do_out) {
                    if constexpr (T1_WPAIR_TRID) noc_async_write_set_trid(4u + (slot & 7u));
                    auto wr_pkt = [](uint32_t s, uint64_t d, uint32_t len) {
#if T1_WPAIR_OP >= 1
#if (T1_GOUT_FL == 2 || T1_GOUT_FL == 3 || T1_GOUT_FL == 4 || T1_GOUT_FL == 5) && !T1_WPAIR_TRID
                        noc_async_write_one_packet_with_trid(s, d, len, 0);
#else
                        noc_async_write_one_packet(s, d, len);
#endif
#else
                        noc_async_write(s, d, len);
#endif
                    };
                    if (is_tile_slot) {
                        for (uint32_t c = 0; c < 32; ++c, page += SS)
                            wr_pkt(hold_p4 + c * TB8, out.get_noc_addr(page), TB8);
                    } else {
                        const uint32_t mo = EB + hq * (2 * FB8);
                        const uint32_t eo = T1_PAIR4 ? 0u : hq * HB;
                        const bool do_exp = !(SKIP & 65536) && (!T1_PAIR4 || hq == 1);
                        if constexpr (WPAIR == 2 && T1_WPAIR_OP != 2) {
                            for (uint32_t c = 0; c < 32; ++c, page += SS) {
                                const uint64_t dst = out.get_noc_addr(page);
                                wr_pkt(mslot + c * (2 * FB8), dst + mo, 2 * FB8);
                                if (do_exp) wr_pkt(hold_p4 + c * EHB, dst + eo, EHB);
                            }
                        } else {
                            for (uint32_t c = 0; c < 32; ++c, page += SS)
                                wr_pkt(mslot + c * (2 * FB8), out.get_noc_addr(page, mo), 2 * FB8);
                            if (do_exp)
                                for (uint32_t c = 0; c < 32; ++c)
                                    wr_pkt(hold_p4 + c * EHB, out.get_noc_addr(page0 + c * SS, eo), EHB);
                        }
                    }
                    if constexpr (T1_WPAIR_TRID) {
                        noc_async_write_set_trid(0);
                        slot_dirty |= static_cast<uint8_t>(1u << (slot & 7u));
                    }
                    any_dirty = true;
                }
                T1P_ADD(WR_ISSUE, tw2);
                if constexpr (WPAIR == 1) {
                    T1P_T(tz);
                    if constexpr (T1WFL) noc_async_writes_flushed();
                    else noc_async_write_barrier();
                    T1P_ADD(WR_BAR, tz);
                    any_dirty = false;
                }
            }
            cb_pop_front(src_cb, IL);
            return;
        }
        T1P_T(th);
        if constexpr (B8 && IL == 8 && !(SKIP & 32)) {
            // Exponent byte of source tile il, row c, face side: ((c / 16) * 2 + side) * 16 + c % 16. Held at
            // hold[c][side * 16 + hl * 8 + il], the face row (r0 + il) % 16 of output tile c.
            for (uint32_t side = 0; side < 2; ++side)
                for (uint32_t c = 0; c < 32; c += 4) {
                    const uint32_t so = ((c >> 4) * 2 + side) * 16 + (c & 15);
                    for (uint32_t i0 = 0; i0 < 8; i0 += 4) {
                        uint32_t w[4], o[4];
                        for (uint32_t k = 0; k < 4; ++k)
                            w[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + (i0 + k) * TB8 + so);
                        transpose4(w, o);
                        for (uint32_t j = 0; j < 4; ++j)
                            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                hold + (c + j) * HB + side * 16 + hl * 8 + i0) = o[j];
                    }
                }
        }
        T1P_ADD(GATH, th);
        // Per tile: any other read on this core's NOC (reader.cpp's z pages) reprograms the read command buffer.
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
        [[maybe_unused]] const uint64_t local_stage = get_noc_addr(stage0);
        if constexpr (!(SKIP & 32)) {
            ncrisc_noc_write_set_state<false, true>(noc_index, write_reg_cmd_buf, local_stage, B8 ? RB8 : RB);
            ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 1);
        }
#else
        noc_async_read_one_packet_set_state(get_noc_addr(stage0), B8 ? RB8 : RB);
#endif
        const bool has_z_gath = GM && masked && ((zl | zr) != 0);
        for (uint32_t c0 = 0; c0 < 32; c0 += NB) {
            const uint32_t grp = (c0 / NB) & 1u;
            const uint32_t gbase = stage0 + grp * NB * SB;
            T1P_T(tf);
            if (dirty[grp]) noc_async_writes_flushed();
            T1P_ADD(WR_FLUSH, tf);
            T1P_T(tg);
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
            if constexpr (!(SKIP & 32)) {
                ncrisc_noc_write_set_state<false, true>(noc_index, write_cmd_buf, local_stage, B8 ? RB8 : RB);
                ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 1);
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 1);
            }
#endif
            for (uint32_t j = 0; j < NB && !(SKIP & 32); ++j) {
                const uint32_t c = c0 + j;
                const uint32_t st = gbase + j * SB;
                // source row c of tile il: face (c >> 4) * 2 (+1 for the right half), face row c & 15
                if constexpr (B8) {
                    uint32_t s0 = src + EB + (c >> 4) * 2 * FB8 + (c & 15) * RB8;
                    uint32_t d0 = st + EB + (r0 >> 4) * 2 * FB8 + (r0 & 15) * RB8;
                    if (has_z_gath) {
                        for (uint32_t il = 0; il < IL; ++il, s0 += TB8) {
                            if constexpr (IL == 32) {
                                const uint32_t r = r0 + il;
                                d0 = st + EB + (r >> 4) * 2 * FB8 + (r & 15) * RB8;
                            }
                            const uint32_t mr = face_row(mk0, r0 + il);
                            const uint32_t sl = (zl >> il & 1u) ? mr : s0;
                            const uint32_t sr = (zr >> il & 1u) ? mr + FB : s0 + FB8;
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, sl, d0);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_reg_cmd_buf, sr, d0 + FB8);
#else
                            noc_async_read_one_packet_with_state(sl, d0);
                            noc_async_read_one_packet_with_state(sr, d0 + FB8);
#endif
                            if constexpr (IL < 32) d0 += RB8;
                        }
                    } else {
                        for (uint32_t il = 0; il < IL; ++il, s0 += TB8) {
                            if constexpr (IL == 32) {
                                const uint32_t r = r0 + il;
                                d0 = st + EB + (r >> 4) * 2 * FB8 + (r & 15) * RB8;
                            }
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, s0, d0);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_reg_cmd_buf, s0 + FB8, d0 + FB8);
#else
                            noc_async_read_one_packet_with_state(s0, d0);
                            noc_async_read_one_packet_with_state(s0 + FB8, d0 + FB8);
#endif
                            if constexpr (IL < 32) d0 += RB8;
                        }
                    }
                } else {
                    // destination row r0 + il, the same face arithmetic
                    uint32_t s0 = src + (c >> 4) * 2 * FB + (c & 15) * RB;
                    uint32_t d0 = st + off0;
                    if (has_z_gath) {
                        for (uint32_t il = 0; il < IL; ++il, s0 += TB) {
                            if constexpr (IL == 32) d0 = face_row(st, r0 + il);
                            const uint32_t mr = face_row(mk0, r0 + il);
                            const uint32_t sl = (zl >> il & 1u) ? mr : s0;
                            const uint32_t sr = (zr >> il & 1u) ? mr + FB : s0 + FB;
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, sl, d0);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_reg_cmd_buf, sr, d0 + FB);
#else
                            noc_async_read_one_packet_with_state(sl, d0);
                            noc_async_read_one_packet_with_state(sr, d0 + FB);
#endif
                            if constexpr (IL < 32) d0 += RB;
                        }
                    } else {
                        for (uint32_t il = 0; il < IL; ++il, s0 += TB) {
                            if constexpr (IL == 32) d0 = face_row(st, r0 + il);
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, s0, d0);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_reg_cmd_buf, s0 + FB, d0 + FB);
#else
                            noc_async_read_one_packet_with_state(s0, d0);
                            noc_async_read_one_packet_with_state(s0 + FB, d0 + FB);
#endif
                            if constexpr (IL < 32) d0 += RB;
                        }
                    }
                }
            }
            // IL 16 / IL 32 bfp8 exponents: overlapped with in-flight mantissa writes.
            // IL 16 uses non-volatile SWAR 4x4 byte transpose writing contiguous uint32_t per output tile
            // (cuts T1 b8_aL_bD_il16_lf 864.8 -> 753.8 us, -111 us/call, bit-identical to transpose4).
            if constexpr (B8 && IL >= 16 && !(SKIP & 32)) {
                if constexpr (IL == 16 && (NB & 3u) == 0u) {
                    const uint32_t ro_base = (r0 >> 4) * 32;
                    for (uint32_t j = 0; j < NB; j += 4) {
                        const uint32_t c = c0 + j;
                        const uint32_t bo = (c >> 4) * 32 + (c & 15);
                        uint32_t* d0p = reinterpret_cast<uint32_t*>(gbase + (j + 0) * SB + ro_base);
                        uint32_t* d1p = reinterpret_cast<uint32_t*>(gbase + (j + 1) * SB + ro_base);
                        uint32_t* d2p = reinterpret_cast<uint32_t*>(gbase + (j + 2) * SB + ro_base);
                        uint32_t* d3p = reinterpret_cast<uint32_t*>(gbase + (j + 3) * SB + ro_base);
                        for (uint32_t side = 0; side < 2; ++side) {
                            const uint32_t so = bo + side * 16;
                            const uint32_t doff = side * 4;
                            for (uint32_t iq = 0; iq < 4; ++iq) {
                                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + (iq * 4) * TB8 + so);
                                const uint32_t w0 = sp[0], w1 = sp[TB8 / 4], w2 = sp[2 * TB8 / 4], w3 = sp[3 * TB8 / 4];
                                const uint32_t a0 = (w0 & 0x00FF00FFu) | ((w1 & 0x00FF00FFu) << 8);
                                const uint32_t a1 = ((w0 >> 8) & 0x00FF00FFu) | (w1 & 0xFF00FF00u);
                                const uint32_t b0 = (w2 & 0x00FF00FFu) | ((w3 & 0x00FF00FFu) << 8);
                                const uint32_t b1 = ((w2 >> 8) & 0x00FF00FFu) | (w3 & 0xFF00FF00u);
                                d0p[doff + iq] = (a0 & 0x0000FFFFu) | ((b0 & 0x0000FFFFu) << 16);
                                d1p[doff + iq] = (a1 & 0x0000FFFFu) | ((b1 & 0x0000FFFFu) << 16);
                                d2p[doff + iq] = (a0 >> 16) | (b0 & 0xFFFF0000u);
                                d3p[doff + iq] = (a1 >> 16) | (b1 & 0xFFFF0000u);
                            }
                        }
                    }
                    asm volatile("" ::: "memory");
                } else if constexpr ((NB & 3u) == 0u) {
#if T1_EXP_SWAR
                    for (uint32_t j = 0; j < NB; j += 4) {
                        const uint32_t c = c0 + j;
                        const uint32_t bo = (c >> 4) * 32 + (c & 15);
                        uint32_t* d0p = reinterpret_cast<uint32_t*>(gbase + (j + 0) * SB);
                        uint32_t* d1p = reinterpret_cast<uint32_t*>(gbase + (j + 1) * SB);
                        uint32_t* d2p = reinterpret_cast<uint32_t*>(gbase + (j + 2) * SB);
                        uint32_t* d3p = reinterpret_cast<uint32_t*>(gbase + (j + 3) * SB);
                        for (uint32_t side = 0; side < 2; ++side) {
                            const uint32_t so = bo + side * 16;
                            for (uint32_t iq = 0; iq < IL / 4; ++iq) {
                                const uint32_t i0 = iq * 4;
                                const uint32_t r = r0 + i0;
                                const uint32_t ewi = (((r >> 4) * 2 + side) * 16 + (r & 15)) >> 2;
                                const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + i0 * TB8 + so);
                                const uint32_t w0 = sp[0], w1 = sp[TB8 / 4], w2 = sp[2 * TB8 / 4], w3 = sp[3 * TB8 / 4];
                                const uint32_t a0 = (w0 & 0x00FF00FFu) | ((w1 & 0x00FF00FFu) << 8);
                                const uint32_t a1 = ((w0 >> 8) & 0x00FF00FFu) | (w1 & 0xFF00FF00u);
                                const uint32_t b0 = (w2 & 0x00FF00FFu) | ((w3 & 0x00FF00FFu) << 8);
                                const uint32_t b1 = ((w2 >> 8) & 0x00FF00FFu) | (w3 & 0xFF00FF00u);
                                d0p[ewi] = (a0 & 0x0000FFFFu) | ((b0 & 0x0000FFFFu) << 16);
                                d1p[ewi] = (a1 & 0x0000FFFFu) | ((b1 & 0x0000FFFFu) << 16);
                                d2p[ewi] = (a0 >> 16) | (b0 & 0xFFFF0000u);
                                d3p[ewi] = (a1 >> 16) | (b1 & 0xFFFF0000u);
                            }
                        }
                    }
                    asm volatile("" ::: "memory");
#else
                    for (uint32_t j = 0; j < NB; j += 4) {
                        const uint32_t c = c0 + j;
                        for (uint32_t side = 0; side < 2; ++side) {
                            const uint32_t so = ((c >> 4) * 2 + side) * 16 + (c & 15);
                            for (uint32_t i0 = 0; i0 < IL; i0 += 4) {
                                uint32_t w[4], o[4];
                                for (uint32_t k = 0; k < 4; ++k)
                                    w[k] = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + (i0 + k) * TB8 + so);
                                transpose4(w, o);
                                const uint32_t r = r0 + i0;
                                const uint32_t eo = ((r >> 4) * 2 + side) * 16 + (r & 15);
                                for (uint32_t m = 0; m < 4; ++m)
                                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gbase + (j + m) * SB + eo) = o[m];
                            }
                        }
                    }
#endif
                } else {
                    // NB < 4 (e.g. GIN_MOVE_NB == 2 on ESMFold2 c_z 256): byte-wise copy as pre-6d1e8cb905.
                    volatile tt_l1_ptr uint8_t* se = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
                    for (uint32_t j = 0; j < NB; ++j) {
                        const uint32_t c = c0 + j;
                        const uint32_t sf = (c >> 4) * 2, sr = c & 15;
                        volatile tt_l1_ptr uint8_t* de = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(gbase + j * SB);
                        for (uint32_t il = 0; il < IL; ++il) {
                            const uint32_t r = r0 + il;
                            const uint32_t df = (r >> 4) * 2, dr = r & 15;
                            de[df * 16 + dr] = se[il * TB8 + sf * 16 + sr];
                            de[(df + 1) * 16 + dr] = se[il * TB8 + (sf + 1) * 16 + sr];
                        }
                    }
                }
            }
            T1P_ADD(GATH, tg);
            T1P_T(tb);
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
            if constexpr (!(SKIP & 32)) {
                static_assert(noc_mode == DM_DEDICATED_NOC, "T1_GATH_WR requires DM_DEDICATED_NOC");
                constexpr uint32_t nw = 2u * NB * IL;
                noc_nonposted_writes_num_issued[noc_index] += nw;
                noc_nonposted_writes_acked[noc_index] += nw;
                noc_async_write_barrier_with_trid(1);
                ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0);
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
            }
#else
            noc_async_read_barrier();
#endif
            T1P_ADD(GATH_BAR, tb);
            T1P_T(tm);
            if constexpr (GM && !(SKIP & 32)) {
                auto m32 = [](uint32_t mw) -> uint32_t {
                    return ((mw & 0x7FFFu) ? 0xFFFFu : 0u) | (((mw >> 16) & 0x7FFFu) ? 0xFFFF0000u : 0u);
                };
                for (uint32_t side = 0; side < 2 && (xl | xr); ++side)
                    for (uint32_t il = 0; il < IL; ++il) {
                        if (!((side ? xr : xl) >> il & 1u)) continue;
                        const uint32_t r = r0 + il;
                        if constexpr (B8) {
                            volatile tt_l1_ptr uint16_t* m =
                                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(face_row(mk0, r) + side * FB);
                            for (uint32_t j = 0; j < NB; ++j) {
                                const uint32_t st = gbase + j * SB;
                                volatile tt_l1_ptr uint8_t* d = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(
                                    st + EB + ((r >> 4) * 2 + side) * FB8 + (r & 15) * RB8);
                                for (uint32_t k = 0; k < 16; ++k)
                                    if (!m[k]) d[k] = 0;
                            }
                        } else {
                            const uint32_t* mp =
                                reinterpret_cast<const uint32_t*>(face_row(mk0, r) + side * FB);
                            uint32_t mb[8], nz_idx[8], z_idx[8];
                            uint32_t nnz = 0, nz = 0;
                            for (uint32_t k = 0; k < 8; ++k) {
                                const uint32_t m = m32(mp[k]);
                                mb[k] = m;
                                if (m == 0u) z_idx[nz++] = k;
                                else if (m != 0xFFFFFFFFu) nz_idx[nnz++] = k;
                            }
                            for (uint32_t j = 0; j < NB; ++j) {
                                const uint32_t st = gbase + j * SB;
                                uint32_t* d = reinterpret_cast<uint32_t*>(face_row(st, r) + side * FB);
                                for (uint32_t i = 0; i < nnz; ++i) d[nz_idx[i]] &= mb[nz_idx[i]];
                                for (uint32_t i = 0; i < nz; ++i) d[z_idx[i]] = 0u;
                            }
                        }
                    }
                asm volatile("" ::: "memory");
            }
            T1P_ADD(GATH, tm);
            T1P_T(tw2);
            const bool do_out = !(SKIP & 64) && !(masked && (SKIP & 2048)) && !(!masked && (SKIP & 4096));
            if (do_out) {
                for (uint32_t j = 0; j < NB; ++j, page += SS) {
                    const uint32_t st = gbase + j * SB;
                    if constexpr (B8 && IL == 8 && (SKIP & 16384)) {
                        // Write-pattern probe (bench-only, wrong bytes): the pair's second item writes both faces'
                        // 16 rows as one 512 B write and the first writes nothing; times pair-combined writes.
                        const uint32_t mo = EB + (r0 >> 4) * 2 * FB8;
                        if (hl) noc_async_write(st + mo, out.get_noc_addr(page, mo), 2 * FB8);
                    } else if constexpr (B8 && IL == 8 && (SKIP & 32768)) {
                        // Write-pattern probe (bench-only, wrong bytes): the pair's second item writes the whole
                        // 1088 B tile, exponents included, and the first nothing; times whole-tile writes.
                        if (hl) noc_async_write(st, out.get_noc_addr(page), TB8);
                    } else if constexpr (B8 && IL == 8 && (SKIP & 131072)) {
                        // Write-pattern probe (bench-only, wrong bytes): one 1088 B whole-tile write per 4 items
                        // (h == 3), matching real DRAM bytes of whole-tile writes.
                        if (r0 == 24) noc_async_write(st, out.get_noc_addr(page), TB8);
                    } else if constexpr (B8 && IL == 8) {
                        const uint32_t off = EB + (r0 >> 4) * 2 * FB8 + (r0 & 15) * RB8;
                        const uint64_t dst = out.get_noc_addr(page, off);
                        noc_async_write(st + off, dst, 8 * RB8);
                        noc_async_write(st + off + FB8, dst + FB8, 8 * RB8);
                    } else if constexpr (B8 && IL == 16) {
                        // Two whole faces: 32 exponent bytes (32 B aligned) and their 512 mantissa bytes.
                        const uint32_t eo = (r0 >> 4) * HB, mo = EB + (r0 >> 4) * 2 * FB8;
                        noc_async_write(st + eo, out.get_noc_addr(page, eo), HB);
                        noc_async_write(st + mo, out.get_noc_addr(page, mo), 2 * FB8);
                    } else if constexpr (B8) {
#if T1_IL32_ONE_PKT
                        noc_async_write_one_packet(st, out.get_noc_addr(page), TB8);
#else
                        noc_async_write(st, out.get_noc_addr(page), TB8);
#endif
                    } else {
                        const uint64_t dst = out.get_noc_addr(page, off0);
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                        if constexpr (IL < 16) {
                            noc_async_write_one_packet_set_state<false>(dst, wlen);
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, st + off0, static_cast<uint32_t>(dst));
                            ncrisc_noc_write_with_state<noc_mode, false, false, true>(
                                noc_index, write_cmd_buf, st + off0 + FB, static_cast<uint32_t>(dst) + FB);
                        } else {
                            noc_async_write(st + off0, dst, wlen);
                        }
#else
                        noc_async_write(st + off0, dst, wlen);
                        if constexpr (IL < 16) noc_async_write(st + off0 + FB, dst + FB, wlen);
#endif
                    }
                }
#if T1_GATH_WR == 1 || T1_GATH_WR == 2
                if constexpr (!B8 && IL < 16) {
                    noc_nonposted_writes_num_issued[noc_index] += 2u * NB;
                    noc_nonposted_writes_acked[noc_index] += 2u * NB;
                }
#endif
            } else {
                page += NB * SS;
            }
            dirty[grp] = true;
            T1P_ADD(WR_ISSUE, tw2);
        }
        T1P_T(te);
        if constexpr (B8 && IL == 8 && !(SKIP & 64) && !(SKIP & 32768) && !(SKIP & 131072)) {
            if (hl)   // the pair's second item: both items' exponents, 32 B a tile
                for (uint32_t c = 0; c < 32; ++c)
                    noc_async_write(hold + c * HB, out.get_noc_addr(page0 + c * SS, (r0 >> 4) * HB), HB);
        }
        T1P_ADD(WR_ISSUE, te);
        T1P_T(tz);
        if constexpr (T1WFL) noc_async_writes_flushed();
        else noc_async_write_barrier();
        T1P_ADD(WR_BAR, tz);
        dirty[0] = dirty[1] = false;
        cb_pop_front(src_cb, IL);
#endif
    }
};

}  // namespace t1_gather
