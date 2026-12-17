// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// T1's gather of one [a | b] channel tile: the IL tiles at the front of `src_cb` (compute's il order) moved face row
// by face row into the [B, C, S, S] tiles of a or b, NB output tiles per read barrier through a 2 * NB tile staging
// CB, then written to DRAM. writer.cpp runs it for every channel tile, or under T1SPLIT for the odd ones while
// reader.cpp runs it for the even ones from its own CBs: the tiles land in the same bytes either way.
// SKIP: the ABL bits 32 (gather) and 64 (writes) of writer.cpp (ABL itself is a macro there). B8: bfp8 a / b, at IL 32
// (whole tiles) or IL 8. A bfp8 tile keeps one exponent byte per face row, so an 8-row item owns 8 of a face's 16
// exponent bytes, which DRAM cannot take alone (16 B write alignment). At IL 8 the item order pairs the two items of a
// face pair (T1PAIR, unit.hpp), the first leaves its exponent bytes in a hold CB, and the second writes them for both:
// 32 B a tile at offset (r0 / 16) * 32. Mantissas go as 128 B rows like bf16's 256 B.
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

template <uint32_t NB, uint32_t IL, uint32_t SKIP, bool B8, bool GM = false>
struct Gather {
    static_assert(!B8 || IL == 32 || IL == 8, "bfp8 gathers whole tiles or paired 8-row items");
    static constexpr uint32_t SB = B8 ? TB8 : TB;   // staged tile stride
    uint32_t stage0, hold0;
    bool dirty[2];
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
                uint32_t n = 0;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t w = p[k];
                    n += ((w & 0xFFFFu) != 0) + ((w >> 16) != 0);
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
#ifndef T1_DIRECT_L1
        if (!skip_stage) {
            constexpr uint32_t SN = NB == 32 ? 32 : 2 * NB;
            cb_reserve_back(stage_cb, SN);
            stage0 = get_write_ptr(stage_cb);
#if defined(T1_GATH_WR) && T1_GATH_WR >= 3
            if constexpr (!B8) {
                constexpr bool POSTED = (T1_GATH_WR == 3);
                const uint64_t local_stage = get_noc_addr(stage0);
                ncrisc_noc_write_set_state<POSTED, true>(noc_index, write_reg_cmd_buf, local_stage, RB);
                if constexpr (!POSTED) {
                    ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 1);
                }
            }
#endif
        } else {
            stage0 = 0;
        }
#endif
        if constexpr (B8 && IL == 8) {
            cb_reserve_back(hold_cb, 1);
            hold0 = get_write_ptr(hold_cb);
        }
        dirty[0] = dirty[1] = false;
        mk0 = 0;
    }

    void fini() {
#if !defined(T1_DIRECT_L1) && defined(T1_GATH_WR) && T1_GATH_WR == 4
        if constexpr (!B8) {
            if (stage0) {
                ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
            }
        }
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
        cb_wait_front(src_cb, IL);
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
#else
#ifdef T1_DIRECT_L1_A
        if (masked) {
            // `a` is in interleaved L1: bypass local gather staging and send face rows directly to target L1 bank.
            static_assert(!B8);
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
#ifdef T1_GATH_CPU
        // RISC-V unrolled 32-bit L1-to-L1 gather: zero NOC traffic during gather, full overlap with
        // async NOC writes of the opposite staging buffer, and inline 0/1 mask folding.
        static_assert(!B8);
        auto m32 = [](uint32_t mw) -> uint32_t {
            return ((mw & 0xFFFFu) ? 0xFFFFu : 0u) | ((mw >> 16) ? 0xFFFF0000u : 0u);
        };
        for (uint32_t c0 = 0; c0 < 32; c0 += NB) {
            const uint32_t grp = (c0 / NB) & 1u;
            const uint32_t gbase = stage0 + grp * NB * TB;
            if (dirty[grp]) noc_async_writes_flushed();
            for (uint32_t j = 0; j < NB && !(SKIP & 32); ++j) {
                const uint32_t c = c0 + j;
                const uint32_t st = gbase + j * TB;
                uint32_t s_addr = src + (c >> 4) * 2 * FB + (c & 15) * RB;
                uint32_t d_addr = st + off0;
                for (uint32_t il = 0; il < IL; ++il, s_addr += TB) {
                    if constexpr (IL == 32) d_addr = face_row(st, r0 + il);
                    // Left face (32 B)
                    {
                        uint32_t* dl = reinterpret_cast<uint32_t*>(d_addr);
                        if constexpr (GM) {
                            if ((zl >> il) & 1u) {
                                dl[0] = 0; dl[1] = 0; dl[2] = 0; dl[3] = 0;
                                dl[4] = 0; dl[5] = 0; dl[6] = 0; dl[7] = 0;
                            } else {
                                const uint32_t* sl = reinterpret_cast<const uint32_t*>(s_addr);
                                uint32_t v0 = sl[0], v1 = sl[1], v2 = sl[2], v3 = sl[3];
                                uint32_t v4 = sl[4], v5 = sl[5], v6 = sl[6], v7 = sl[7];
                                if (__builtin_expect((xl >> il) & 1u, 0)) {
                                    const uint32_t* mp = reinterpret_cast<const uint32_t*>(face_row(mk0, r0 + il));
                                    v0 &= m32(mp[0]); v1 &= m32(mp[1]); v2 &= m32(mp[2]); v3 &= m32(mp[3]);
                                    v4 &= m32(mp[4]); v5 &= m32(mp[5]); v6 &= m32(mp[6]); v7 &= m32(mp[7]);
                                }
                                dl[0] = v0; dl[1] = v1; dl[2] = v2; dl[3] = v3;
                                dl[4] = v4; dl[5] = v5; dl[6] = v6; dl[7] = v7;
                            }
                        } else {
                            const uint32_t* sl = reinterpret_cast<const uint32_t*>(s_addr);
                            uint32_t v0 = sl[0], v1 = sl[1], v2 = sl[2], v3 = sl[3];
                            uint32_t v4 = sl[4], v5 = sl[5], v6 = sl[6], v7 = sl[7];
                            dl[0] = v0; dl[1] = v1; dl[2] = v2; dl[3] = v3;
                            dl[4] = v4; dl[5] = v5; dl[6] = v6; dl[7] = v7;
                        }
                    }
                    // Right face (32 B)
                    {
                        uint32_t* dr = reinterpret_cast<uint32_t*>(d_addr + FB);
                        if constexpr (GM) {
                            if ((zr >> il) & 1u) {
                                dr[0] = 0; dr[1] = 0; dr[2] = 0; dr[3] = 0;
                                dr[4] = 0; dr[5] = 0; dr[6] = 0; dr[7] = 0;
                            } else {
                                const uint32_t* sr = reinterpret_cast<const uint32_t*>(s_addr + FB);
                                uint32_t v0 = sr[0], v1 = sr[1], v2 = sr[2], v3 = sr[3];
                                uint32_t v4 = sr[4], v5 = sr[5], v6 = sr[6], v7 = sr[7];
                                if (__builtin_expect((xr >> il) & 1u, 0)) {
                                    const uint32_t* mp = reinterpret_cast<const uint32_t*>(face_row(mk0, r0 + il) + FB);
                                    v0 &= m32(mp[0]); v1 &= m32(mp[1]); v2 &= m32(mp[2]); v3 &= m32(mp[3]);
                                    v4 &= m32(mp[4]); v5 &= m32(mp[5]); v6 &= m32(mp[6]); v7 &= m32(mp[7]);
                                }
                                dr[0] = v0; dr[1] = v1; dr[2] = v2; dr[3] = v3;
                                dr[4] = v4; dr[5] = v5; dr[6] = v6; dr[7] = v7;
                            }
                        } else {
                            const uint32_t* sr = reinterpret_cast<const uint32_t*>(s_addr + FB);
                            uint32_t v0 = sr[0], v1 = sr[1], v2 = sr[2], v3 = sr[3];
                            uint32_t v4 = sr[4], v5 = sr[5], v6 = sr[6], v7 = sr[7];
                            dr[0] = v0; dr[1] = v1; dr[2] = v2; dr[3] = v3;
                            dr[4] = v4; dr[5] = v5; dr[6] = v6; dr[7] = v7;
                        }
                    }
                    if constexpr (IL < 32) d_addr += RB;
                }
            }
            asm volatile("" ::: "memory");
            for (uint32_t j = 0; j < NB; ++j, page += SS) {
                if constexpr (SKIP & 64) continue;
                if (masked && (SKIP & 2048)) continue;
                if (!masked && (SKIP & 4096)) continue;
                const uint32_t st = gbase + j * TB;
                const uint64_t dst = out.get_noc_addr(page, off0);
                noc_async_write(st + off0, dst, wlen);
                if constexpr (IL < 16) noc_async_write(st + off0 + FB, dst + FB, wlen);
            }
            dirty[grp] = true;
        }
        if constexpr (T1WFL) noc_async_writes_flushed();
        else noc_async_write_barrier();
        dirty[0] = dirty[1] = false;
        cb_pop_front(src_cb, IL);
        return;
#endif
        [[maybe_unused]] const uint32_t page0 = page;
        [[maybe_unused]] const uint32_t hold = hold0 + slot * 32 * HB;
        [[maybe_unused]] const uint32_t hl = (r0 >> 3) & 1u;   // first or second item of the face pair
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
        // Per tile: any other read on this core's NOC (reader.cpp's z pages) reprograms the read command buffer.
#ifdef T1_GATH_WR
        const uint64_t local_stage = get_noc_addr(stage0);
#else
        noc_async_read_one_packet_set_state(get_noc_addr(stage0), B8 ? RB8 : RB);
#endif
        const bool has_z_gath = GM && masked && ((zl | zr) != 0);
        for (uint32_t c0 = 0; c0 < 32; c0 += NB) {
            const uint32_t grp = (c0 / NB) & 1u;
            const uint32_t gbase = stage0 + grp * NB * SB;
            if (dirty[grp]) noc_async_writes_flushed();
#ifdef T1_GATH_WR
#if T1_GATH_WR == 2
            noc_async_write_set_trid(1);
            noc_async_write_one_packet_set_state<false>(local_stage, B8 ? RB8 : RB);
#elif T1_GATH_WR == 1
            noc_async_write_one_packet_set_state<false>(local_stage, B8 ? RB8 : RB);
#elif T1_GATH_WR >= 3
            if constexpr (!B8 && !(SKIP & 32)) {
                constexpr bool POSTED = (T1_GATH_WR == 3);
                ncrisc_noc_write_set_state<POSTED, true>(noc_index, write_cmd_buf, local_stage, RB);
                if constexpr (!POSTED) {
                    ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 1);
                }
            } else if constexpr (B8 && !(SKIP & 32)) {
                noc_async_write_one_packet_set_state<false>(local_stage, RB8);
            }
#endif
#endif
            [[maybe_unused]] uint32_t last_s = 0, last_d = 0;
            for (uint32_t j = 0; j < NB && !(SKIP & 32); ++j) {
                const uint32_t c = c0 + j;
                const uint32_t st = gbase + j * SB;
                // source row c of tile il: face (c >> 4) * 2 (+1 for the right half), face row c & 15
                if constexpr (B8 && IL == 8) {
                    const uint32_t s0 = src + EB + (c >> 4) * 2 * FB8 + (c & 15) * RB8;
                    for (uint32_t il = 0; il < 8; ++il) {
                        const uint32_t r = r0 + il;
                        const uint32_t d0 = st + EB + (r >> 4) * 2 * FB8 + (r & 15) * RB8;
                        const uint32_t mr = face_row(mk0, r);
                        noc_async_read_one_packet_with_state(zl >> il & 1u ? mr : s0 + il * TB8, d0);
                        noc_async_read_one_packet_with_state(zr >> il & 1u ? mr + FB : s0 + il * TB8 + FB8, d0 + FB8);
                    }
                } else if constexpr (B8) {
                    const uint32_t sf = (c >> 4) * 2, sr = c & 15;
                    volatile tt_l1_ptr uint8_t* se = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(src);
                    volatile tt_l1_ptr uint8_t* de = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(st);
                    for (uint32_t il = 0; il < 32; ++il) {
                        const uint32_t df = (il >> 4) * 2, dr = il & 15;
                        const uint32_t s0 = src + il * TB8 + EB + sf * FB8 + sr * RB8;
                        const uint32_t d0 = st + EB + df * FB8 + dr * RB8;
                        const uint32_t mr = face_row(mk0, il);
                        noc_async_read_one_packet_with_state(zl >> il & 1u ? mr : s0, d0);
                        noc_async_read_one_packet_with_state(zr >> il & 1u ? mr + FB : s0 + FB8, d0 + FB8);
                        de[df * 16 + dr] = se[il * TB8 + sf * 16 + sr];
                        de[(df + 1) * 16 + dr] = se[il * TB8 + (sf + 1) * 16 + sr];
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
#if defined(T1_GATH_WR) && T1_GATH_WR >= 3
                            constexpr bool POSTED = (T1_GATH_WR == 3);
                            ncrisc_noc_write_with_state<noc_mode, POSTED, false, true>(
                                noc_index, write_cmd_buf, sl, d0);
                            ncrisc_noc_write_with_state<noc_mode, POSTED, false, true>(
                                noc_index, write_reg_cmd_buf, sr, d0 + FB);
                            last_s = sr; last_d = d0 + FB;
#elif defined(T1_GATH_WR)
                            noc_async_write_one_packet_with_state<false>(sl, d0);
                            noc_async_write_one_packet_with_state<false>(sr, d0 + FB);
#else
                            noc_async_read_one_packet_with_state(sl, d0);
                            noc_async_read_one_packet_with_state(sr, d0 + FB);
#endif
                            if constexpr (IL < 32) d0 += RB;
                        }
                    } else {
                        for (uint32_t il = 0; il < IL; ++il, s0 += TB) {
                            if constexpr (IL == 32) d0 = face_row(st, r0 + il);
#if defined(T1_GATH_WR) && T1_GATH_WR >= 3
                            constexpr bool POSTED = (T1_GATH_WR == 3);
                            ncrisc_noc_write_with_state<noc_mode, POSTED, false, true>(
                                noc_index, write_cmd_buf, s0, d0);
                            ncrisc_noc_write_with_state<noc_mode, POSTED, false, true>(
                                noc_index, write_reg_cmd_buf, s0 + FB, d0 + FB);
                            last_s = s0 + FB; last_d = d0 + FB;
#elif defined(T1_GATH_WR)
                            noc_async_write_one_packet_with_state<false>(s0, d0);
                            noc_async_write_one_packet_with_state<false>(s0 + FB, d0 + FB);
#else
                            noc_async_read_one_packet_with_state(s0, d0);
                            noc_async_read_one_packet_with_state(s0 + FB, d0 + FB);
#endif
                            if constexpr (IL < 32) d0 += RB;
                        }
                    }
                }
            }
#if defined(T1_GATH_WR) && T1_GATH_WR == 3
            if constexpr (!B8 && !(SKIP & 32)) {
                while (!noc_cmd_buf_ready(noc_index, write_cmd_buf));
                while (!noc_cmd_buf_ready(noc_index, write_reg_cmd_buf));
                if constexpr (noc_mode == DM_DEDICATED_NOC) {
                    noc_posted_writes_num_issued[noc_index] += 2u * NB * IL;
                }
                noc_async_write_set_trid(1);
                noc_async_write_one_packet_set_state<false>(local_stage, RB);
                noc_async_write_one_packet_with_state<false>(last_s, last_d);
                noc_async_write_barrier_with_trid(1);
                noc_async_write_set_trid(0);
            }
#elif defined(T1_GATH_WR) && T1_GATH_WR == 4
            if constexpr (!B8 && !(SKIP & 32)) {
                constexpr uint32_t nw = 2u * NB * IL;
                if constexpr (noc_mode == DM_DEDICATED_NOC) {
                    noc_nonposted_writes_num_issued[noc_index] += nw;
                    noc_nonposted_writes_acked[noc_index] += nw;
                }
                noc_async_write_barrier_with_trid(1);
                ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0);
            }
#elif defined(T1_GATH_WR)
#if T1_GATH_WR == 2
            noc_async_write_barrier_with_trid(1);
            noc_async_write_set_trid(0);
#else
            noc_async_write_barrier();
#endif
#else
            noc_async_read_barrier();
#ifdef T1_WR_PACE
            if (c0 > 0) noc_async_write_barrier();
#endif
#endif
            if constexpr (GM && !(SKIP & 32)) {
                auto m32 = [](uint32_t mw) -> uint32_t {
                    return ((mw & 0xFFFFu) ? 0xFFFFu : 0u) | ((mw >> 16) ? 0xFFFF0000u : 0u);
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
                            uint32_t mb[8];
                            for (uint32_t k = 0; k < 8; ++k) mb[k] = m32(mp[k]);
                            for (uint32_t j = 0; j < NB; ++j) {
                                const uint32_t st = gbase + j * SB;
                                uint32_t* d = reinterpret_cast<uint32_t*>(face_row(st, r) + side * FB);
                                d[0] &= mb[0]; d[1] &= mb[1]; d[2] &= mb[2]; d[3] &= mb[3];
                                d[4] &= mb[4]; d[5] &= mb[5]; d[6] &= mb[6]; d[7] &= mb[7];
                            }
                        }
                    }
                asm volatile("" ::: "memory");
            }
            const bool do_out = !(SKIP & 64) && !(masked && (SKIP & 2048)) && !(!masked && (SKIP & 4096));
            if (do_out) {
                for (uint32_t j = 0; j < NB; ++j, page += SS) {
                    const uint32_t st = gbase + j * SB;
                    if constexpr (B8 && IL == 8) {
                        const uint32_t off = EB + (r0 >> 4) * 2 * FB8 + (r0 & 15) * RB8;
                        const uint64_t dst = out.get_noc_addr(page, off);
                        noc_async_write(st + off, dst, 8 * RB8);
                        noc_async_write(st + off + FB8, dst + FB8, 8 * RB8);
                    } else if constexpr (B8) {
                        noc_async_write(st, out.get_noc_addr(page), TB8);
                    } else {
                        const uint64_t dst = out.get_noc_addr(page, off0);
#if defined(T1_GATH_WR) && T1_GATH_WR >= 3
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
#if defined(T1_GATH_WR) && T1_GATH_WR >= 3
                if constexpr (!B8 && IL < 16 && noc_mode == DM_DEDICATED_NOC) {
                    noc_nonposted_writes_num_issued[noc_index] += 2u * NB;
                    noc_nonposted_writes_acked[noc_index] += 2u * NB;
                }
#endif
            } else {
                page += NB * SS;
            }
            dirty[grp] = true;
        }
        if constexpr (B8 && IL == 8 && !(SKIP & 64)) {
            if (hl)   // the pair's second item: both items' exponents, 32 B a tile
                for (uint32_t c = 0; c < 32; ++c)
                    noc_async_write(hold + c * HB, out.get_noc_addr(page0 + c * SS, (r0 >> 4) * HB), HB);
        }
        if constexpr (T1WFL) noc_async_writes_flushed();
        else noc_async_write_barrier();
        dirty[0] = dirty[1] = false;
        cb_pop_front(src_cb, IL);
#endif
    }
};

}  // namespace t1_gather
