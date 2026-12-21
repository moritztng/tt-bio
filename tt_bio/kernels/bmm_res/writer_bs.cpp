// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res balanced-NOC split-B writer (NCRISC/NOC 1): loads columns [NB0, NT) of b[c] into cb_b1 (c_3)
// and drains out[c] from cb_out (c_16) in contiguous row order. Preloads b1[first] and overlaps b1[u+1]
// with draining out[u] (cb_b1 is depth 2).
// Optional defines (all off by default):
//   BRES_BS_OVLP  interleave b1[u+1] non-blocking reads across rows of drain_out(u) instead of stalling before row 0
//   BRES_BS_M2N2  drain 2x2 output subblocks ((r,n),(r,n+1),(r+1,n),(r+1,n+1)) matching compute_bs BRES_BS_M2N2
//   BRES_BS_OUT_BATCH  with BRES_BS_M2N2 and even out_depth >= 4, flush+pop cb_out once per 2*NT tiles (2 rows)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_u = get_arg_val<uint32_t>(2);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TB = get_compile_time_arg_val(3);
    constexpr uint32_t NB0 = get_compile_time_arg_val(4);
    constexpr uint32_t NB1 = NT - NB0;
    constexpr uint32_t W = get_compile_time_arg_val(5);
    constexpr uint32_t cb_b1 = 3, cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto so = TensorAccessor(o_args, out_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t to = get_tile_size(cb_out);
    const uint32_t tb = get_tile_size(cb_b1);
    constexpr uint32_t CH = MT * NT;
    constexpr uint32_t B1_TILES = KT * NB1;

    if (count == 0 && tail_rc == 0) {
        return;
    }

    auto load_b1 = [&](uint32_t u) {
        if constexpr (NB1 > 0) {
            const uint32_t c = u;
            const uint32_t rot = (c + 4) & 7;
            cb_reserve_back(cb_b1, B1_TILES);
            const uint32_t w0 = get_write_ptr(cb_b1);
#ifndef BRES_NO_B
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
            uint32_t issued = 0;
#endif
            if constexpr (TB) {
                const uint32_t rn = rot % NB1;
                for (uint32_t ni = 0; ni < NB1; ++ni) {
                    const uint32_t lo = ni + rn < NB1 ? ni + rn : ni + rn - NB1;
                    const uint32_t n = NB0 + lo;
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(c * KT * NT + n * KT + k, sb, w0 + (k * NB1 + lo) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            issued = 0;
                        }
#endif
                    }
                }
            } else {
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    for (uint32_t lo = 0; lo < NB1; ++lo) {
                        const uint32_t n = NB0 + lo;
                        noc_async_read_page(c * KT * NT + k * NT + n, sb, w0 + (k * NB1 + lo) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            issued = 0;
                        }
#endif
                    }
                }
            }
#endif
            noc_async_read_barrier();
            cb_push_back(cb_b1, B1_TILES);
        }
    };

    auto drain_out = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u, row0 = c * MT;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
#ifdef BRES_ROW_ROT
        const uint32_t r_rot = (c & 7) % rc;
#endif
#ifdef BRES_BS_M2N2
#ifdef BRES_BS_TAIL_MN
        auto write_m2n2_blk = [&](uint32_t ra, uint32_t rb, uint32_t rn, uint32_t n, uint32_t cn, uint32_t rd) {
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
            const uint32_t q00 = ra * NT + n + rot;
            noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
            if (cn == 2) {
                const uint32_t q01 = ra * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
            }
            if (rn == 2) {
                const uint32_t q10 = rb * NT + n + rot;
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + cn * to);
                if (cn == 2) {
                    const uint32_t q11 = rb * NT + n + 1 + rot;
                    noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
                }
            }
#else
            noc_async_write_page((row0 + ra) * NT + n, so, rd);
            if (cn == 2) {
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
            }
            if (rn == 2) {
                noc_async_write_page((row0 + rb) * NT + n, so, rd + cn * to);
                if (cn == 2) {
                    noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
                }
            }
#endif
#endif
        };
#endif
#ifdef BRES_BS_OUT_BATCH
#ifdef BRES_BS_TAIL_MN
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            const uint32_t rn = (rc - ri >= 2) ? 2 : 1;
            const uint32_t batch_tiles = rn * NT;
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            const uint32_t rd_base = get_read_ptr(cb_out);
            uint32_t off_t = 0;
            for (uint32_t n = 0; n < NT; n += 2) {
                const uint32_t cn = (NT - n >= 2) ? 2 : 1;
                const uint32_t blk = rn * cn;
                cb_wait_front(cb_out, off_t + blk);
                write_m2n2_blk(ra, rb, rn, n, cn, rd_base + off_t * to);
                off_t += blk;
            }
#ifndef BRES_NO_WRITE
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_out, batch_tiles);
        }
#else
        const uint32_t batch_tiles = 2 * NT;
        for (uint32_t ri = 0; ri < rc; ri += 2) {
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            const uint32_t rd_base = get_read_ptr(cb_out);
            uint32_t off_t = 0;
            for (uint32_t n = 0; n < NT; n += 2, off_t += 4) {
                cb_wait_front(cb_out, off_t + 4);
                const uint32_t rd = rd_base + off_t * to;
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
                const uint32_t q00 = ra * NT + n + rot;
                const uint32_t q01 = ra * NT + n + 1 + rot;
                const uint32_t q10 = rb * NT + n + rot;
                const uint32_t q11 = rb * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + 2 * to);
                noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
#else
                noc_async_write_page((row0 + ra) * NT + n, so, rd);
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
                noc_async_write_page((row0 + rb) * NT + n, so, rd + 2 * to);
                noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
#endif
#endif
            }
#ifndef BRES_NO_WRITE
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_out, batch_tiles);
        }
#endif
#else
#ifdef BRES_BS_TAIL_MN
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            const uint32_t rn = (rc - ri >= 2) ? 2 : 1;
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            for (uint32_t n = 0; n < NT; n += 2) {
                const uint32_t cn = (NT - n >= 2) ? 2 : 1;
                const uint32_t blk = rn * cn;
                cb_wait_front(cb_out, blk);
                write_m2n2_blk(ra, rb, rn, n, cn, get_read_ptr(cb_out));
#ifndef BRES_NO_WRITE
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, blk);
            }
        }
#else
        for (uint32_t ri = 0; ri < rc; ri += 2) {
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            for (uint32_t n = 0; n < NT; n += 2) {
                cb_wait_front(cb_out, 4);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
                const uint32_t q00 = ra * NT + n + rot;
                const uint32_t q01 = ra * NT + n + 1 + rot;
                const uint32_t q10 = rb * NT + n + rot;
                const uint32_t q11 = rb * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + 2 * to);
                noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
#else
                noc_async_write_page((row0 + ra) * NT + n, so, rd);
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
                noc_async_write_page((row0 + rb) * NT + n, so, rd + 2 * to);
                noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
#endif
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, 4);
            }
        }
#endif
#endif
#else
        for (uint32_t ri = 0; ri < rc; ++ri) {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t r = r0 + off;
#else
            const uint32_t r = r0 + ri;
#endif
            for (uint32_t n = 0; n < NT; n += W) {
                cb_wait_front(cb_out, W);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
                for (uint32_t i = 0; i < W; ++i, rd += to) {
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n + i + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd);
#else
                    noc_async_write_page((row0 + r) * NT + n + i, so, rd);
#endif
                }
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, W);
            }
        }
#endif
    };

#ifdef BRES_BS_OVLP
    auto drain_out_and_load_b1 = [&](uint32_t u, uint32_t r0, uint32_t rc, bool has_next, uint32_t next_u) {
        if constexpr (NB1 == 0) {
            drain_out(u, r0, rc);
            return;
        } else {
        if (!has_next) {
            drain_out(u, r0, rc);
            return;
        }
        const uint32_t c_next = next_u;
        const uint32_t b_rot = (c_next + 4) & 7;
        const uint32_t rn_or_rk = TB ? (b_rot % NB1) : (b_rot % KT);
        cb_reserve_back(cb_b1, B1_TILES);
        const uint32_t bw0 = get_write_ptr(cb_b1);
        uint32_t bi = 0, bj = 0;
#ifndef BRES_NO_B
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
        uint32_t b_issued = 0;
#endif
        const uint32_t b_per_step = (B1_TILES + rc - 1) / rc;
        auto issue_b1 = [&](uint32_t lim) {
            uint32_t cnt = 0;
            if constexpr (TB) {
                while (bi < NB1 && cnt < lim) {
                    const uint32_t lo = bi + rn_or_rk < NB1 ? bi + rn_or_rk : bi + rn_or_rk - NB1;
                    const uint32_t n = NB0 + lo;
                    noc_async_read_page(c_next * KT * NT + n * KT + bj, sb, bw0 + (bj * NB1 + lo) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                    if (++b_issued == BRES_B_PACE) {
                        noc_async_read_barrier();
                        b_issued = 0;
                    }
#endif
                    if (++bj == KT) {
                        bj = 0;
                        ++bi;
                    }
                    ++cnt;
                }
            } else {
                while (bi < KT && cnt < lim) {
                    const uint32_t k = bi + rn_or_rk < KT ? bi + rn_or_rk : bi + rn_or_rk - KT;
                    const uint32_t n = NB0 + bj;
                    noc_async_read_page(c_next * KT * NT + k * NT + n, sb, bw0 + (k * NB1 + bj) * tb);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                    if (++b_issued == BRES_B_PACE) {
                        noc_async_read_barrier();
                        b_issued = 0;
                    }
#endif
                    if (++bj == NB1) {
                        bj = 0;
                        ++bi;
                    }
                    ++cnt;
                }
            }
        };
#else
        auto issue_b1 = [&](uint32_t) {};
#endif
        const uint32_t c = u, row0 = c * MT;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
#ifdef BRES_ROW_ROT
        const uint32_t r_rot = (c & 7) % rc;
#endif
#ifdef BRES_BS_M2N2
#ifdef BRES_BS_TAIL_MN
        auto write_m2n2_blk = [&](uint32_t ra, uint32_t rb, uint32_t rn, uint32_t n, uint32_t cn, uint32_t rd) {
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
            const uint32_t q00 = ra * NT + n + rot;
            noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
            if (cn == 2) {
                const uint32_t q01 = ra * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
            }
            if (rn == 2) {
                const uint32_t q10 = rb * NT + n + rot;
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + cn * to);
                if (cn == 2) {
                    const uint32_t q11 = rb * NT + n + 1 + rot;
                    noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
                }
            }
#else
            noc_async_write_page((row0 + ra) * NT + n, so, rd);
            if (cn == 2) {
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
            }
            if (rn == 2) {
                noc_async_write_page((row0 + rb) * NT + n, so, rd + cn * to);
                if (cn == 2) {
                    noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
                }
            }
#endif
#endif
        };
#endif
#ifdef BRES_BS_OUT_BATCH
#ifdef BRES_BS_TAIL_MN
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            const uint32_t rn = (rc - ri >= 2) ? 2 : 1;
            const uint32_t batch_tiles = rn * NT;
            issue_b1(rn * b_per_step);
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            const uint32_t rd_base = get_read_ptr(cb_out);
            uint32_t off_t = 0;
            for (uint32_t n = 0; n < NT; n += 2) {
                const uint32_t cn = (NT - n >= 2) ? 2 : 1;
                const uint32_t blk = rn * cn;
                cb_wait_front(cb_out, off_t + blk);
                write_m2n2_blk(ra, rb, rn, n, cn, rd_base + off_t * to);
                off_t += blk;
            }
#ifndef BRES_NO_WRITE
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_out, batch_tiles);
        }
#else
        const uint32_t batch_tiles = 2 * NT;
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            issue_b1(2 * b_per_step);
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            const uint32_t rd_base = get_read_ptr(cb_out);
            uint32_t off_t = 0;
            for (uint32_t n = 0; n < NT; n += 2, off_t += 4) {
                cb_wait_front(cb_out, off_t + 4);
                const uint32_t rd = rd_base + off_t * to;
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
                const uint32_t q00 = ra * NT + n + rot;
                const uint32_t q01 = ra * NT + n + 1 + rot;
                const uint32_t q10 = rb * NT + n + rot;
                const uint32_t q11 = rb * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + 2 * to);
                noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
#else
                noc_async_write_page((row0 + ra) * NT + n, so, rd);
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
                noc_async_write_page((row0 + rb) * NT + n, so, rd + 2 * to);
                noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
#endif
#endif
            }
#ifndef BRES_NO_WRITE
            noc_async_writes_flushed();
#endif
            cb_pop_front(cb_out, batch_tiles);
        }
#endif
#else
#ifdef BRES_BS_TAIL_MN
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            const uint32_t rn = (rc - ri >= 2) ? 2 : 1;
            issue_b1(rn * b_per_step);
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            for (uint32_t n = 0; n < NT; n += 2) {
                const uint32_t cn = (NT - n >= 2) ? 2 : 1;
                const uint32_t blk = rn * cn;
                cb_wait_front(cb_out, blk);
                write_m2n2_blk(ra, rb, rn, n, cn, get_read_ptr(cb_out));
#ifndef BRES_NO_WRITE
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, blk);
            }
        }
#else
        for (uint32_t ri = 0; ri < rc; ri += 2) {
            issue_b1(2 * b_per_step);
#ifdef BRES_ROW_ROT
            const uint32_t off0 = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t off1 = ri + 1 + r_rot < rc ? ri + 1 + r_rot : ri + 1 + r_rot - rc;
            const uint32_t ra = r0 + off0, rb = r0 + off1;
#else
            const uint32_t ra = r0 + ri, rb = r0 + ri + 1;
#endif
            for (uint32_t n = 0; n < NT; n += 2) {
                cb_wait_front(cb_out, 4);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
#ifdef BRES_ROT
                const uint32_t q00 = ra * NT + n + rot;
                const uint32_t q01 = ra * NT + n + 1 + rot;
                const uint32_t q10 = rb * NT + n + rot;
                const uint32_t q11 = rb * NT + n + 1 + rot;
                noc_async_write_page(row0 * NT + (q00 < CH ? q00 : q00 - CH), so, rd);
                noc_async_write_page(row0 * NT + (q01 < CH ? q01 : q01 - CH), so, rd + to);
                noc_async_write_page(row0 * NT + (q10 < CH ? q10 : q10 - CH), so, rd + 2 * to);
                noc_async_write_page(row0 * NT + (q11 < CH ? q11 : q11 - CH), so, rd + 3 * to);
#else
                noc_async_write_page((row0 + ra) * NT + n, so, rd);
                noc_async_write_page((row0 + ra) * NT + n + 1, so, rd + to);
                noc_async_write_page((row0 + rb) * NT + n, so, rd + 2 * to);
                noc_async_write_page((row0 + rb) * NT + n + 1, so, rd + 3 * to);
#endif
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, 4);
            }
        }
#endif
#endif
#else
        for (uint32_t ri = 0; ri < rc; ++ri) {
            issue_b1(b_per_step);
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t r = r0 + off;
#else
            const uint32_t r = r0 + ri;
#endif
            for (uint32_t n = 0; n < NT; n += W) {
                cb_wait_front(cb_out, W);
                uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
                for (uint32_t i = 0; i < W; ++i, rd += to) {
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n + i + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd);
#else
                    noc_async_write_page((row0 + r) * NT + n + i, so, rd);
#endif
                }
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, W);
            }
        }
#endif
        issue_b1(B1_TILES);
        noc_async_read_barrier();
        cb_push_back(cb_b1, B1_TILES);
        }
    };

    if (count > 0) {
        load_b1(first);
        for (uint32_t u = first; u < first + count; ++u) {
            if (u + 1 < first + count) {
                drain_out_and_load_b1(u, 0, MT, true, u + 1);
            } else if (tail_rc > 0) {
                drain_out_and_load_b1(u, 0, MT, true, tail_u);
            } else {
                drain_out(u, 0, MT);
            }
        }
        if (tail_rc > 0) {
            drain_out(tail_u, tail_r0, tail_rc);
        }
    } else if (tail_rc > 0) {
        load_b1(tail_u);
        drain_out(tail_u, tail_r0, tail_rc);
    }
#else
    if (count > 0) {
        load_b1(first);
        for (uint32_t u = first; u < first + count; ++u) {
            if (u + 1 < first + count) {
                load_b1(u + 1);
            } else if (tail_rc > 0) {
                load_b1(tail_u);
            }
            drain_out(u, 0, MT);
        }
        if (tail_rc > 0) {
            drain_out(tail_u, tail_r0, tail_rc);
        }
    } else if (tail_rc > 0) {
        load_b1(tail_u);
        drain_out(tail_u, tail_r0, tail_rc);
    }
#endif
    noc_async_write_barrier();
}
