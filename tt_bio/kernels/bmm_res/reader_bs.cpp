// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res balanced-NOC split-B reader (BRISC/NOC 0): loads columns [0, NB0) of b[c] into cb_b0 (c_1)
// and streams a[c] into cb_a (c_0) / cb_a_raw (c_2 when TA). Writer (NCRISC/NOC 1) loads columns [NB0, NT)
// of b[c] into cb_b1 (c_3) while draining out[c], balancing DRAM traffic across both NOCs.
// Optional defines (all off by default):
//   BRES_BS_A_CHUNK=<R>   stream R rows per barrier/push in non-bulk mode (or per-R-row push in bulk mode)
//   BRES_BS_A_FIRST       load a[u] before b0[u] so compute can transpose a[u] while b0/b1 arrive
//   BRES_BS_A_HALF_B0=<H> with TA+BRES_A_BULK, load a[0..H), push, load b0[u], then load a[H..rc) and push
//   BRES_BS_A_ROT         rotate k reads in non-bulk load_a by (c & 7) % KT to spread DRAM banks
//   BRES_BS_B0_OVLP       preload b0[first] and overlap b0[u+1] with compute/drain after load_a(u) (cb_b0 depth >= 2)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_u = get_arg_val<uint32_t>(2);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);
    constexpr uint32_t NB0 = get_compile_time_arg_val(5);
    constexpr uint32_t cb_a = TA ? 2 : 0, cb_b0 = 1;
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t ta = get_tile_size(cb_a), tb = get_tile_size(cb_b0);
    constexpr uint32_t B0_TILES = KT * NB0;

    auto load_b0 = [&](uint32_t u) {
        if constexpr (NB0 > 0) {
            const uint32_t c = u;
            const uint32_t rot = c & 7;
            cb_reserve_back(cb_b0, B0_TILES);
            const uint32_t w0 = get_write_ptr(cb_b0);
#ifndef BRES_NO_B
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
            uint32_t issued = 0;
#endif
            if constexpr (TB) {
                const uint32_t rn = rot % NB0;
                for (uint32_t ni = 0; ni < NB0; ++ni) {
                    const uint32_t n = ni + rn < NB0 ? ni + rn : ni + rn - NB0;
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(c * KT * NT + n * KT + k, sb, w0 + (k * NB0 + n) * tb);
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
                    for (uint32_t n = 0; n < NB0; ++n) {
                        noc_async_read_page(c * KT * NT + k * NT + n, sb, w0 + (k * NB0 + n) * tb);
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
            cb_push_back(cb_b0, B0_TILES);
        }
    };

    auto load_a = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u;
        const uint32_t rot = c & 7;
#ifdef BRES_ROW_ROT
        const uint32_t r_rot = rot % rc;
#endif
        auto row_at = [&](uint32_t ri) -> uint32_t {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            return r0 + off;
#else
            return r0 + ri;
#endif
        };
#ifdef BRES_A_BULK
        const uint32_t a_tiles = rc * KT;
        cb_reserve_back(cb_a, a_tiles);
        const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
        uint32_t a_issued = 0;
#endif
        const uint32_t rk = rot % KT;
        if constexpr (TA) {
#if defined(BRES_BS_A_CHUNK) && BRES_BS_A_CHUNK > 1
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += BRES_BS_A_CHUNK) {
                const uint32_t cr = (rc - ri0 < BRES_BS_A_CHUNK) ? (rc - ri0) : BRES_BS_A_CHUNK;
                for (uint32_t dr = 0; dr < cr; ++dr) {
                    const uint32_t r = row_at(ri0 + dr);
                    for (uint32_t ki = 0; ki < KT; ++ki) {
                        const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                        noc_async_read_page(c * MT * KT + k * MT + r, sa, w0 + ((ri0 + dr) * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                        if (++a_issued == BRES_A_PACE) {
                            noc_async_read_barrier();
                            a_issued = 0;
                        }
#endif
                    }
                }
                noc_async_read_barrier();
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                a_issued = 0;
#endif
                cb_push_back(cb_a, cr * KT);
            }
            return;
#else
            for (uint32_t ki = 0; ki < KT; ++ki) {
                const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                for (uint32_t ri = 0; ri < rc; ++ri) {
                    const uint32_t r = row_at(ri);
                    noc_async_read_page(c * MT * KT + k * MT + r, sa, w0 + (ri * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                    if (++a_issued == BRES_A_PACE) {
                        noc_async_read_barrier();
                        a_issued = 0;
                    }
#endif
                }
            }
#endif
        } else {
#if defined(BRES_BS_A_CHUNK) && BRES_BS_A_CHUNK > 1
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += BRES_BS_A_CHUNK) {
                const uint32_t cr = (rc - ri0 < BRES_BS_A_CHUNK) ? (rc - ri0) : BRES_BS_A_CHUNK;
                for (uint32_t dr = 0; dr < cr; ++dr) {
                    const uint32_t r = row_at(ri0 + dr);
                    for (uint32_t ki = 0; ki < KT; ++ki) {
                        const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                        noc_async_read_page(c * MT * KT + r * KT + k, sa, w0 + ((ri0 + dr) * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                        if (++a_issued == BRES_A_PACE) {
                            noc_async_read_barrier();
                            a_issued = 0;
                        }
#endif
                    }
                }
                noc_async_read_barrier();
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                a_issued = 0;
#endif
                cb_push_back(cb_a, cr * KT);
            }
            return;
#else
            for (uint32_t ri = 0; ri < rc; ++ri) {
                const uint32_t r = row_at(ri);
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    noc_async_read_page(c * MT * KT + r * KT + k, sa, w0 + (ri * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                    if (++a_issued == BRES_A_PACE) {
                        noc_async_read_barrier();
                        a_issued = 0;
                    }
#endif
                }
            }
#endif
        }
#endif
        noc_async_read_barrier();
        cb_push_back(cb_a, a_tiles);
#else
#if defined(BRES_BS_A_CHUNK) && BRES_BS_A_CHUNK > 1
        for (uint32_t ri0 = 0; ri0 < rc; ri0 += BRES_BS_A_CHUNK) {
            const uint32_t cr = (rc - ri0 < BRES_BS_A_CHUNK) ? (rc - ri0) : BRES_BS_A_CHUNK;
            cb_reserve_back(cb_a, cr * KT);
            uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A
#ifdef BRES_BS_A_ROT
            const uint32_t rk = rot % KT;
            for (uint32_t dr = 0; dr < cr; ++dr) {
                const uint32_t r = row_at(ri0 + dr);
                const uint32_t rw = w + dr * KT * ta;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, rw + k * ta);
                }
            }
#else
            for (uint32_t dr = 0; dr < cr; ++dr) {
                const uint32_t r = row_at(ri0 + dr);
                for (uint32_t k = 0; k < KT; ++k, w += ta) {
                    noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
                }
            }
#endif
#endif
            noc_async_read_barrier();
            cb_push_back(cb_a, cr * KT);
        }
#else
        for (uint32_t ri = 0; ri < rc; ++ri) {
            const uint32_t r = row_at(ri);
            cb_reserve_back(cb_a, KT);
            uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A
#ifdef BRES_BS_A_ROT
            const uint32_t rk = rot % KT;
            for (uint32_t ki = 0; ki < KT; ++ki) {
                const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w + k * ta);
            }
#else
            for (uint32_t k = 0; k < KT; ++k, w += ta) {
                noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
            }
#endif
#endif
            noc_async_read_barrier();
            cb_push_back(cb_a, KT);
        }
#endif
#if defined(BRES_BS_TR_PAD) && defined(BRES_BS_TR_ROWS)
        if constexpr (!TA && BRES_BS_TR_ROWS > 1) {
            const uint32_t rem_r = rc % BRES_BS_TR_ROWS;
            if (rem_r != 0) {
                const uint32_t pad = (BRES_BS_TR_ROWS - rem_r) * KT;
                cb_reserve_back(cb_a, pad);
                cb_push_back(cb_a, pad);
            }
        }
#endif
#endif
    };

#if defined(BRES_BS_A_HALF_B0) && BRES_BS_A_HALF_B0 > 0 && defined(BRES_A_BULK)
    auto load_a_range = [&](uint32_t u, uint32_t r0, uint32_t rc, uint32_t ri_start, uint32_t ri_end) {
        const uint32_t cnt = ri_end - ri_start;
        if (cnt == 0) {
            return;
        }
        const uint32_t c = u;
        const uint32_t rot = c & 7;
#ifdef BRES_ROW_ROT
        const uint32_t r_rot = rot % rc;
#endif
        auto row_at = [&](uint32_t ri) -> uint32_t {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            return r0 + off;
#else
            return r0 + ri;
#endif
        };
        cb_reserve_back(cb_a, cnt * KT);
        const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
        uint32_t a_issued = 0;
#endif
        const uint32_t rk = rot % KT;
#if defined(BRES_BS_A_CHUNK) && BRES_BS_A_CHUNK > 1
        for (uint32_t ri0 = ri_start; ri0 < ri_end; ri0 += BRES_BS_A_CHUNK) {
            const uint32_t cr = (ri_end - ri0 < BRES_BS_A_CHUNK) ? (ri_end - ri0) : BRES_BS_A_CHUNK;
            for (uint32_t dr = 0; dr < cr; ++dr) {
                const uint32_t ri = ri0 + dr;
                const uint32_t r = row_at(ri);
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    noc_async_read_page(c * MT * KT + k * MT + r, sa, w0 + ((ri - ri_start) * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                    if (++a_issued == BRES_A_PACE) {
                        noc_async_read_barrier();
                        a_issued = 0;
                    }
#endif
                }
            }
            noc_async_read_barrier();
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
            a_issued = 0;
#endif
            cb_push_back(cb_a, cr * KT);
        }
        return;
#else
        for (uint32_t ki = 0; ki < KT; ++ki) {
            const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
            for (uint32_t ri = ri_start; ri < ri_end; ++ri) {
                const uint32_t r = row_at(ri);
                noc_async_read_page(c * MT * KT + k * MT + r, sa, w0 + ((ri - ri_start) * KT + k) * ta);
#if defined(BRES_A_PACE) && BRES_A_PACE > 0
                if (++a_issued == BRES_A_PACE) {
                    noc_async_read_barrier();
                    a_issued = 0;
                }
#endif
            }
        }
#endif
#endif
        noc_async_read_barrier();
        cb_push_back(cb_a, cnt * KT);
    };
    auto load_a_b0_a = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t h = (rc < BRES_BS_A_HALF_B0) ? rc : BRES_BS_A_HALF_B0;
        load_a_range(u, r0, rc, 0, h);
        load_b0(u);
        load_a_range(u, r0, rc, h, rc);
    };
#endif

#ifdef BRES_BS_B0_OVLP
    if (count > 0) {
        load_b0(first);
        for (uint32_t u = first; u < first + count; ++u) {
            load_a(u, 0, MT);
            if (u + 1 < first + count) {
                load_b0(u + 1);
            } else if (tail_rc > 0) {
                load_b0(tail_u);
            }
        }
        if (tail_rc > 0) {
            load_a(tail_u, tail_r0, tail_rc);
        }
    } else if (tail_rc > 0) {
        load_b0(tail_u);
        load_a(tail_u, tail_r0, tail_rc);
    }
#elif defined(BRES_BS_A_HALF_B0) && BRES_BS_A_HALF_B0 > 0 && defined(BRES_A_BULK)
    for (uint32_t u = first; u < first + count; ++u) {
        load_a_b0_a(u, 0, MT);
    }
    if (tail_rc > 0) {
        load_a_b0_a(tail_u, tail_r0, tail_rc);
    }
#else
    for (uint32_t u = first; u < first + count; ++u) {
#ifdef BRES_BS_A_FIRST
        load_a(u, 0, MT);
        load_b0(u);
#else
        load_b0(u);
        load_a(u, 0, MT);
#endif
    }
    if (tail_rc > 0) {
#ifdef BRES_BS_A_FIRST
        load_a(tail_u, tail_r0, tail_rc);
        load_b0(tail_u);
#else
        load_b0(tail_u);
        load_a(tail_u, tail_r0, tail_rc);
#endif
    }
#endif
}
