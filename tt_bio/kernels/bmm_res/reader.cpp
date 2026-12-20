// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res reader (tt_bio/bmm_res.py): out[c] = a[c] @ b[c] with b[c] resident in L1 for the whole channel.
// Per channel, b[c]'s KT x NT tiles go into c_1 in one reservation (c_1 holds one or two channels, so with two the
// next b[c] loads while compute still works through the current one); then a[c]'s MT row tiles stream through c_0,
// KT pages each. Row tile r of channel c is pages [(c*MT + r)*KT, +KT) of a, so every byte of a, b and out moves
// once and no core reads another core's channel.
// TA: a is stored [K, M], so row tile r is the column of pages c*MT*KT + k*MT + r, read into c_2 for compute to
// transpose. TB: b is stored [N, K], so its tile (k, n) is page n*KT + k; c_1 still holds b in (k, n) order and the
// matmul unpacker transposes each tile.
//
// Split (NB < NT): a work unit is channel u / NS with output columns [j*NB, (j+1)*NB), j = u % NS; c_1 holds that
// column block of b[c], and a[c] streams once per block. The transposed a moves in AG-tile groups (compute's own
// grouping), so c_2 needs only A_DEPTH groups; unsplit, AG = KT. Where NB does not divide NT the last block starts at
// NT - NB and shares its first columns with the block before it.
//
// B8 (BG > 0): b moves through c_3 in BG-tile groups, in the same (k, n) order, for compute to repack into c_1 as
// bfp8 (bmm_res.BRES_B8).
//
// Common runtime args: a, b addresses. Per-core runtime args: first unit, unit count.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_u = get_arg_val<uint32_t>(2);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_rc = get_arg_val<uint32_t>(4);
    const uint32_t core_idx = get_arg_val<uint32_t>(5);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);
    constexpr uint32_t NB = get_compile_time_arg_val(5);
    constexpr uint32_t AG = get_compile_time_arg_val(6);
    constexpr uint32_t BG = get_compile_time_arg_val(7);
    constexpr uint32_t NS = (NT + NB - 1) / NB;
    constexpr uint32_t cb_a = TA ? 2 : 0, cb_b = BG ? 3 : 1;
    constexpr auto a_args = TensorAccessorArgs<8>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t ta = get_tile_size(cb_a), tb = get_tile_size(cb_b);

    auto run_unit = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u / NS, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
        constexpr uint32_t G = BG ? BG : KT * NB;
#ifdef BRES_READ_ROT
        if constexpr (BG == 0) {
            cb_reserve_back(cb_b, G);
            const uint32_t w0 = get_write_ptr(cb_b);
            const uint32_t rot = (c + j * 4) & 7;
            if constexpr (TB) {
                // TB: pages are c*KT*NT + n*KT + k; looping n outer, k inner reads KT contiguous DRAM banks
                // instead of striding by KT (which hits one DRAM bank for all NB columns when KT is a multiple of 8).
                const uint32_t rn = rot % NB;
                for (uint32_t ni = 0; ni < NB; ++ni) {
                    const uint32_t lo = ni + rn < NB ? ni + rn : ni + rn - NB;
                    const uint32_t n = n0 + lo;
                    for (uint32_t k = 0; k < KT; ++k) {
#ifndef BRES_NO_B
                        noc_async_read_page(c * KT * NT + n * KT + k, sb, w0 + (k * NB + lo) * tb);
#endif
                    }
                }
            } else {
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    for (uint32_t n = n0; n < n0 + NB; ++n) {
#ifndef BRES_NO_B
                        noc_async_read_page(c * KT * NT + k * NT + n, sb, w0 + (k * NB + (n - n0)) * tb);
#endif
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_b, G);
        } else
#endif
        {
            uint32_t w = 0, i = 0;
            for (uint32_t k = 0; k < KT; ++k) {
                for (uint32_t n = n0; n < n0 + NB; ++n, w += tb) {
                    if (i == 0) {
                        cb_reserve_back(cb_b, G);
                        w = get_write_ptr(cb_b);
                    }
#ifndef BRES_NO_B  // time attribution only, as BRES_NO_A
                    noc_async_read_page(c * KT * NT + (TB ? n * KT + k : k * NT + n), sb, w);
#endif
                    if (++i == G) {
                        noc_async_read_barrier();
                        cb_push_back(cb_b, G);
                        i = 0;
                    }
                }
            }
        }
#ifdef BRES_A_ROT
        const uint32_t r_rot = (c + core_idx) % rc;
#endif
#if defined(BRES_A_RB) && BRES_A_RB > 1
        for (uint32_t ri = 0; ri < rc; ri += BRES_A_RB) {
            const uint32_t rb = rc - ri < BRES_A_RB ? rc - ri : BRES_A_RB;
            cb_reserve_back(cb_a, rb * AG);
            uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A  // time attribution only (af2_trimul_bmm_sweep --abl)
            for (uint32_t bi = 0; bi < rb; ++bi) {
                const uint32_t rj = ri + bi;
#ifdef BRES_A_ROT
                const uint32_t r = r0 + (rj + r_rot < rc ? rj + r_rot : rj + r_rot - rc);
#else
                const uint32_t r = r0 + rj;
#endif
#ifdef BRES_A_KROT
                const uint32_t krot = (c + core_idx + bi) % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + krot < KT ? ki + krot : ki + krot - KT;
                    noc_async_read_page(c * MT * KT + k * MT + r, sa, w + k * ta);
                }
                w += KT * ta;
#else
                for (uint32_t k = 0; k < KT; ++k, w += ta) {
                    noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
                }
#endif
            }
#endif
            noc_async_read_barrier();
            cb_push_back(cb_a, rb * AG);
        }
#else
        for (uint32_t ri = 0; ri < rc; ++ri) {
#ifdef BRES_A_ROT
            const uint32_t r = r0 + (ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc);
#else
            const uint32_t r = r0 + ri;
#endif
            for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                const uint32_t g = KT - k0 < AG ? KT - k0 : AG;
                cb_reserve_back(cb_a, AG);
                uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A  // time attribution only (af2_trimul_bmm_sweep --abl)
#ifdef BRES_A_KROT
                const uint32_t krot = (c + core_idx + ri) % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + krot < KT ? ki + krot : ki + krot - KT;
                    noc_async_read_page(c * MT * KT + k * MT + r, sa, w + k * ta);
                }
#else
                for (uint32_t k = k0; k < k0 + g; ++k, w += ta) {
                    noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
                }
#endif
#endif
                noc_async_read_barrier();
                cb_push_back(cb_a, AG);  // a whole slot even when g < AG (compute's SLOT)
            }
        }
#endif
    };

    for (uint32_t u = first; u < first + count; ++u) {
        run_unit(u, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_u, tail_r0, tail_rc);
    }
}
