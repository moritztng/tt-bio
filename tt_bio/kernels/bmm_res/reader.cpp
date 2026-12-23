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
#ifdef BRES_A_MCAST
    const uint32_t mc_j = get_arg_val<uint32_t>(5);
    const uint32_t mc_c0 = get_arg_val<uint32_t>(6);
    const uint32_t mc_cc = get_arg_val<uint32_t>(7);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(8);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(9);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(10);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(11);
    const uint64_t mc_base = noc_index == 0 ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, 0)
                                            : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, 0);
    const uint32_t sem_free_addr = get_semaphore(0);
    const uint32_t sem_recv_addr = get_semaphore(1);
    const uint32_t sem_seq_addr = get_semaphore(2);
    volatile tt_l1_ptr uint32_t* sem_free = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free_addr);
    volatile tt_l1_ptr uint32_t* sem_recv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_recv_addr);
    volatile tt_l1_ptr uint32_t* sem_seq_src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_seq_addr);
    uint32_t mc_seq = 0;
    uint32_t mc_free_target = 0;
#endif

    auto run_unit = [&](uint32_t u, uint32_t r0, uint32_t rc) {
        const uint32_t c = u / NS, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
        constexpr uint32_t G = BG ? BG : KT * NB;
        [[maybe_unused]] const uint32_t rot = (c + j * 4) & 7;
#ifdef BRES_ROW_ROT
#ifdef BRES_A_MCAST
        // Siblings must iterate rows in identical order for a-multicast lockstep.
        const uint32_t r_rot = (c & 7) % rc;
#else
        const uint32_t r_rot = rot % rc;
#endif
#endif
        auto row_at = [&](uint32_t ri) -> uint32_t {
#ifdef BRES_ROW_ROT
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            return r0 + off;
#else
            return r0 + ri;
#endif
        };
#ifdef BRES_READ_ROT
        if constexpr (BG == 0) {
            cb_reserve_back(cb_b, G);
            const uint32_t w0 = get_write_ptr(cb_b);
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
            uint32_t b_issued = 0;
#endif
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
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++b_issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            b_issued = 0;
                        }
#endif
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
#if defined(BRES_B_PACE) && BRES_B_PACE > 0
                        if (++b_issued == BRES_B_PACE) {
                            noc_async_read_barrier();
                            b_issued = 0;
                        }
#endif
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
#ifdef BRES_A_MCAST
        {
            const uint32_t leader = c % NS;
            const bool is_leader = (mc_j == leader);
            for (uint32_t ri = 0; ri < rc; ++ri) {
                const uint32_t r = row_at(ri);
                for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                    const uint32_t g = KT - k0 < AG ? KT - k0 : AG;
                    cb_reserve_back(cb_a, AG);
                    uint32_t w = get_write_ptr(cb_a);
                    ++mc_seq;
                    if (is_leader) {
                        uint32_t wp = w;
#ifndef BRES_NO_A
                        for (uint32_t k = k0; k < k0 + g; ++k, wp += ta) {
                            noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, wp);
                        }
#endif
                        noc_async_read_barrier();
                        mc_free_target += (NS - 1);
                        noc_semaphore_wait_min(sem_free, mc_free_target);
                        noc_async_writes_flushed();
                        noc_async_write_multicast(w, mc_base | w, g * ta, NS - 1);
                        *sem_seq_src = mc_seq;
                        noc_semaphore_set_multicast(sem_seq_addr, mc_base | sem_recv_addr, NS - 1);
                    } else {
                        const uint32_t lxy = get_arg_val<uint32_t>(12 + leader);
                        noc_semaphore_inc(get_noc_addr(lxy >> 16, lxy & 0xffff, sem_free_addr), 1);
                        noc_semaphore_wait_min(sem_recv, mc_seq);
                    }
                    cb_push_back(cb_a, AG);
                }
            }
        }
#elif defined(BRES_A_BULK)
        // Load all rc * KT tiles of a[c] in one reservation (requires a_depth == MT, AG == KT, NS == 1, BG == 0).
        // For TA=1, looping k outer / ri inner reads contiguous DRAM pages instead of striding by MT.
        {
            const uint32_t a_tiles = rc * KT;
            cb_reserve_back(cb_a, a_tiles);
            const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
            const uint32_t rk = rot % KT;
            if constexpr (TA) {
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    for (uint32_t ri = 0; ri < rc; ++ri) {
                        const uint32_t r = row_at(ri);
                        noc_async_read_page(c * MT * KT + k * MT + r, sa, w0 + (ri * KT + k) * ta);
                    }
                }
            } else {
                for (uint32_t ri = 0; ri < rc; ++ri) {
                    const uint32_t r = row_at(ri);
                    for (uint32_t ki = 0; ki < KT; ++ki) {
                        const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                        noc_async_read_page(c * MT * KT + r * KT + k, sa, w0 + (ri * KT + k) * ta);
                    }
                }
            }
#endif
            noc_async_read_barrier();
            cb_push_back(cb_a, a_tiles);
        }
#else
#if defined(BRES_TA_RB) && (BRES_TA_RB > 1) && defined(BRES_TA_RINNER)
        if constexpr (TA) {
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += BRES_TA_RB) {
                const uint32_t nr = (rc - ri0 < BRES_TA_RB) ? (rc - ri0) : BRES_TA_RB;
                cb_reserve_back(cb_a, BRES_TA_RB * KT);
                const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
                for (uint32_t k = 0; k < KT; ++k) {
                    for (uint32_t dr = 0; dr < nr; ++dr) {
                        noc_async_read_page(c * MT * KT + k * MT + row_at(ri0 + dr), sa, w0 + (dr * KT + k) * ta);
                    }
                }
#endif
                noc_async_read_barrier();
                cb_push_back(cb_a, BRES_TA_RB * KT);
            }
        } else
#endif
        {
            for (uint32_t ri = 0; ri < rc; ++ri) {
                const uint32_t r = row_at(ri);
                for (uint32_t k0 = 0; k0 < KT; k0 += AG) {
                    const uint32_t g = KT - k0 < AG ? KT - k0 : AG;
                    cb_reserve_back(cb_a, AG);
                    uint32_t w = get_write_ptr(cb_a);
#ifndef BRES_NO_A  // time attribution only (af2_trimul_bmm_sweep --abl)
                    for (uint32_t k = k0; k < k0 + g; ++k, w += ta) {
                        noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w);
                    }
#endif
                    noc_async_read_barrier();
                    cb_push_back(cb_a, AG);  // a whole slot even when g < AG (compute's SLOT)
                }
            }
        }
#endif
    };

#ifdef BRES_A_MCAST
    for (uint32_t c = mc_c0; c < mc_c0 + mc_cc; ++c) {
        run_unit(c * NS + mc_j, 0, MT);
    }
    noc_async_write_barrier();
#else
    for (uint32_t u = first; u < first + count; ++u) {
        run_unit(u, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_u, tail_r0, tail_rc);
    }
#endif
}
