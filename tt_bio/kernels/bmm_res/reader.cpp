// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res reader (tt_bio/bmm_res.py): out[c] = a[c] @ b[c] with b[c] resident in L1 for the whole channel.
// Per channel, b[c]'s KT x NB tiles go into c_1 in one reservation (c_1 holds one or two channels, so with two the
// next b[c] loads while compute still works through the current one); then a[c]'s MT row tiles stream through c_0
// (or c_2 when TA). Under BRES_SPLIT_A, reader streams ONLY b (DRAM -> c_1 on NOC 0) while writer streams a and out
// on NOC 1, so b[u+1] overlaps all MT rows of unit u.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_c = get_arg_val<uint32_t>(2);
    const uint32_t tail_n0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_nb = get_arg_val<uint32_t>(4);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(5);
    const uint32_t tail_rc = get_arg_val<uint32_t>(6);
    const uint32_t core_idx = get_arg_val<uint32_t>(7);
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

    auto read_b = [&](uint32_t c, uint32_t j_rot, uint32_t n0, uint32_t nb_eff) {
        const uint32_t G = BG ? BG : KT * nb_eff;
#ifdef BRES_READ_ROT
        if constexpr (BG == 0) {
            cb_reserve_back(cb_b, G);
            const uint32_t w0 = get_write_ptr(cb_b);
            const uint32_t rot = (c + j_rot * 4) & 7;
            if constexpr (TB) {
                // TB: pages are c*KT*NT + n*KT + k; looping n outer, k inner reads KT contiguous DRAM banks
                // instead of striding by KT (which hits one DRAM bank for all NB columns when KT is a multiple of 8).
                const uint32_t rn = rot % nb_eff;
                for (uint32_t ni = 0; ni < nb_eff; ++ni) {
                    const uint32_t lo = ni + rn < nb_eff ? ni + rn : ni + rn - nb_eff;
                    const uint32_t n = n0 + lo;
                    for (uint32_t k = 0; k < KT; ++k) {
#ifndef BRES_NO_B
                        noc_async_read_page(c * KT * NT + n * KT + k, sb, w0 + (k * nb_eff + lo) * tb);
#endif
                    }
                }
            } else {
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                    for (uint32_t lo = 0; lo < nb_eff; ++lo) {
#ifndef BRES_NO_B
                        noc_async_read_page(c * KT * NT + k * NT + n0 + lo, sb, w0 + (k * nb_eff + lo) * tb);
#endif
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_b, G);
            return;
        }
#endif
        uint32_t w = 0, i = 0;
        for (uint32_t k = 0; k < KT; ++k) {
            for (uint32_t n = n0; n < n0 + nb_eff; ++n, w += tb) {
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
    };

#ifndef BRES_SPLIT_A
    auto read_a = [&](uint32_t c, uint32_t r0, uint32_t rc) {
#ifdef BRES_L1_ROT
        const uint32_t r_rot = (core_idx & 7) % rc;
        const uint32_t k_rot = (core_idx & 7) % KT;
#else
        const uint32_t r_rot = 0, k_rot = 0;
#endif
        for (uint32_t ri = 0; ri < rc; ++ri) {
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            const uint32_t r = r0 + off;
            if constexpr (AG == KT) {
                cb_reserve_back(cb_a, KT);
                const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = ki + k_rot < KT ? ki + k_rot : ki + k_rot - KT;
                    noc_async_read_page(c * MT * KT + (TA ? k * MT + r : r * KT + k), sa, w0 + k * ta);
                }
#endif
                noc_async_read_barrier();
                cb_push_back(cb_a, KT);
            } else {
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
    };
#endif

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t c = u / NS, j = u % NS, n0 = j * NB + NB > NT ? NT - NB : j * NB;
        read_b(c, j, n0, NB);
#ifndef BRES_SPLIT_A
        read_a(c, 0, MT);
#endif
    }
    if (tail_rc > 0) {
        read_b(tail_c, (tail_n0 / tail_nb) + (core_idx & 3), tail_n0, tail_nb);
#ifndef BRES_SPLIT_A
        read_a(tail_c, tail_r0, tail_rc);
#endif
    }
}
