// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res a-resident reader (tt_bio/bmm_res.py, res_a=True): out[c] = a[c] @ b[c] with a[c] resident in L1 (cb_a)
// and b[c] streamed 1 column (KT tiles) at a time from DRAM into double-buffered cb_b (2 * KT tiles) on BRISC/NOC 0.
// Column order is rotated by core_idx % nb_eff so TB=0 (strided by NT=16) hits all 8 DRAM banks with zero conflict.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t b_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_c = get_arg_val<uint32_t>(2);
    const uint32_t tail_n0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_nb = get_arg_val<uint32_t>(4);
    const uint32_t tail_rc = get_arg_val<uint32_t>(6);
    const uint32_t core_idx = get_arg_val<uint32_t>(7);
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr bool TB = get_compile_time_arg_val(2);
    constexpr uint32_t B_PACE = get_compile_time_arg_val(3);
    constexpr uint32_t cb_b = 1;
    constexpr auto b_args = TensorAccessorArgs<4>();
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t tb = get_tile_size(cb_b);

    auto stream_b = [&](uint32_t c, uint32_t n0, uint32_t nb_eff) {
        const uint32_t n_rot = core_idx % nb_eff;
        const uint32_t base_k_rot = (core_idx + c) % KT;
        const uint32_t ch_off = c * KT * NT;
        for (uint32_t ni = 0; ni < nb_eff; ++ni) {
            const uint32_t lo = ni + n_rot < nb_eff ? ni + n_rot : ni + n_rot - nb_eff;
            const uint32_t n = n0 + lo;
            cb_reserve_back(cb_b, KT);
            const uint32_t w0 = get_write_ptr(cb_b);
#ifndef BRES_NO_B
            const uint32_t rk = base_k_rot + ni < KT ? base_k_rot + ni : (base_k_rot + ni) % KT;
            uint32_t issued = 0;
            for (uint32_t ki = 0; ki < KT; ++ki) {
                const uint32_t k = ki + rk < KT ? ki + rk : ki + rk - KT;
                noc_async_read_page(ch_off + (TB ? n * KT + k : k * NT + n), sb, w0 + k * tb);
                if constexpr (B_PACE > 0) {
                    if (++issued == B_PACE) {
                        noc_async_read_barrier();
                        issued = 0;
                    }
                }
            }
            if constexpr (B_PACE == 0) {
                noc_async_read_barrier();
            } else if (issued > 0) {
                noc_async_read_barrier();
            }
#else
            noc_async_read_barrier();
#endif
            cb_push_back(cb_b, KT);
        }
    };

#ifdef BRES_A_BAND
    constexpr uint32_t MB = BRES_A_BAND;
    constexpr uint32_t MT_R = BRES_MT;
    for (uint32_t c = first; c < first + count; ++c) {
        for (uint32_t r_off = 0; r_off < MT_R; r_off += MB) {
            stream_b(c, 0, NT);
        }
    }
    if (tail_rc > 0) {
        for (uint32_t r_off = 0; r_off < tail_rc; r_off += MB) {
            stream_b(tail_c, tail_n0, tail_nb);
        }
    }
#else
    for (uint32_t c = first; c < first + count; ++c) {
        stream_b(c, 0, NT);
    }
    if (tail_rc > 0) {
        stream_b(tail_c, tail_n0, tail_nb);
    }
#endif
}
