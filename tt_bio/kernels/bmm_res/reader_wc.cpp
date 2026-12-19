// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res whole-channel batched reader (tt_bio/bmm_res.py): loads K_MAX whole channels of b[c] and a[c]
// behind a single noc_async_read_barrier() into double-buffered CBs, rotating the starting DRAM bank per
// (channel, core). Exact same L1 tile layout as reader.cpp so compute produces bit-identical output.
//
// Common runtime args: a, b addresses. Per-core runtime args: first channel, channel count, core index.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t core_idx = get_arg_val<uint32_t>(2);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);
    constexpr uint32_t K_MAX = get_compile_time_arg_val(5);
    constexpr uint32_t AN = MT * KT;
    constexpr uint32_t BN = KT * NT;
    constexpr uint32_t cb_a = TA ? 2 : 0;
    constexpr uint32_t cb_b = 1;
    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const uint32_t ta = get_tile_size(cb_a);
    const uint32_t tb = get_tile_size(cb_b);

    for (uint32_t off = 0; off < count; off += K_MAX) {
        const uint32_t k_eff = (count - off < K_MAX) ? (count - off) : K_MAX;
        cb_reserve_back(cb_b, k_eff * BN);
        cb_reserve_back(cb_a, k_eff * AN);
        const uint32_t wb0 = get_write_ptr(cb_b);
        const uint32_t wa0 = get_write_ptr(cb_a);

        for (uint32_t bi = 0; bi < k_eff; ++bi) {
            const uint32_t c = first + off + bi;
            const uint32_t wb = wb0 + bi * BN * tb;
            const uint32_t wa = wa0 + bi * AN * ta;
            const uint32_t rot = (c + core_idx) & 7;

#ifndef BRES_NO_B
            const uint32_t b_base = c * BN;
            if constexpr (TB) {
                const uint32_t rn = rot % NT;
                for (uint32_t ni = 0; ni < NT; ++ni) {
                    const uint32_t n = (ni + rn < NT) ? (ni + rn) : (ni + rn - NT);
                    const uint32_t p0 = b_base + n * KT;
                    for (uint32_t k = 0; k < KT; ++k) {
                        noc_async_read_page(p0 + k, sb, wb + (k * NT + n) * tb);
                    }
                }
            } else {
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = (ki + rk < KT) ? (ki + rk) : (ki + rk - KT);
                    const uint32_t p0 = b_base + k * NT;
                    uint32_t dst = wb + k * NT * tb;
                    for (uint32_t n = 0; n < NT; ++n, dst += tb) {
                        noc_async_read_page(p0 + n, sb, dst);
                    }
                }
            }
#endif

#ifndef BRES_NO_A
            const uint32_t a_base = c * AN;
            if constexpr (TA) {
                // TA: a is stored [K, M]; looping k outer, r inner reads contiguous DRAM banks.
                const uint32_t rk = rot % KT;
                for (uint32_t ki = 0; ki < KT; ++ki) {
                    const uint32_t k = (ki + rk < KT) ? (ki + rk) : (ki + rk - KT);
                    const uint32_t p0 = a_base + k * MT;
                    for (uint32_t r = 0; r < MT; ++r) {
                        noc_async_read_page(p0 + r, sa, wa + (r * KT + k) * ta);
                    }
                }
            } else {
                const uint32_t rr = rot % MT;
                for (uint32_t ri = 0; ri < MT; ++ri) {
                    const uint32_t r = (ri + rr < MT) ? (ri + rr) : (ri + rr - MT);
                    const uint32_t p0 = a_base + r * KT;
                    uint32_t dst = wa + r * KT * ta;
                    for (uint32_t k = 0; k < KT; ++k, dst += ta) {
                        noc_async_read_page(p0 + k, sa, dst);
                    }
                }
            }
#endif
        }

        noc_async_read_barrier();
        cb_push_back(cb_b, k_eff * BN);
        cb_push_back(cb_a, k_eff * AN);
    }
}
