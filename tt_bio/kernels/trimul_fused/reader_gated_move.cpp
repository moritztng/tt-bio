// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication gated channel-move reader (multi-core).
// Reads value slice `p` and gate slice `g` from wide fused projection xw [B, N, N, Cw]
// (N, C, Cw multiples of 32) in (b, it, jt, ct) groups, 4 tiles per DRAM barrier.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_off = get_common_arg_val<uint32_t>(1);
    const uint32_t g_off = get_common_arg_val<uint32_t>(2);
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t Ctw = get_arg_val<uint32_t>(4);
    const uint32_t group_stride = get_arg_val<uint32_t>(5);
    const uint32_t group_wrap_hi = get_arg_val<uint32_t>(6);
    const uint32_t group_wrap_lo = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_p = 0;
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t cb_mask = 3;
    constexpr uint32_t cb_mscratch = 4;
    constexpr uint32_t TILE_HEIGHT = 32;
    constexpr uint32_t GRAN = 4;

    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(0);
    constexpr auto src_args = TensorAccessorArgs<1>();
    constexpr auto mask_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto s = TensorAccessor(src_args, src_addr);
    const auto ms = TensorAccessor(mask_args, mask_addr);
    const uint32_t tile_bytes = get_tile_size(cb_p);

    const uint32_t N = Nt * TILE_HEIGHT;
    const uint32_t row_stride = Nt * Ctw;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;

    uint32_t mscratch_addr = 0;
    if constexpr (HAS_MASK) {
        cb_reserve_back(cb_mscratch, 1);
        mscratch_addr = get_write_ptr(cb_mscratch);
    }

    uint32_t group = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi) {
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        const uint32_t first_page = ((b * N + it * TILE_HEIGHT) * Nt + jt) * Ctw;
        uint32_t p_page = first_page + p_off + ct;
        uint32_t g_page = first_page + g_off + ct;

        if constexpr (HAS_MASK) {
            const uint32_t mask_page = (b * Nt + it) * Nt + jt;
            noc_async_read_page(mask_page, ms, mscratch_addr);
        }

        for (uint32_t il = 0; il < TILE_HEIGHT; il += GRAN) {
            cb_reserve_back(cb_p, GRAN);
            cb_reserve_back(cb_g, GRAN);
            uint32_t lp = get_write_ptr(cb_p);
            uint32_t lg = get_write_ptr(cb_g);
            for (uint32_t k = 0; k < GRAN; ++k) {
                noc_async_read_page(p_page, s, lp);
                noc_async_read_page(g_page, s, lg);
                lp += tile_bytes;
                lg += tile_bytes;
                p_page += row_stride;
                g_page += row_stride;
            }
            noc_async_read_barrier();
            if constexpr (HAS_MASK) {
                cb_reserve_back(cb_mask, GRAN);
                uint32_t lm = get_write_ptr(cb_mask);
                volatile tt_l1_ptr uint32_t* msrc =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mscratch_addr);
                for (uint32_t k = 0; k < GRAN; ++k) {
                    const uint32_t row = il + k;
                    const uint32_t s0 = (((row >> 4) * 2) * 256 + (row & 15) * 16) / 2;
                    volatile tt_l1_ptr uint32_t* mdst =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lm + k * tile_bytes);
                    for (uint32_t w = 0; w < 8; ++w) {
                        mdst[w] = msrc[s0 + w];
                        mdst[128 + w] = msrc[s0 + 128 + w];
                    }
                }
                cb_push_back(cb_mask, GRAN);
            }
            cb_push_back(cb_p, GRAN);
            cb_push_back(cb_g, GRAN);
        }

        group += group_stride;
        if (group == group_wrap_hi) {
            group = group_wrap_lo;
        }
    }
}
