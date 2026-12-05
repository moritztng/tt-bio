// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move reader (tt_bio/rfd4/trimul_bmm_fused.py).
// Modes (compile-time defines):
//   PACK_AB + PACK_GATED: dual-output fused (a, b) from xw [B, N, N, 4C] -> ALL 8 DRAM banks active!
//                         Group index g: which = g & 1 (0=a, 1=b), base_g = g >> 1.
//   PACK_GATED (single):  reads p and g slices from xw [B, N, N, Cw] -> cb_p (c_0), cb_g (c_1).
//   neither (move_fwd):   reads x [B, N, N, C] -> cb_p (c_0) for backward dC move_fwd_bfp8.
// Uses strided core work distribution (first_group, group_stride) for 100% 8-bank DRAM balance.
//
// Common runtime args:
//   PACK_AB:    src_addr, a_p_off, a_g_off, b_p_off, b_g_off [, mask_addr if PACK_MASK]
//   PACK_GATED: src_addr, p_off, g_off [, mask_addr if PACK_MASK]
//   otherwise:  src_addr
// Per-core runtime args: first_group, num_groups, Nt, Ct, Ctw, group_stride.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
#ifdef PACK_AB
    const uint32_t a_p_off = get_common_arg_val<uint32_t>(1);
    const uint32_t a_g_off = get_common_arg_val<uint32_t>(2);
    const uint32_t b_p_off = get_common_arg_val<uint32_t>(3);
    const uint32_t b_g_off = get_common_arg_val<uint32_t>(4);
#ifdef PACK_MASK
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(5);
#endif
#elif defined(PACK_GATED)
    const uint32_t p_off = get_common_arg_val<uint32_t>(1);
    const uint32_t g_off = get_common_arg_val<uint32_t>(2);
#ifdef PACK_MASK
    const uint32_t mask_addr = get_common_arg_val<uint32_t>(3);
#endif
#endif

    const uint32_t first_group = get_arg_val<uint32_t>(0);
    const uint32_t num_groups = get_arg_val<uint32_t>(1);
    const uint32_t Nt = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t Ctw = get_arg_val<uint32_t>(4);
    const uint32_t group_stride = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_p = 0;
#ifdef PACK_GATED
    constexpr uint32_t cb_g = 1;
#endif
#ifdef PACK_MASK
    constexpr uint32_t cb_mask = 2;
#endif
    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t GRAN = 4;

    constexpr auto src_args = TensorAccessorArgs<0>();
    const auto s = TensorAccessor(src_args, src_addr);
#ifdef PACK_MASK
    constexpr auto mask_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto ms = TensorAccessor(mask_args, mask_addr);
#endif
    const uint32_t tile_bytes = get_tile_size(cb_p);

    const uint32_t N = Nt * TILE_H;
    const uint32_t row_stride = Nt * Ctw;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;
#ifdef PACK_MASK
    const uint32_t NtNt = Nt * Nt;
#endif

    uint32_t gidx = first_group;
    for (uint32_t gi = 0; gi < num_groups; ++gi, gidx += group_stride) {
#ifdef PACK_AB
        const uint32_t which = gidx & 1u;
        const uint32_t group = gidx >> 1u;
#else
        const uint32_t group = gidx;
#endif
        const uint32_t b = group / groups_per_b;
        const uint32_t rem0 = group - b * groups_per_b;
        const uint32_t it = rem0 / NtCt;
        const uint32_t rem1 = rem0 - it * NtCt;
        const uint32_t jt = rem1 / Ct;
        const uint32_t ct = rem1 - jt * Ct;

        const uint32_t first_page = ((b * N + it * TILE_H) * Nt + jt) * Ctw;
#ifdef PACK_AB
        uint32_t p_page = first_page + (which ? b_p_off : a_p_off) + ct;
        uint32_t g_page = first_page + (which ? b_g_off : a_g_off) + ct;
#elif defined(PACK_GATED)
        uint32_t p_page = first_page + p_off + ct;
        uint32_t g_page = first_page + g_off + ct;
#else
        uint32_t p_page = first_page + ct;
#endif
#ifdef PACK_MASK
#ifdef PACK_AB
        const bool need_mask = (which == 0u);
#else
        const bool need_mask = true;
#endif
        const uint32_t mask_page = b * NtNt + it * Nt + jt;
#endif

        for (uint32_t il = 0; il < TILE_H; il += GRAN) {
#ifdef PACK_MASK
            if (il == 0 && need_mask) {
                cb_reserve_back(cb_mask, 1);
                noc_async_read_page(mask_page, ms, get_write_ptr(cb_mask));
            }
#endif
            cb_reserve_back(cb_p, GRAN);
            uint32_t lp = get_write_ptr(cb_p);
#ifdef PACK_GATED
            cb_reserve_back(cb_g, GRAN);
            uint32_t lg = get_write_ptr(cb_g);
#endif
            for (uint32_t k = 0; k < GRAN; ++k) {
                noc_async_read_page(p_page, s, lp);
                lp += tile_bytes;
                p_page += row_stride;
#ifdef PACK_GATED
                noc_async_read_page(g_page, s, lg);
                lg += tile_bytes;
                g_page += row_stride;
#endif
            }
            noc_async_read_barrier();
            cb_push_back(cb_p, GRAN);
#ifdef PACK_GATED
            cb_push_back(cb_g, GRAN);
#endif
#ifdef PACK_MASK
            if (il == 0 && need_mask) {
                cb_push_back(cb_mask, 1);
            }
#endif
        }
    }
}
