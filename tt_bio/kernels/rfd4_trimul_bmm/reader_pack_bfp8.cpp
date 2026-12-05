// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul BFP8-output channel-move reader + NOC0 split-gather (tt_bio/rfd4/trimul_bmm_fused.py).
// Optimizations:
//   - Fine-grained GRAN_READ=4 streaming for PACK_GATED (overlaps Stage 1 sigmoid+mul),
//     GRAN_READ=8 for move_fwd.
//   - Dual-NOC split L1 gather: BRISC (NOC0) gathers channels 0..GATHER_SPLIT-1 from cb_mid -> cb_gather0 (c_3)
//     in parallel with NCRISC (NOC1) gathering channels GATHER_SPLIT..31 -> cb_gather1 (c_4)!
//
// Common runtime args:
//   PACK_AB:    src_addr, a_p_off, a_g_off, b_p_off, b_g_off [, mask_addr if PACK_MASK]
//   PACK_GATED: src_addr, p_off, g_off [, mask_addr if PACK_MASK]
//   otherwise:  src_addr
// Per-core runtime args: first_group, num_groups, Nt, Ct, Ctw, group_stride.
// Compile-time args: GATHER_SPLIT, sem_ready_id, sem_done_id, TensorAccessorArgs<3>(src[, mask]).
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
    if (num_groups == 0) {
        return;
    }

    constexpr uint32_t GATHER_SPLIT = get_compile_time_arg_val(0);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(1);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(2);

    constexpr uint32_t cb_p = 0;
#ifdef PACK_GATED
    constexpr uint32_t cb_g = 1;
    constexpr uint32_t GRAN_READ = 4;
#else
    constexpr uint32_t GRAN_READ = 8;
#endif
#ifdef PACK_MASK
    constexpr uint32_t cb_mask = 2;
#endif
    constexpr uint32_t cb_gather0 = 3;
    constexpr uint32_t cb_mid = 16;

    constexpr uint32_t TILE_H = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t FACE_W = 16;
    constexpr uint32_t NUM_FACES_W = 2;
    constexpr uint32_t BF16_BYTES = 2;
    constexpr uint32_t TILE_BF16_BYTES = TILE_H * TILE_H * BF16_BYTES;  // 2048
    constexpr uint32_t FACE_ROW_BYTES = FACE_W * BF16_BYTES;            // 32
    constexpr uint32_t FACE_BYTES = FACE_H * FACE_W * BF16_BYTES;       // 512

    constexpr auto src_args = TensorAccessorArgs<3>();
    const auto s = TensorAccessor(src_args, src_addr);
#ifdef PACK_MASK
    constexpr auto mask_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto ms = TensorAccessor(mask_args, mask_addr);
#endif
    const uint32_t tile_bytes = get_tile_size(cb_p);
    const uint32_t mid_base0 = get_read_ptr(cb_mid);
    volatile tt_l1_ptr uint32_t* sem_ready_ptr =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
    const uint64_t sem_done_noc = get_noc_addr(get_semaphore(sem_done_id));

    const uint32_t N = Nt * TILE_H;
    const uint32_t row_stride = Nt * Ctw;
    const uint32_t NtCt = Nt * Ct;
    const uint32_t groups_per_b = Nt * NtCt;
#ifdef PACK_MASK
    const uint32_t NtNt = Nt * Nt;
#endif

    auto gather_first_part = [&](uint32_t prev_gi) {
        if constexpr (GATHER_SPLIT > 0) {
            noc_semaphore_wait_min(sem_ready_ptr, prev_gi + 1);
            const uint32_t group_l1_base = mid_base0 + (prev_gi & 1u) * TILE_H * TILE_BF16_BYTES;
            noc_async_read_one_packet_set_state(get_noc_addr(group_l1_base), FACE_ROW_BYTES);

            cb_reserve_back(cb_gather0, GATHER_SPLIT);
            uint32_t dst_tile = get_write_ptr(cb_gather0);
            for (uint32_t c = 0; c < GATHER_SPLIT; ++c, dst_tile += TILE_BF16_BYTES) {
                const uint32_t src_c = group_l1_base
                                     + (c / FACE_H) * NUM_FACES_W * FACE_BYTES
                                     + (c % FACE_H) * FACE_ROW_BYTES;
                uint32_t s0 = src_c;
                uint32_t s1 = src_c + FACE_BYTES;
                uint32_t d0 = dst_tile;
                uint32_t d1 = dst_tile + FACE_BYTES;
                for (uint32_t il = 0; il < FACE_H; ++il) {
                    noc_async_read_one_packet_with_state(s0, d0);
                    noc_async_read_one_packet_with_state(s1, d1);
                    s0 += TILE_BF16_BYTES;
                    s1 += TILE_BF16_BYTES;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
                d0 = dst_tile + 2 * FACE_BYTES;
                d1 = dst_tile + 3 * FACE_BYTES;
                for (uint32_t il = FACE_H; il < TILE_H; ++il) {
                    noc_async_read_one_packet_with_state(s0, d0);
                    noc_async_read_one_packet_with_state(s1, d1);
                    s0 += TILE_BF16_BYTES;
                    s1 += TILE_BF16_BYTES;
                    d0 += FACE_ROW_BYTES;
                    d1 += FACE_ROW_BYTES;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_gather0, GATHER_SPLIT);
            noc_semaphore_inc(sem_done_noc, 1);
        }
    };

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

        for (uint32_t il = 0; il < TILE_H; il += GRAN_READ) {
#ifdef PACK_MASK
            if (il == 0 && need_mask) {
                cb_reserve_back(cb_mask, 1);
                noc_async_read_page(mask_page, ms, get_write_ptr(cb_mask));
            }
#endif
            cb_reserve_back(cb_p, GRAN_READ);
            uint32_t lp = get_write_ptr(cb_p);
#ifdef PACK_GATED
            cb_reserve_back(cb_g, GRAN_READ);
            uint32_t lg = get_write_ptr(cb_g);
#endif
            for (uint32_t k = 0; k < GRAN_READ; ++k) {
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
            cb_push_back(cb_p, GRAN_READ);
#ifdef PACK_GATED
            cb_push_back(cb_g, GRAN_READ);
#endif
#ifdef PACK_MASK
            if (il == 0 && need_mask) {
                cb_push_back(cb_mask, 1);
            }
#endif
        }
        // Gather previous group's first GATHER_SPLIT channels in parallel with NCRISC!
        if (gi > 0) {
            gather_first_part(gi - 1);
        }
    }
    gather_first_part(num_groups - 1);
    noc_async_atomic_barrier();
}
