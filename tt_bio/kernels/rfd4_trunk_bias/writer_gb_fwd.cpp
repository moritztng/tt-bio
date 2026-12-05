// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_fwd writer (v2 symmetric all-to-all):
// Every core in a SPLIT_R group owns a balanced slice of heads [h_start, h_start + h_cnt):
//   1. Waits cb_rm_part (R_PER rows of all H_TOT heads from compute).
//   2. If ui >= 2, waits sem_free[slot] == SPLIT_R - 1 (all remote peers freed slot) & resets to 0.
//   3. Scatters each peer p's head slice into peer p's double-buffered cb_rm slot (including self),
//      signals remote peers' sem_val[slot], waits own sem_val[slot] == SPLIT_R - 1 & resets to 0.
//   4. Pushes H_MAX tiles to cb_rm for compute to tilize ONLY h_cnt heads, streams cb_out to DRAM,
//      pops cb_sync_out, and (if ui + 2 < nunits) signals remote peers' sem_free[slot].
// Common args: [out0_addr, (out1_addr if N_OUT=2)].
// Per-core args:
//   SPLIT_R == 1: [u0, nunits, 0, 0, H_TOT]
//   SPLIT_R > 1:  [u0, nunits, sr_idx, h_start, h_cnt, peer0_x, peer0_y, ..., peer{SPLIT_R-1}_x, peer{SPLIT_R-1}_y]
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t HV = get_compile_time_arg_val(1);
    constexpr uint32_t H_TOT = get_compile_time_arg_val(2);
    constexpr uint32_t SW = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_R = get_compile_time_arg_val(4);
    constexpr uint32_t H_MAX = get_compile_time_arg_val(5);
    constexpr uint32_t SEM_VAL0_ID = get_compile_time_arg_val(6);
    constexpr uint32_t SEM_VAL1_ID = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_FREE0_ID = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_FREE1_ID = get_compile_time_arg_val(9);
    constexpr uint32_t R_PER = 32 / SPLIT_R;

    constexpr auto o_args = TensorAccessorArgs<10>();
    const auto so0 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
#if N_OUT == 2
    const auto so1 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
#endif

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t sr_idx = get_arg_val<uint32_t>(2);
    const uint32_t h_start = get_arg_val<uint32_t>(3);
    const uint32_t h_cnt = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_rm = 3;
    constexpr uint32_t cb_rm_part = 8;
    constexpr uint32_t cb_sync_out = 9;
    constexpr uint32_t cb_out = 16;

    const uint32_t ts = get_tile_size(cb_out);

    uint32_t b = u0 / (NT * NT);
    uint32_t rem = u0 - b * (NT * NT);
    uint32_t ib = rem / NT;
    uint32_t jb = rem - ib * NT;

    if constexpr (SPLIT_R > 1) {
        const uint32_t sem_val0_addr = get_semaphore(SEM_VAL0_ID);
        const uint32_t sem_val1_addr = get_semaphore(SEM_VAL1_ID);
        const uint32_t sem_free0_addr = get_semaphore(SEM_FREE0_ID);
        const uint32_t sem_free1_addr = get_semaphore(SEM_FREE1_ID);
        volatile tt_l1_ptr uint32_t* sem_val0_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_val0_addr);
        volatile tt_l1_ptr uint32_t* sem_val1_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_val1_addr);
        volatile tt_l1_ptr uint32_t* sem_free0_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free0_addr);
        volatile tt_l1_ptr uint32_t* sem_free1_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_free1_addr);

        const uint32_t rm_base = get_write_ptr(cb_rm);
        const uint32_t slot_stride = H_MAX * 2048u;
        const uint32_t slice_bytes = R_PER * 64u;
        const uint32_t dst_col_off = sr_idx * slice_bytes;

        uint32_t px[SPLIT_R], py[SPLIT_R];
        uint32_t p_h0[SPLIT_R], p_hc[SPLIT_R];
        const uint32_t h_base = H_TOT / SPLIT_R;
        const uint32_t h_rem = H_TOT % SPLIT_R;
        uint32_t h_cur = 0;
        for (uint32_t p = 0; p < SPLIT_R; ++p) {
            px[p] = get_arg_val<uint32_t>(5 + 2 * p);
            py[p] = get_arg_val<uint32_t>(5 + 2 * p + 1);
            p_h0[p] = h_cur;
            p_hc[p] = h_base + ((p < h_rem) ? 1u : 0u);
            h_cur += p_hc[p];
        }

        for (uint32_t ui = 0; ui < nunits; ++ui) {
            const uint32_t slot = ui & 1u;
            const uint32_t slot_base = rm_base + (slot ? slot_stride : 0u);

            cb_wait_front(cb_rm_part, R_PER);
            if (ui >= 2) {
                volatile tt_l1_ptr uint32_t* sf = slot ? sem_free1_ptr : sem_free0_ptr;
                noc_semaphore_wait(sf, SPLIT_R - 1);
                noc_semaphore_set(sf, 0);
            }

            const uint32_t src_base = get_read_ptr(cb_rm_part);
            // Scatter each peer's head slices (rotated starting at sr_idx to avoid incast hotspots).
            for (uint32_t dp = 0; dp < SPLIT_R; ++dp) {
                const uint32_t p = (sr_idx + dp) % SPLIT_R;
                const uint32_t ph0 = p_h0[p];
                const uint32_t phc = p_hc[p];
                for (uint32_t lh = 0; lh < phc; ++lh) {
                    const uint32_t h = ph0 + lh;
                    const uint64_t dst_noc = get_noc_addr(
                        px[p], py[p], slot_base + lh * 2048u + dst_col_off);
                    noc_async_write(src_base + h * slice_bytes, dst_noc, slice_bytes);
                }
            }
            noc_async_write_barrier();

            const uint32_t sv_addr = slot ? sem_val1_addr : sem_val0_addr;
            for (uint32_t dp = 1; dp < SPLIT_R; ++dp) {
                const uint32_t p = (sr_idx + dp) % SPLIT_R;
                noc_semaphore_inc(get_noc_addr(px[p], py[p], sv_addr), 1);
            }
            noc_async_atomic_barrier();
            cb_pop_front(cb_rm_part, R_PER);

            // Wait for all remote peers' slices to land in own cb_rm slot.
            volatile tt_l1_ptr uint32_t* sv = slot ? sem_val1_ptr : sem_val0_ptr;
            noc_semaphore_wait(sv, SPLIT_R - 1);
            noc_semaphore_set(sv, 0);
            cb_reserve_back(cb_rm, H_MAX);
            cb_push_back(cb_rm, H_MAX);

#if MASKED
            // When MASKED=1, compute tilizes into cb_til and frees cb_rm BEFORE cb_out.
            cb_wait_front(cb_sync_out, 1);
            cb_pop_front(cb_sync_out, 1);
            if (ui + 2 < nunits) {
                const uint32_t sf_addr = slot ? sem_free1_addr : sem_free0_addr;
                for (uint32_t dp = 1; dp < SPLIT_R; ++dp) {
                    const uint32_t p = (sr_idx + dp) % SPLIT_R;
                    noc_semaphore_inc(get_noc_addr(px[p], py[p], sf_addr), 1);
                }
                noc_async_atomic_barrier();
            }
#endif

            // Stream h_cnt output head tiles to DRAM.
            for (uint32_t lh = 0; lh < h_cnt; ) {
                const uint32_t m = (h_cnt - lh < SW) ? (h_cnt - lh) : SW;
                cb_wait_front(cb_out, m);
                uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t t = 0; t < m; ++t, rd += ts) {
                    const uint32_t h = h_start + lh + t;
#if N_OUT == 2
                    if (h < HV) {
                        noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
                    } else {
                        noc_async_write_page(((b * HV + (h - HV)) * NT + ib) * NT + jb, so1, rd);
                    }
#else
                    noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
#endif
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_out, m);
                lh += m;
            }

#if !MASKED
            cb_wait_front(cb_sync_out, 1);
            cb_pop_front(cb_sync_out, 1);
            if (ui + 2 < nunits) {
                const uint32_t sf_addr = slot ? sem_free1_addr : sem_free0_addr;
                for (uint32_t dp = 1; dp < SPLIT_R; ++dp) {
                    const uint32_t p = (sr_idx + dp) % SPLIT_R;
                    noc_semaphore_inc(get_noc_addr(px[p], py[p], sf_addr), 1);
                }
                noc_async_atomic_barrier();
            }
#endif

            if (++jb == NT) {
                jb = 0;
                if (++ib == NT) {
                    ib = 0;
                    ++b;
                }
            }
        }
        noc_async_write_barrier();
        return;
    }

    // SPLIT_R == 1 fast path (zero semaphore overhead).
    for (uint32_t ui = 0; ui < nunits; ++ui) {
        for (uint32_t h0 = 0; h0 < H_TOT; h0 += SW) {
            cb_wait_front(cb_out, SW);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < SW; ++t, rd += ts) {
                const uint32_t h = h0 + t;
#if N_OUT == 2
                if (h < HV) {
                    noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
                } else {
                    noc_async_write_page(((b * HV + (h - HV)) * NT + ib) * NT + jb, so1, rd);
                }
#else
                noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
#endif
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, SW);
        }
        if (++jb == NT) {
            jb = 0;
            if (++ib == NT) {
                ib = 0;
                ++b;
            }
        }
    }
    noc_async_write_barrier();
}
