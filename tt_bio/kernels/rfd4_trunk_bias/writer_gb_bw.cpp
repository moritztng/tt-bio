// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_bw single-pass writer (v2):
//   - If NEED_DZ: streams dzb[b, ib*32+il, jb, 0..KT-1] from cb_dz directly to DRAM with matching
//     8/8 GDDR6 bank-staggered K-tile rotation (c_shift = cid % KT) and incremental counters.
//   - If NEED_DW: performs 2-level in-kernel L1 reduction of dW^T (KT fp32 tiles), un-rotating
//     local tile index k -> orig_c = (k + c_shift) % KT when routing to l1_peer[orig_c].
// Common args:
//   NEED_DZ=1, NEED_DW=1: [dz_addr, dw_addr]
//   NEED_DZ=1, NEED_DW=0: [dz_addr]
//   NEED_DZ=0, NEED_DW=1: [dw_addr]
// Per-core args:
//   [u0, nunits, l1_count, l2_count, in_grp, g_id, l2_x, l2_y, cid, l1_peer0_x, l1_peer0_y, ..., l1_peer{KT-1}_x, l1_peer{KT-1}_y]
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SPLIT_R = get_compile_time_arg_val(2);
    constexpr uint32_t SEM0_ID = get_compile_time_arg_val(3);
    constexpr uint32_t SEM1_ID = get_compile_time_arg_val(4);
    constexpr uint32_t R_PER = 32 / SPLIT_R;

#if NEED_DZ && NEED_DW
    constexpr auto dz_args = TensorAccessorArgs<5>();
    constexpr auto dw_args = TensorAccessorArgs<dz_args.next_compile_time_args_offset()>();
    const auto sdz = TensorAccessor(dz_args, get_common_arg_val<uint32_t>(0));
    const auto sdw = TensorAccessor(dw_args, get_common_arg_val<uint32_t>(1));
#elif NEED_DZ
    constexpr auto dz_args = TensorAccessorArgs<5>();
    const auto sdz = TensorAccessor(dz_args, get_common_arg_val<uint32_t>(0));
#elif NEED_DW
    constexpr auto dw_args = TensorAccessorArgs<5>();
    const auto sdw = TensorAccessor(dw_args, get_common_arg_val<uint32_t>(0));
#endif

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t l1_count = get_arg_val<uint32_t>(2);
    const uint32_t l2_count = get_arg_val<uint32_t>(3);
    const uint32_t in_grp = get_arg_val<uint32_t>(4);
    const uint32_t g_id = get_arg_val<uint32_t>(5);
    const uint32_t l2_x = get_arg_val<uint32_t>(6);
    const uint32_t l2_y = get_arg_val<uint32_t>(7);
    const uint32_t cid = get_arg_val<uint32_t>(8);

    const uint32_t c_shift = cid % KT;

    constexpr uint32_t cb_dz = 16;
    constexpr uint32_t cb_dwt_out = 17;
    constexpr uint32_t cb_recv1 = 18;
    constexpr uint32_t cb_l1_out = 19;
    constexpr uint32_t cb_recv2 = 20;
    constexpr uint32_t cb_dw_out = 21;

#if NEED_DW
    const uint32_t fp32_ts = get_tile_size(cb_dwt_out);
    const uint32_t sem0_addr = get_semaphore(SEM0_ID);
    const uint32_t sem1_addr = get_semaphore(SEM1_ID);

    const uint32_t recv1_base = get_write_ptr(cb_recv1);
    const uint32_t recv2_base = get_write_ptr(cb_recv2);
    if (l1_count > 0) {
        cb_reserve_back(cb_recv1, l1_count);
    }
    if (l2_count > 0) {
        cb_reserve_back(cb_recv2, l2_count);
    }
#endif

#if NEED_DZ
    const uint32_t dzs = get_tile_size(cb_dz);
    const uint32_t N = NT * 32;
    const uint32_t ROW_TILES = NT * KT;
    const uint32_t UNITS_PER_B = NT * NT * SPLIT_R;

    uint32_t b = u0 / UNITS_PER_B;
    uint32_t rem = u0 - b * UNITS_PER_B;
    uint32_t ib = rem / (NT * SPLIT_R);
    rem -= ib * (NT * SPLIT_R);
    uint32_t jb = rem / SPLIT_R;
    uint32_t sr = rem - jb * SPLIT_R;

    for (uint32_t ui = 0; ui < nunits; ++ui) {
        const uint32_t i0 = b * N + ib * 32 + sr * R_PER;
        for (uint32_t r = 0; r < R_PER; ++r) {
            cb_wait_front(cb_dz, KT);
            uint32_t rd = get_read_ptr(cb_dz);
            const uint32_t base = (i0 + r) * ROW_TILES + jb * KT;
            uint32_t cr = c_shift;
            for (uint32_t c = 0; c < KT; ++c, rd += dzs) {
                noc_async_write_page(base + cr, sdz, rd);
                if (++cr == KT) cr = 0;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dz, KT);
        }

        if (++sr == SPLIT_R) {
            sr = 0;
            if (++jb == NT) {
                jb = 0;
                if (++ib == NT) {
                    ib = 0;
                    ++b;
                }
            }
        }
    }
    noc_async_write_barrier();
#endif

#if NEED_DW
    // Phase 2: Level 1 reduction across group peers -> cores with in_grp < KT.
    // Local tile k in cb_dwt_out holds original K-tile orig_c = (k + c_shift) % KT.
    cb_wait_front(cb_dwt_out, KT);
    const uint32_t dwt_base = get_read_ptr(cb_dwt_out);

    {
        uint32_t orig_c = c_shift;
        for (uint32_t k = 0; k < KT; ++k) {
            const uint32_t px = get_arg_val<uint32_t>(9 + orig_c * 2);
            const uint32_t py = get_arg_val<uint32_t>(9 + orig_c * 2 + 1);
            const uint64_t dst_noc = get_noc_addr(px, py, recv1_base + in_grp * fp32_ts);
            noc_async_write(dwt_base + k * fp32_ts, dst_noc, fp32_ts);
            if (++orig_c == KT) orig_c = 0;
        }
    }
    noc_async_write_barrier();

    for (uint32_t c = 0; c < KT; ++c) {
        if (c == in_grp) continue;
        const uint32_t px = get_arg_val<uint32_t>(9 + c * 2);
        const uint32_t py = get_arg_val<uint32_t>(9 + c * 2 + 1);
        const uint64_t sem_noc = get_noc_addr(px, py, sem0_addr);
        noc_semaphore_inc(sem_noc, 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_dwt_out, KT);

    if (l1_count > 0) {
        if (l1_count > 1) {
            volatile tt_l1_ptr uint32_t* sem0_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem0_addr);
            noc_semaphore_wait(sem0_ptr, l1_count - 1);
            noc_semaphore_set(sem0_ptr, 0);
        }
        invalidate_l1_cache();
        cb_push_back(cb_recv1, l1_count);

        cb_wait_front(cb_l1_out, 1);
        const uint32_t l1_addr = get_read_ptr(cb_l1_out);
        const uint64_t dst2_noc = get_noc_addr(l2_x, l2_y, recv2_base + g_id * fp32_ts);
        noc_async_write(l1_addr, dst2_noc, fp32_ts);
        noc_async_write_barrier();
        cb_pop_front(cb_l1_out, 1);

        if (g_id > 0) {
            const uint64_t sem1_noc = get_noc_addr(l2_x, l2_y, sem1_addr);
            noc_semaphore_inc(sem1_noc, 1);
            noc_async_atomic_barrier();
        }
    }

    // Phase 3: Level 2 reduction on g_id == 0, in_grp < KT -> write dW[in_grp] to DRAM.
    if (l2_count > 0) {
        if (l2_count > 1) {
            volatile tt_l1_ptr uint32_t* sem1_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem1_addr);
            noc_semaphore_wait(sem1_ptr, l2_count - 1);
            noc_semaphore_set(sem1_ptr, 0);
        }
        invalidate_l1_cache();
        cb_push_back(cb_recv2, l2_count);

        cb_wait_front(cb_dw_out, 1);
        noc_async_write_page(in_grp, sdw, get_read_ptr(cb_dw_out));
        noc_async_write_barrier();
        cb_pop_front(cb_dw_out, 1);
    }
#endif
}
