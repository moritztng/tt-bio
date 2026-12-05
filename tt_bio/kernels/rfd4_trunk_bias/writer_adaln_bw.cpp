// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rms_adaln_packed backward writer:
//   - Per tile-row r: writes dx[r, 0..KT-1], dgb[r, 0..KT-1] (dg), dgb[r, KT..2*KT-1] (dbeta).
//   - After all tile-rows (if NEED_GBIAS):
//       Waits cb_dgb_loc (KT fp32 tiles, row 0 = local partial dgamma_b).
//       Sends tile c to owner core (c % ncores)'s cb_recv[(c / ncores) * ncores + cid].
//       Owner cores wait sem0 == ncores - 1, reset sem0 = 0, push cb_recv, wait cb_dgb_out,
//       and write dgamma_b[c] directly to DRAM!
// Common args: [dx_addr, dgb_addr, (dgbias_addr if NEED_GBIAS)].
// Per-core args: [row0, nrows, n_own, ncores, cid, peer0_x, peer0_y, ..., peer{ncores-1}_x, peer{ncores-1}_y].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SEM_ID = get_compile_time_arg_val(1);
    constexpr auto dx_args = TensorAccessorArgs<2>();
    constexpr auto dgb_args = TensorAccessorArgs<dx_args.next_compile_time_args_offset()>();
    const auto sdx = TensorAccessor(dx_args, get_common_arg_val<uint32_t>(0));
    const auto sdgb = TensorAccessor(dgb_args, get_common_arg_val<uint32_t>(1));
#if NEED_GBIAS
    constexpr auto dgbias_args = TensorAccessorArgs<dgb_args.next_compile_time_args_offset()>();
    const auto sdgbias = TensorAccessor(dgbias_args, get_common_arg_val<uint32_t>(2));
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);
    const uint32_t n_own = get_arg_val<uint32_t>(2);
    const uint32_t ncores = get_arg_val<uint32_t>(3);
    const uint32_t cid = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_dx = 16;
    constexpr uint32_t cb_dg = 17;
    constexpr uint32_t cb_dbeta = 18;
    constexpr uint32_t cb_dgb_loc = 19;
    constexpr uint32_t cb_recv = 20;
    constexpr uint32_t cb_dgb_out = 21;

    const uint32_t bs = get_tile_size(cb_dx);

#if NEED_GBIAS
    const uint32_t fp32_ts = get_tile_size(cb_dgb_loc);
    const uint32_t sem_addr = get_semaphore(SEM_ID);
    const uint32_t recv_base = get_write_ptr(cb_recv);
    if (n_own > 0) {
        cb_reserve_back(cb_recv, n_own * ncores);
    }
#endif

    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = row0 + i;
        const uint32_t dx_base = r * KT;
        const uint32_t dg_base = r * (2 * KT);
        const uint32_t db_base = dg_base + KT;

        cb_wait_front(cb_dbeta, KT);
        cb_wait_front(cb_dg, KT);
        cb_wait_front(cb_dx, KT);
        uint32_t r_dx = get_read_ptr(cb_dx);
        uint32_t r_dg = get_read_ptr(cb_dg);
        uint32_t r_db = get_read_ptr(cb_dbeta);
        for (uint32_t c = 0; c < KT; ++c, r_dx += bs, r_dg += bs, r_db += bs) {
            noc_async_write_page(dx_base + c, sdx, r_dx);
            noc_async_write_page(dg_base + c, sdgb, r_dg);
            noc_async_write_page(db_base + c, sdgb, r_db);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_dx, KT);
        cb_pop_front(cb_dg, KT);
        cb_pop_front(cb_dbeta, KT);
    }
    noc_async_write_barrier();

#if NEED_GBIAS
    cb_wait_front(cb_dgb_loc, KT);
    const uint32_t loc_base = get_read_ptr(cb_dgb_loc);

    // Send tile c to owner core (owner = c % ncores, local_idx = c / ncores).
    for (uint32_t c = 0; c < KT; ++c) {
        const uint32_t owner = c % ncores;
        const uint32_t slot = (c / ncores) * ncores + cid;
        const uint32_t px = get_arg_val<uint32_t>(5 + owner * 2);
        const uint32_t py = get_arg_val<uint32_t>(5 + owner * 2 + 1);
        const uint64_t dst_noc = get_noc_addr(px, py, recv_base + slot * fp32_ts);
        noc_async_write(loc_base + c * fp32_ts, dst_noc, fp32_ts);
    }
    noc_async_write_barrier();

    // Signal each unique owner core != cid once (owners are 0 .. min(KT, ncores) - 1).
    const uint32_t n_owners = (KT < ncores) ? KT : ncores;
    for (uint32_t owner = 0; owner < n_owners; ++owner) {
        if (owner == cid) continue;
        const uint32_t px = get_arg_val<uint32_t>(5 + owner * 2);
        const uint32_t py = get_arg_val<uint32_t>(5 + owner * 2 + 1);
        const uint64_t sem_noc = get_noc_addr(px, py, sem_addr);
        noc_semaphore_inc(sem_noc, 1);
    }
    noc_async_atomic_barrier();
    cb_pop_front(cb_dgb_loc, KT);

    if (n_own > 0) {
        if (ncores > 1) {
            volatile tt_l1_ptr uint32_t* sem_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
            noc_semaphore_wait(sem_ptr, ncores - 1);
            noc_semaphore_set(sem_ptr, 0);
        }
        invalidate_l1_cache();
        cb_push_back(cb_recv, n_own * ncores);

        cb_wait_front(cb_dgb_out, n_own);
        uint32_t r_out = get_read_ptr(cb_dgb_out);
        for (uint32_t k = 0; k < n_own; ++k, r_out += bs) {
            const uint32_t c = cid + k * ncores;
            noc_async_write_page(c, sdgbias, r_out);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_dgb_out, n_own);
    }
#endif
}
