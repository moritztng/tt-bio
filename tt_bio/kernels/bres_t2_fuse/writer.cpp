// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 scatter -> in-place retile -> t2pk writer (NCRISC / NoC 1).
//
// Per batch b in [0, B):
//   1. Phase 1 scatter: drains CB_P1_OUT (ST tiles per row tile r of channel c) and scatters each
//      spatial tile x[b, c, r, j] directly over NoC into its owner core's CB_XBUF[slot, c].
//      After all local channels finish, increments coordinator's sem_gather[b & 1]. Coordinator
//      waits for NCORES and multicasts sem_p1_done[b & 1] to all NCORES (with loopback_src).
//   2. Phase 2 writer: rebinds CB_OUT inside CB_POOL, drains BLK bfp8 tiles per assigned block,
//      and writes updated z back to DRAM in place.
//
// Compile-time args:
//   0: B, 1: ST, 2: KT_C, 3: NT_Z, 4: MB, 5: TA, 6: NCORES,
//   7: sem_p1_even_id, 8: sem_p1_odd_id, 9: sem_gather_even_id, 10: sem_gather_odd_id
//
// Common runtime args:
//   0: out_z_addr, 1: coord_noc_x, 2: coord_noc_y,
//   3..3+NCORES-1: packed (noc_x << 8) | noc_y for each linear core_id in [0..NCORES-1]
// Per-core runtime args:
//   0: core_id, 1: first_ch, 2: count_ch, 3: num_owned_slots, 4: num_p2_blocks,
//   5..: num_p2_blocks tuples of (spatial_i, spatial_j, row0, slot)
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

void kernel_main() {
    using namespace bres_t2;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t coord_noc_x = get_common_arg_val<uint32_t>(1);
    const uint32_t coord_noc_y = get_common_arg_val<uint32_t>(2);

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t first_ch = get_arg_val<uint32_t>(1);
    const uint32_t count_ch = get_arg_val<uint32_t>(2);
    const uint32_t num_p2_blocks = get_arg_val<uint32_t>(4);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t KT_C = get_compile_time_arg_val(2);
    constexpr uint32_t NT_Z = get_compile_time_arg_val(3);
    constexpr uint32_t MB = get_compile_time_arg_val(4);
    constexpr bool TA = get_compile_time_arg_val(5);
    constexpr uint32_t NCORES = get_compile_time_arg_val(6);
    constexpr uint32_t sem_p1_even = get_compile_time_arg_val(7);
    constexpr uint32_t sem_p1_odd = get_compile_time_arg_val(8);
    constexpr uint32_t sem_g_even = get_compile_time_arg_val(9);
    constexpr uint32_t sem_g_odd = get_compile_time_arg_val(10);
    constexpr uint32_t B_CHUNK = get_compile_time_arg_val(11);
    constexpr bool PERSIST_W = get_compile_time_arg_val(12);
    constexpr bool BR_MCAST = get_compile_time_arg_val(13);

    constexpr auto o_args = TensorAccessorArgs<14>();
    const auto so = TensorAccessor(o_args, out_addr);

    using PL = PoolLayout<ST, KT_C, NT_Z, MB, TA, PERSIST_W>;
    constexpr uint32_t CH_COUNT = KT_C * TILE;
    constexpr uint32_t SLOT_BYTES = CH_COUNT * BFP8_TILE_BYTES;
    constexpr uint32_t BLK = MB * NT_Z;
    constexpr uint32_t S = ST * TILE;

    const uint32_t pool_base = get_local_cb_interface(CB_POOL).fifo_rd_ptr;
    const uint32_t x_buf_base = get_local_cb_interface(CB_XBUF).fifo_rd_ptr;

    volatile tt_l1_ptr uint32_t* p1_sems[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p1_even)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p1_odd)),
    };
    const uint32_t p1_sem_addrs[2] = {get_semaphore(sem_p1_even), get_semaphore(sem_p1_odd)};
    volatile tt_l1_ptr uint32_t* g_sems[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_g_even)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_g_odd)),
    };
    const uint32_t g_sem_addrs[2] = {get_semaphore(sem_g_even), get_semaphore(sem_g_odd)};

    for (uint32_t c0 = 0; c0 < B; c0 += B_CHUNK) {
        const uint32_t cur_b = (B - c0 < B_CHUNK) ? (B - c0) : B_CHUNK;
        rebind_cb_df(CB_P1_OUT, pool_base + PL::p1_out_off, PL::p1_out_sz, BFP8_TILE_BYTES);

        // Phase 1: scatter x[c0 + db, c, r, j] straight to owner L1 CB_XBUF[slot, c].
        for (uint32_t db = 0; db < cur_b; ++db) {
            for (uint32_t ci = 0; ci < count_ch; ++ci) {
                const uint32_t c = first_ch + ci;
                for (uint32_t r = 0; r < ST; ++r) {
                    cb_wait_front(CB_P1_OUT, ST);
                    uint32_t rd = get_read_ptr(CB_P1_OUT);
                    for (uint32_t j = 0; j < ST; ++j, rd += BFP8_TILE_BYTES) {
                        uint32_t owner_core = 0, slot = 0;
                        x_owner(db, r, j, ST, NCORES, owner_core, slot);
                        uint32_t ox = 0, oy = 0;
                        unpack_xy(get_common_arg_val<uint32_t>(3 + owner_core), ox, oy);
                        const uint32_t dst = x_buf_base + slot * SLOT_BYTES + c * BFP8_TILE_BYTES;
                        noc_async_write(rd, get_noc_addr(ox, oy, dst), BFP8_TILE_BYTES);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(CB_P1_OUT, ST);
                }
            }
        }
        noc_async_write_barrier();

        // Two-stage barrier: gather on core 0, then multicast (or unicast fallback) release to all NCORES.
        const uint64_t coord_sem0 = get_noc_addr(coord_noc_x, coord_noc_y, g_sem_addrs[0]);
        noc_semaphore_inc(coord_sem0, 1);
        if (core_id == 0) {
            noc_semaphore_wait(g_sems[0], NCORES);
            noc_semaphore_set(g_sems[0], 0);
            if constexpr (BR_MCAST) {
                const uint32_t x0 = get_common_arg_val<uint32_t>(3 + NCORES + 0);
                const uint32_t y0 = get_common_arg_val<uint32_t>(3 + NCORES + 1);
                const uint32_t x1 = get_common_arg_val<uint32_t>(3 + NCORES + 2);
                const uint32_t y1 = get_common_arg_val<uint32_t>(3 + NCORES + 3);
                const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                                  : get_noc_multicast_addr(x1, y1, x0, y0, 0);
                // Stage NCORES in core 0's private gather semaphore (NoC-visible L1) so BRISC
                // cannot clear p1_sems[0] mid-DMA before multicast reads it.
                *g_sems[0] = NCORES;
                noc_semaphore_set_multicast(g_sem_addrs[0], m | p1_sem_addrs[0], NCORES - 1);
                noc_async_write_barrier();
                *g_sems[0] = 0;
                *p1_sems[0] = NCORES;
            } else {
                for (uint32_t dst_c = 0; dst_c < NCORES; ++dst_c) {
                    uint32_t dx = 0, dy = 0;
                    unpack_xy(get_common_arg_val<uint32_t>(3 + dst_c), dx, dy);
                    noc_semaphore_inc(get_noc_addr(dx, dy, p1_sem_addrs[0]), NCORES);
                }
                noc_async_atomic_barrier();
            }
        }

        // Phase 2: write updated z blocks back to DRAM in place.
        rebind_cb_df(CB_OUT, pool_base + PL::p2_out_off, PL::p2_out_sz, BFP8_TILE_BYTES);
        for (uint32_t bi = 0; bi < num_p2_blocks; ++bi) {
            const uint32_t si = get_arg_val<uint32_t>(5 + bi * 4 + 0);
            const uint32_t sj = get_arg_val<uint32_t>(5 + bi * 4 + 1);
            const uint32_t row0 = get_arg_val<uint32_t>(5 + bi * 4 + 2);
            const uint32_t db = (get_arg_val<uint32_t>(5 + bi * 4 + 3) >> 8) & 0xffu;
            if (db >= cur_b) continue;
            const uint32_t b = c0 + db;

            cb_wait_front(CB_OUT, BLK);
            uint32_t rd = get_read_ptr(CB_OUT);
            for (uint32_t m = 0; m < MB; ++m) {
                const uint32_t row = b * S + si * TILE + row0 + m;
                const uint32_t base_pg = (row * ST + sj) * NT_Z;
                for (uint32_t n = 0; n < NT_Z; ++n, rd += BFP8_TILE_BYTES) {
                    noc_async_write_page(base_pg + n, so, rd);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, BLK);
        }
        noc_async_write_barrier();

        // Inter-chunk CB_XBUF barrier + CB_SYNC_WR release to reader so neither CB_POOL nor CB_XBUF races.
        if (c0 + B_CHUNK < B) {
            const uint64_t coord_sem1 = get_noc_addr(coord_noc_x, coord_noc_y, g_sem_addrs[1]);
            noc_semaphore_inc(coord_sem1, 1);
            if (core_id == 0) {
                noc_semaphore_wait(g_sems[1], NCORES);
                noc_semaphore_set(g_sems[1], 0);
                if constexpr (BR_MCAST) {
                    const uint32_t x0 = get_common_arg_val<uint32_t>(3 + NCORES + 0);
                    const uint32_t y0 = get_common_arg_val<uint32_t>(3 + NCORES + 1);
                    const uint32_t x1 = get_common_arg_val<uint32_t>(3 + NCORES + 2);
                    const uint32_t y1 = get_common_arg_val<uint32_t>(3 + NCORES + 3);
                    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                                      : get_noc_multicast_addr(x1, y1, x0, y0, 0);
                    *g_sems[1] = NCORES;
                    noc_semaphore_set_multicast(g_sem_addrs[1], m | p1_sem_addrs[1], NCORES - 1);
                    noc_async_write_barrier();
                    *g_sems[1] = 0;
                    *p1_sems[1] = NCORES;
                } else {
                    for (uint32_t dst_c = 0; dst_c < NCORES; ++dst_c) {
                        uint32_t dx = 0, dy = 0;
                        unpack_xy(get_common_arg_val<uint32_t>(3 + dst_c), dx, dy);
                        noc_semaphore_inc(get_noc_addr(dx, dy, p1_sem_addrs[1]), NCORES);
                    }
                    noc_async_atomic_barrier();
                }
            }
            noc_semaphore_wait(p1_sems[1], NCORES);
            noc_semaphore_set(p1_sems[1], 0);

            cb_reserve_back(CB_SYNC_WR, 1);
            cb_push_back(CB_SYNC_WR, 1);
        }
    }
}
