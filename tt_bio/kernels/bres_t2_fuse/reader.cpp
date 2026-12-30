// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 scatter -> in-place retile -> t2pk reader (BRISC / NoC 0).
//
// Per batch b in [0, B):
//   1. Phase 1 (`bmm_res` reader): rebinds Phase 1 CBs inside CB_POOL, loads b[b, c] into
//      CB_P1_B, and streams a[b, c] rows into CB_P1_A (or CB_P1_A_RAW when TA=1).
//   2. Waits for the coordinator's Phase 1 scatter-complete semaphore (alternating sem[b & 1]),
//      then pushes CB_SYNC_P1 to release compute for retile.
//   3. Waits for compute to push CB_SYNC_RT (retile copied back into CB_XBUF), then rebinds
//      Phase 2 CBs inside CB_POOL.
//   4. Phase 2 (`t2pk` reader): loads Wp once per batch, then streams g and z for each assigned
//      (si, sj, row0, slot) Mb-row block.
//
// Compile-time args:
//   0: B, 1: ST, 2: KT_C, 3: NT_Z, 4: MB, 5: TA, 6: TB, 7: NCORES,
//   8: sem_p1_even_id, 9: sem_p1_odd_id
//
// Common runtime args:
//   0: a_addr, 1: b_addr, 2: wp_addr, 3: g_addr, 4: z_addr, 5: scaler_addr, 6: eps_addr
// Per-core runtime args:
//   0: core_id, 1: first_ch, 2: count_ch, 3: num_owned_slots, 4: num_p2_blocks,
//   5..: num_p2_blocks tuples of (spatial_i, spatial_j, row0, slot)
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

void kernel_main() {
    using namespace bres_t2;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wp_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t scaler_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t eps_addr = get_common_arg_val<uint32_t>(6);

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
    constexpr bool TB = get_compile_time_arg_val(6);
    constexpr uint32_t NCORES = get_compile_time_arg_val(7);
    constexpr uint32_t sem_p1_even = get_compile_time_arg_val(8);
    constexpr uint32_t sem_p1_odd = get_compile_time_arg_val(9);
    constexpr uint32_t B_CHUNK = get_compile_time_arg_val(10);
    constexpr uint32_t sem_w_ready = get_compile_time_arg_val(11);
    constexpr uint32_t sem_w_valid = get_compile_time_arg_val(12);
    constexpr bool WP_MCAST = get_compile_time_arg_val(13);
    constexpr bool PERSIST_W = get_compile_time_arg_val(14);
    constexpr bool P2_STEAL = get_compile_time_arg_val(15);
    constexpr uint32_t sem_rt_g = get_compile_time_arg_val(16);
    constexpr uint32_t sem_rt_done = get_compile_time_arg_val(17);
    constexpr uint32_t STEAL_OFF = get_compile_time_arg_val(18);

    constexpr auto a_args = TensorAccessorArgs<19>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto wp_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto sc_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto ep_args = TensorAccessorArgs<sc_args.next_compile_time_args_offset()>();

    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);
    const auto sw = TensorAccessor(wp_args, wp_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto sz = TensorAccessor(z_args, z_addr);
    const auto ssc = TensorAccessor(sc_args, scaler_addr);
    const auto sep = TensorAccessor(ep_args, eps_addr);

    using PL = PoolLayout<ST, KT_C, NT_Z, MB, TA, PERSIST_W>;
    constexpr uint32_t CH_COUNT = KT_C * TILE;
    constexpr uint32_t SP_TILES = ST * ST;
    constexpr uint32_t BLK = MB * NT_Z;
    constexpr uint32_t S = ST * TILE;
    constexpr uint32_t cb_a = TA ? CB_P1_A_RAW : CB_P1_A;

    const uint32_t pool_base = get_local_cb_interface(CB_POOL).fifo_rd_ptr;

    // Load constant scaler and eps once per call.
    cb_reserve_back(CB_SCALER, 1);
    noc_async_read_page(0, ssc, get_write_ptr(CB_SCALER));
    noc_async_read_barrier();
    cb_push_back(CB_SCALER, 1);

    cb_reserve_back(CB_EPS, 1);
    noc_async_read_page(0, sep, get_write_ptr(CB_EPS));
    noc_async_read_barrier();
    cb_push_back(CB_EPS, 1);

    auto load_wp = [&](uint32_t seq) {
        cb_reserve_back(CB_W, KT_C * NT_Z);
        uint32_t w_base = get_write_ptr(CB_W);
        if constexpr (WP_MCAST) {
            if (core_id == 0) {
                uint32_t ww = w_base;
                for (uint32_t p = 0; p < KT_C * NT_Z; ++p, ww += BF16_TILE_BYTES) {
                    noc_async_read_page(p, sw, ww);
                }
                noc_async_read_barrier();
                const uint32_t x0 = get_common_arg_val<uint32_t>(7);
                const uint32_t y0 = get_common_arg_val<uint32_t>(8);
                const uint32_t x1 = get_common_arg_val<uint32_t>(9);
                const uint32_t y1 = get_common_arg_val<uint32_t>(10);
                const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                                  : get_noc_multicast_addr(x1, y1, x0, y0, 0);
                volatile tt_l1_ptr uint32_t* ready =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_w_ready));
                volatile tt_l1_ptr uint32_t* valid =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_w_valid));
                const uint32_t valid_addr = get_semaphore(sem_w_valid);
                noc_semaphore_wait(ready, NCORES - 1);
                noc_semaphore_set(ready, 0);
                noc_async_write_multicast(w_base, m | w_base, KT_C * NT_Z * BF16_TILE_BYTES, NCORES - 1, true);
                *valid = seq;
                noc_semaphore_set_multicast(valid_addr, m | valid_addr, NCORES - 1);
                noc_async_write_barrier();
            } else {
                const uint32_t sender_xy = get_common_arg_val<uint32_t>(11);
                noc_semaphore_inc(get_noc_addr(sender_xy >> 16, sender_xy & 0xffff, get_semaphore(sem_w_ready)), 1);
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_w_valid)), seq);
            }
        } else {
            uint32_t ww = w_base;
            for (uint32_t p = 0; p < KT_C * NT_Z; ++p, ww += BF16_TILE_BYTES) {
                noc_async_read_page(p, sw, ww);
            }
            noc_async_read_barrier();
        }
        cb_push_back(CB_W, KT_C * NT_Z);
    };

    if constexpr (PERSIST_W) {
        load_wp(1);
    }

    volatile tt_l1_ptr uint32_t* p1_sems[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p1_even)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_p1_odd)),
    };

    for (uint32_t c0 = 0; c0 < B; c0 += B_CHUNK) {
        const uint32_t cur_b = (B - c0 < B_CHUNK) ? (B - c0) : B_CHUNK;

        // Rebind Phase 1 CBs inside CB_POOL (compute/writer wait on CB_P1_B/CB_P1_A/CB_P1_OUT).
        rebind_cb_df(CB_P1_B, pool_base + PL::p1_b_off, PL::p1_b_sz, BFP8_TILE_BYTES);
        rebind_cb_df(cb_a, pool_base + (TA ? PL::p1_araw_off : PL::p1_a_off),
                     TA ? PL::p1_araw_sz : PL::p1_a_sz, BFP8_TILE_BYTES);

        for (uint32_t db = 0; db < cur_b; ++db) {
            const uint32_t b_ch_off = (c0 + db) * CH_COUNT;
            for (uint32_t ci = 0; ci < count_ch; ++ci) {
                const uint32_t c = first_ch + ci;
                const uint32_t bc = b_ch_off + c;
                const uint32_t b_base = bc * SP_TILES;
                const uint32_t a_base = bc * SP_TILES;

                cb_reserve_back(CB_P1_B, SP_TILES);
                uint32_t wb = get_write_ptr(CB_P1_B);
                for (uint32_t k = 0; k < ST; ++k) {
                    for (uint32_t n = 0; n < ST; ++n, wb += BFP8_TILE_BYTES) {
                        const uint32_t pg = TB ? (n * ST + k) : (k * ST + n);
                        noc_async_read_page(b_base + pg, sb, wb);
                    }
                }
                if constexpr (ST > 0) {
                    cb_reserve_back(cb_a, ST);
                    uint32_t wa = get_write_ptr(cb_a);
                    for (uint32_t k = 0; k < ST; ++k, wa += BFP8_TILE_BYTES) {
                        const uint32_t pg = TA ? (k * ST + 0) : (0 * ST + k);
                        noc_async_read_page(a_base + pg, sa, wa);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_P1_B, SP_TILES);
                if constexpr (ST > 0) {
                    cb_push_back(cb_a, ST);
                }

                for (uint32_t r = 1; r < ST; ++r) {
                    cb_reserve_back(cb_a, ST);
                    uint32_t wa = get_write_ptr(cb_a);
                    for (uint32_t k = 0; k < ST; ++k, wa += BFP8_TILE_BYTES) {
                        const uint32_t pg = TA ? (k * ST + r) : (r * ST + k);
                        noc_async_read_page(a_base + pg, sa, wa);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_a, ST);
                }
            }
        }

        // Wait for all NCORES to finish scattering chunk x[c0..c0+cur_b-1] into owner L1 CB_XBUF.
        // Uses sem_p1_even exclusively (reader consumer); sem_p1_odd is owned by writer's inter-chunk barrier.
        noc_semaphore_wait(p1_sems[0], NCORES);
        noc_semaphore_set(p1_sems[0], 0);

        // Signal compute to start retiling owned CB_XBUF slots inside CB_POOL.
        cb_reserve_back(CB_SYNC_P1, 1);
        cb_push_back(CB_SYNC_P1, 1);

        // Wait for compute to finish retiling so Phase 2 Wp may safely overwrite CB_POOL.
        cb_wait_front(CB_SYNC_RT, 1);
        cb_pop_front(CB_SYNC_RT, 1);

        if constexpr (P2_STEAL) {
            constexpr uint32_t SLOT_BYTES = CH_COUNT * BFP8_TILE_BYTES;
            constexpr uint32_t STEAL_BLK_BYTES = MB * KT_C * BFP8_TILE_BYTES;
            const uint32_t coord_xy = get_common_arg_val<uint32_t>(11);
            volatile tt_l1_ptr uint32_t* rt_g =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rt_g));
            volatile tt_l1_ptr uint32_t* rt_done =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rt_done));
            const uint32_t rt_done_addr = get_semaphore(sem_rt_done);
            noc_semaphore_inc(get_noc_addr(coord_xy >> 16, coord_xy & 0xffff, get_semaphore(sem_rt_g)), 1);
            if (core_id == 0) {
                noc_semaphore_wait(rt_g, NCORES);
                noc_semaphore_set(rt_g, 0);
                if constexpr (WP_MCAST) {
                    const uint32_t x0 = get_common_arg_val<uint32_t>(7);
                    const uint32_t y0 = get_common_arg_val<uint32_t>(8);
                    const uint32_t x1 = get_common_arg_val<uint32_t>(9);
                    const uint32_t y1 = get_common_arg_val<uint32_t>(10);
                    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                                      : get_noc_multicast_addr(x1, y1, x0, y0, 0);
                    *rt_done = NCORES;
                    noc_semaphore_set_multicast(rt_done_addr, m | rt_done_addr, NCORES - 1);
                    noc_async_write_barrier();
                } else {
                    for (uint32_t dst_c = 0; dst_c < NCORES; ++dst_c) {
                        uint32_t dx = 0, dy = 0;
                        unpack_xy(get_common_arg_val<uint32_t>(12 + dst_c), dx, dy);
                        noc_semaphore_inc(get_noc_addr(dx, dy, rt_done_addr), NCORES);
                    }
                    noc_async_atomic_barrier();
                }
            }
            noc_semaphore_wait(rt_done, NCORES);
            noc_semaphore_set(rt_done, 0);

            const uint32_t num_steal = get_arg_val<uint32_t>(STEAL_OFF);
            if (num_steal > 0) {
                const uint32_t x_buf_base = get_local_cb_interface(CB_XBUF).fifo_rd_ptr;
                for (uint32_t s = 0; s < num_steal; ++s) {
                    const uint32_t donor_core = get_arg_val<uint32_t>(STEAL_OFF + 1 + s * 3 + 0);
                    const uint32_t src_row0 = get_arg_val<uint32_t>(STEAL_OFF + 1 + s * 3 + 1);
                    const uint32_t dst_row0 = get_arg_val<uint32_t>(STEAL_OFF + 1 + s * 3 + 2);
                    uint32_t dx = 0, dy = 0;
                    unpack_xy(get_common_arg_val<uint32_t>(12 + donor_core), dx, dy);
                    const uint32_t src_addr = x_buf_base + SLOT_BYTES + src_row0 * KT_C * BFP8_TILE_BYTES;
                    const uint32_t dst_addr = x_buf_base + SLOT_BYTES + dst_row0 * KT_C * BFP8_TILE_BYTES;
                    noc_async_read(get_noc_addr(dx, dy, src_addr), dst_addr, STEAL_BLK_BYTES);
                }
                noc_async_read_barrier();
            }

            // Release compute to start Phase 2 now that all stolen blocks sit in local CB_XBUF[1].
            cb_reserve_back(CB_SYNC_P1, 1);
            cb_push_back(CB_SYNC_P1, 1);
        }

        // Rebind Phase 2 reader CBs inside CB_POOL.
        if constexpr (!PERSIST_W) {
            rebind_cb_df(CB_W, pool_base + PL::p2_w_off, PL::p2_w_sz, BF16_TILE_BYTES);
        }
        rebind_cb_df(CB_G, pool_base + PL::p2_g_off, PL::p2_g_sz, BFP8_TILE_BYTES);
        rebind_cb_df(CB_Z, pool_base + PL::p2_z_off, PL::p2_z_sz, BFP8_TILE_BYTES);

        // Load Wp once per chunk when not persisted in its own CB.
        if constexpr (!PERSIST_W) {
            load_wp((c0 / B_CHUNK) + 1);
        }

        // Stream g and z for each assigned Phase 2 Mb-row block.
        for (uint32_t bi = 0; bi < num_p2_blocks; ++bi) {
            const uint32_t si = get_arg_val<uint32_t>(5 + bi * 4 + 0);
            const uint32_t sj = get_arg_val<uint32_t>(5 + bi * 4 + 1);
            const uint32_t row0 = get_arg_val<uint32_t>(5 + bi * 4 + 2);
            const uint32_t db = (get_arg_val<uint32_t>(5 + bi * 4 + 3) >> 8) & 0xffu;
            if (db >= cur_b) continue;
            const uint32_t b = c0 + db;

            cb_reserve_back(CB_G, BLK);
            cb_reserve_back(CB_Z, BLK);
            uint32_t wg = get_write_ptr(CB_G);
            uint32_t wz = get_write_ptr(CB_Z);
            for (uint32_t m = 0; m < MB; ++m) {
                const uint32_t row = b * S + si * TILE + row0 + m;
                const uint32_t base_pg = (row * ST + sj) * NT_Z;
                for (uint32_t n = 0; n < NT_Z; ++n, wg += BFP8_TILE_BYTES) {
                    noc_async_read_page(base_pg + n, sg, wg);
                }
            }
            for (uint32_t m = 0; m < MB; ++m) {
                const uint32_t row = b * S + si * TILE + row0 + m;
                const uint32_t base_pg = (row * ST + sj) * NT_Z;
                for (uint32_t n = 0; n < NT_Z; ++n, wz += BFP8_TILE_BYTES) {
                    noc_async_read_page(base_pg + n, sz, wz);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_G, BLK);
            cb_push_back(CB_Z, BLK);
        }

        // Wait for compute to finish consuming Wp/CB_POOL before next chunk reuses CB_POOL.
        cb_wait_front(CB_SYNC_RT, 1);
        cb_pop_front(CB_SYNC_RT, 1);
        // Wait for writer to finish draining CB_OUT and complete inter-chunk CB_XBUF barrier.
        if (c0 + B_CHUNK < B) {
            cb_wait_front(CB_SYNC_WR, 1);
            cb_pop_front(CB_SYNC_WR, 1);
        }
    }
}
