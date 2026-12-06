// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriangleMultiplication fused (out_norm_bw + move_fwd) writer (P=2, R=16 rows/unit).
// Waits for R * Ct tiles of dx^T in double-buffered cb_out, L1-gathers into C half-tiles (1 KB
// each, 8-slot ping-pong ring) and writes contiguously to dab [B, C, N, N] at offset part * 1024.
// At exit (DO_W=1), performs an in-kernel 2-level cross-core L1 semaphore tree reduction (row ->
// row leader -> root) reusing idle cb_xc/cb_tmp tiles via exact fp32 Tensix col_sum, and writes
// final dgamma [1, C] and dbeta [1, C] directly to DRAM (zero intermediate DRAM partial tensor).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t Ct = get_compile_time_arg_val(1);
    constexpr uint32_t DO_W = get_compile_time_arg_val(2);

    constexpr uint32_t R = 16;
    constexpr uint32_t TILE_BYTES = 2048;
    constexpr uint32_t HALF_BYTES = 1024;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t FACE_ROW_BYTES = 32;
    constexpr uint32_t C = Ct * 32;
    constexpr uint32_t NtNt = Nt * Nt;
    constexpr uint32_t ROW_STRIDE = Ct * TILE_BYTES;
    constexpr uint32_t BATCH = 8;
    constexpr uint32_t STAGE_SLOTS = 16;

    constexpr uint32_t cb_xc = 6, cb_tmp = 7, cb_out = 16, cb_wo_gn = 20, cb_stage_out = 25;

    constexpr auto d_args = TensorAccessorArgs<3>();
    const auto sd = TensorAccessor(d_args, dst_addr);

    cb_reserve_back(cb_stage_out, STAGE_SLOTS);
    const uint32_t stage_base0 = get_write_ptr(cb_stage_out);
    noc_async_read_one_packet_set_state(get_noc_addr(stage_base0), FACE_ROW_BYTES);

    uint32_t half = 0;
    bool half_dirty[2] = {false, false};

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t part = u & 1u;
        const uint32_t blk = u >> 1u;
        const uint32_t b = blk / NtNt;
        const uint32_t rem = blk - b * NtNt;
        const uint32_t it = rem / Nt;
        const uint32_t jt = rem - it * Nt;
        const uint32_t off = part * HALF_BYTES;

        cb_wait_front(cb_out, R * Ct);
        const uint32_t base = get_read_ptr(cb_out);

        uint32_t out_page = (b * C) * NtNt + it * Nt + jt;
        for (uint32_t ct = 0; ct < Ct; ++ct) {
            const uint32_t ct_base = base + ct * TILE_BYTES;
            for (uint32_t cl0 = 0; cl0 < 32; cl0 += BATCH) {
                if (half_dirty[half]) {
                    noc_async_writes_flushed();
                }
                const uint32_t batch_base = stage_base0 + (half * BATCH) * HALF_BYTES;
                for (uint32_t k = 0; k < BATCH; ++k) {
                    const uint32_t cl = cl0 + k;
                    const uint32_t dst_half = batch_base + k * HALF_BYTES;
                    const uint32_t src_cl = ct_base
                                          + (cl / 16) * 2 * FACE_BYTES
                                          + (cl % 16) * FACE_ROW_BYTES;
                    uint32_t s0 = src_cl;
                    uint32_t s1 = src_cl + FACE_BYTES;
                    uint32_t d0 = dst_half;
                    uint32_t d1 = dst_half + FACE_BYTES;
                    for (uint32_t il = 0; il < R; ++il) {
                        noc_async_read_one_packet_with_state(s0, d0);
                        noc_async_read_one_packet_with_state(s1, d1);
                        s0 += ROW_STRIDE;
                        s1 += ROW_STRIDE;
                        d0 += FACE_ROW_BYTES;
                        d1 += FACE_ROW_BYTES;
                    }
                }
                noc_async_read_barrier();

                for (uint32_t k = 0; k < BATCH; ++k) {
                    noc_async_write(batch_base + k * HALF_BYTES, sd.get_noc_addr(out_page, off), HALF_BYTES);
                    out_page += NtNt;
                }
                half_dirty[half] = true;
                half ^= 1u;
            }
        }
        cb_pop_front(cb_out, R * Ct);
    }
    noc_async_write_barrier();

    if constexpr (DO_W) {
        if (num_units == 0) {
            return;
        }
        constexpr auto dg_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
        constexpr auto db_args = TensorAccessorArgs<dg_args.next_compile_time_args_offset()>();

        // Tree reduction runtime args:
        // [2]=role (0=worker, 1=row_leader, 2=root), [3]=parent_noc_x, [4]=parent_noc_y,
        // [5]=my_rank (1..15), [6]=n_row_peers, [7]=n_col_peers,
        // [8..]=row_peer (x,y) pairs followed by col_peer (x,y) pairs.
        const uint32_t role = get_arg_val<uint32_t>(2);
        const uint32_t parent_x = get_arg_val<uint32_t>(3);
        const uint32_t parent_y = get_arg_val<uint32_t>(4);
        const uint32_t my_rank = get_arg_val<uint32_t>(5);
        const uint32_t n_row_peers = get_arg_val<uint32_t>(6);
        const uint32_t n_col_peers = get_arg_val<uint32_t>(7);

        const uint32_t sem_ready_addr = get_semaphore(0);
        const uint32_t sem_done_addr = get_semaphore(1);
        auto* sem_ready_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_ready_addr);
        auto* sem_done_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_done_addr);

        constexpr uint32_t F32_TILE = 4096;
        constexpr uint32_t F32_FACE = 1024;
        constexpr uint32_t F32_FROW = 64;
        const uint32_t local_dg = stage_base0;         // Ct * 128 B <= 1024 B (C <= 256)
        const uint32_t local_db = stage_base0 + 2048;  // Ct * 128 B <= 1024 B
        const uint32_t zero_tile = stage_base0 + 4096; // 4096 B

        auto write_final = [&]() {
            const auto sdg = TensorAccessor(dg_args, get_common_arg_val<uint32_t>(1));
            const auto sdb = TensorAccessor(db_args, get_common_arg_val<uint32_t>(2));
            cb_wait_front(cb_wo_gn, Ct);
            uint32_t ra = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Ct; ++j) {
                noc_async_write(ra, sdg.get_noc_addr(j), F32_TILE);
                ra += F32_TILE;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_wo_gn, Ct);
            cb_wait_front(cb_wo_gn, Ct);
            uint32_t rb = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Ct; ++j) {
                noc_async_write(rb, sdb.get_noc_addr(j), F32_TILE);
                rb += F32_TILE;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_wo_gn, Ct);
        };

        if (role == 2 && n_row_peers == 0 && n_col_peers == 0) {
            write_final();
            return;
        }

        auto pop_row0 = [&](uint32_t flat_dst) {
            cb_wait_front(cb_wo_gn, Ct);
            const uint32_t src = get_read_ptr(cb_wo_gn);
            for (uint32_t ct = 0; ct < Ct; ++ct) {
                const uint32_t t_src = src + ct * F32_TILE;
                const uint32_t t_dst = flat_dst + ct * 128;
                noc_async_write(t_src, get_noc_addr(t_dst), F32_FROW);
                noc_async_write(t_src + F32_FACE, get_noc_addr(t_dst + F32_FROW), F32_FROW);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_wo_gn, Ct);
        };

        auto send_to_row = [&](uint32_t tx, uint32_t ty, uint32_t rank, uint32_t base_xc, uint32_t base_tmp) {
            const uint32_t r_off = rank * F32_FROW;
            for (uint32_t ct = 0; ct < Ct; ++ct) {
                const uint32_t sdg = local_dg + ct * 128;
                const uint32_t sdb = local_db + ct * 128;
                const uint32_t ddg = base_xc + ct * F32_TILE + r_off;
                const uint32_t ddb = base_tmp + ct * F32_TILE + r_off;
                noc_async_write(sdg, get_noc_addr(tx, ty, ddg), F32_FROW);
                noc_async_write(sdg + F32_FROW, get_noc_addr(tx, ty, ddg + F32_FACE), F32_FROW);
                noc_async_write(sdb, get_noc_addr(tx, ty, ddb), F32_FROW);
                noc_async_write(sdb + F32_FROW, get_noc_addr(tx, ty, ddb + F32_FACE), F32_FROW);
            }
        };

        auto init_zero_tile = [&]() {
            volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zero_tile);
            for (uint32_t i = 0; i < 1024; ++i) {
                zp[i] = 0;
            }
        };

        auto zero_and_fill_row0 = [&](uint32_t base_xc, uint32_t base_tmp) {
            for (uint32_t ct = 0; ct < Ct; ++ct) {
                noc_async_write(zero_tile, get_noc_addr(base_xc + ct * F32_TILE), F32_TILE);
                noc_async_write(zero_tile, get_noc_addr(base_tmp + ct * F32_TILE), F32_TILE);
            }
            noc_async_write_barrier();
            for (uint32_t ct = 0; ct < Ct; ++ct) {
                const uint32_t sdg = local_dg + ct * 128;
                const uint32_t sdb = local_db + ct * 128;
                const uint32_t ddg = base_xc + ct * F32_TILE;
                const uint32_t ddb = base_tmp + ct * F32_TILE;
                noc_async_write(sdg, get_noc_addr(ddg), F32_FROW);
                noc_async_write(sdg + F32_FROW, get_noc_addr(ddg + F32_FACE), F32_FROW);
                noc_async_write(sdb, get_noc_addr(ddb), F32_FROW);
                noc_async_write(sdb + F32_FROW, get_noc_addr(ddb + F32_FACE), F32_FROW);
            }
            noc_async_write_barrier();
        };

        pop_row0(local_dg);
        pop_row0(local_db);

        // cb_xc and cb_tmp have depth Ct and end idle at identical fixed base addresses on all cores.
        const uint32_t base_xc = get_write_ptr(cb_xc);
        const uint32_t base_tmp = get_write_ptr(cb_tmp);

        if (role == 0) {
            noc_semaphore_wait(sem_ready_ptr, 1);
            noc_semaphore_set(sem_ready_ptr, 0);
            send_to_row(parent_x, parent_y, my_rank, base_xc, base_tmp);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(parent_x, parent_y, sem_done_addr), 1);
            noc_async_atomic_barrier();
            return;
        }

        bool zeroed = false;
        if (n_row_peers > 0) {
            init_zero_tile();
            zeroed = true;
            cb_reserve_back(cb_xc, Ct);
            cb_reserve_back(cb_tmp, Ct);
            zero_and_fill_row0(base_xc, base_tmp);
            for (uint32_t p = 0; p < n_row_peers; ++p) {
                const uint32_t px = get_arg_val<uint32_t>(8 + 2 * p);
                const uint32_t py = get_arg_val<uint32_t>(8 + 2 * p + 1);
                noc_semaphore_inc(get_noc_addr(px, py, sem_ready_addr), 1);
            }
            noc_async_atomic_barrier();
            noc_semaphore_wait(sem_done_ptr, n_row_peers);
            noc_semaphore_set(sem_done_ptr, 0);
            cb_push_back(cb_xc, Ct);
            cb_push_back(cb_tmp, Ct);
            if (role == 2 && n_col_peers == 0) {
                write_final();
                return;
            }
            pop_row0(local_dg);
            pop_row0(local_db);
        }

        if (role == 1) {
            noc_semaphore_wait(sem_ready_ptr, 1);
            noc_semaphore_set(sem_ready_ptr, 0);
            send_to_row(parent_x, parent_y, my_rank, base_xc, base_tmp);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(parent_x, parent_y, sem_done_addr), 1);
            noc_async_atomic_barrier();
            return;
        }

        if (!zeroed) {
            init_zero_tile();
        }
        cb_reserve_back(cb_xc, Ct);
        cb_reserve_back(cb_tmp, Ct);
        zero_and_fill_row0(base_xc, base_tmp);
        const uint32_t col_off = 8 + 2 * n_row_peers;
        for (uint32_t p = 0; p < n_col_peers; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(col_off + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(col_off + 2 * p + 1);
            noc_semaphore_inc(get_noc_addr(px, py, sem_ready_addr), 1);
        }
        noc_async_atomic_barrier();
        noc_semaphore_wait(sem_done_ptr, n_col_peers);
        noc_semaphore_set(sem_done_ptr, 0);
        cb_push_back(cb_xc, Ct);
        cb_push_back(cb_tmp, Ct);
        write_final();
    }
}
