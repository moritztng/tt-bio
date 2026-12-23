// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_atom_sdpa_v4: NCRISC (NOC_1) half-key 128B interleaved [K_j|V_j] gatherer + output writer.
//   1. Init: waits for TRISC to finish untilizing K/V into cb_kv_res (128B interleaved [K_j|V_j]).
//   2. Per half-tile (R_BLK=16) and batch (BATCH=4):
//      - Reads second K/2 uint32s (256B at offset +256) of idx[r] per row.
//      - Gathers K/2 interleaved [K_j|V_j] 128B rows per query row via 1x 128B NOC one-packet reads.
//   3. After TRISC produces cb_o (row r_in valid directly!), copies row r_in into cb_o_out,
//      and issues 1x 2KB TILE DRAM write per 32-row output tile.
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy_8u32(const uint32_t* s, uint32_t* d) {
    uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
    uint32_t a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t L = get_compile_time_arg_val(3);
    constexpr uint32_t BATCH = get_compile_time_arg_val(4);
    constexpr uint32_t R_BLK = get_compile_time_arg_val(5);
    constexpr uint32_t DIAG = get_compile_time_arg_val(6);
    constexpr uint32_t N_LEADERS = get_compile_time_arg_val(7);
    constexpr auto idx_args = TensorAccessorArgs<8>();
    constexpr auto o_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();

    const uint32_t idx_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(5);

    const uint32_t h = get_arg_val<uint32_t>(0);
    const uint32_t rt0 = get_arg_val<uint32_t>(1);
    const uint32_t nrt = get_arg_val<uint32_t>(2);
    if (nrt == 0) return;

    constexpr uint32_t cb_kv_res = 0;
    constexpr uint32_t cb_kv_rm_1 = 3;
    constexpr uint32_t cb_o = 16;
    constexpr uint32_t cb_o_out = 17;
    constexpr uint32_t cb_idx_1 = 20;

    constexpr uint32_t TILE_B = 2048;
    constexpr uint32_t TILE_W = 512;
    constexpr uint32_t K_HALF = K / 2;
    constexpr uint32_t KT_HALF = KT / 2;
    constexpr uint32_t RM_TILES_PER_ROW = 2 * KT_HALF;
    constexpr uint32_t IDX_ROW_B = K * 4;
    constexpr uint32_t IDX_HALF_B = K_HALF * 4;
    constexpr uint32_t KV_ROW_B = 128;

    const auto s_idx = TensorAccessor(idx_args, idx_addr, IDX_ROW_B);
    const auto s_o = TensorAccessor(o_args, o_addr, TILE_B);

    const uint32_t kv_res = get_read_ptr(cb_kv_res);
    if constexpr (N_LEADERS == 0) {
        cb_wait_front(cb_kv_res, 2 * NT);
    } else {
        const int32_t lid = static_cast<int32_t>(get_arg_val<uint32_t>(3));
        const uint32_t t0 = get_arg_val<uint32_t>(4);
        const uint32_t t1 = get_arg_val<uint32_t>(5);
        const uint32_t n_rects = get_arg_val<uint32_t>(6);
        const uint32_t sem_go_addr = get_semaphore(N_LEADERS);
        volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go_addr);
        const uint32_t const_one_addr = get_semaphore(N_LEADERS + 1);
        if (lid >= 0) {
            uint64_t mc_base[8];
            uint32_t mc_nd[8];
            uint32_t rx0[8], ry0[8];
            for (uint32_t r = 0; r < n_rects; ++r) {
                const uint32_t x0 = get_arg_val<uint32_t>(7 + 5 * r + 0);
                const uint32_t y0 = get_arg_val<uint32_t>(7 + 5 * r + 1);
                const uint32_t x1 = get_arg_val<uint32_t>(7 + 5 * r + 2);
                const uint32_t y1 = get_arg_val<uint32_t>(7 + 5 * r + 3);
                mc_nd[r] = get_arg_val<uint32_t>(7 + 5 * r + 4);
                rx0[r] = x0;
                ry0[r] = y0;
                mc_base[r] = (noc_index == 0)
                    ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                    : get_noc_multicast_addr(x1, y1, x0, y0, 0);
            }
            constexpr uint32_t M_PAIRS = 4;  // 8 tiles = 16 KB
            for (uint32_t t = t0; t < t1; t += M_PAIRS) {
                const uint32_t cnt = (t1 - t < M_PAIRS) ? (t1 - t) : M_PAIRS;
                cb_wait_front(cb_kv_res, 2 * (t + cnt));
                const uint32_t off_b = 2 * t * TILE_B;
                const uint32_t nbytes = 2 * cnt * TILE_B;
                for (uint32_t r = 0; r < n_rects; ++r) {
                    if (mc_nd[r] == 1) {
                        noc_async_write(kv_res + off_b, get_noc_addr(rx0[r], ry0[r], kv_res + off_b), nbytes);
                    } else {
                        noc_async_write_multicast(kv_res + off_b, mc_base[r] | (kv_res + off_b), nbytes, mc_nd[r]);
                    }
                }
            }
            noc_async_write_barrier();
            const uint32_t my_sem_addr = get_semaphore(static_cast<uint32_t>(lid));
            for (uint32_t r = 0; r < n_rects; ++r) {
                if (mc_nd[r] == 1) {
                    noc_semaphore_set_remote(const_one_addr, get_noc_addr(rx0[r], ry0[r], my_sem_addr));
                } else {
                    noc_semaphore_set_multicast(const_one_addr, mc_base[r] | my_sem_addr, mc_nd[r], false);
                }
            }
            noc_async_write_barrier();
        }
        // Wait for all other leaders' chunks to land in cb_kv_res, then reset and wake BRISC.
        for (uint32_t l = 0; l < N_LEADERS; ++l) {
            if (static_cast<int32_t>(l) == lid) continue;
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(l));
            noc_semaphore_wait(sp, 1);
            noc_semaphore_set(sp, 0);
        }
        noc_semaphore_set(sem_go, 1);
    }
    if constexpr (DIAG == 4) {
        if constexpr (N_LEADERS == 0) {
            cb_pop_front(cb_kv_res, 2 * NT);
        }
        return;
    }

    const uint32_t base_tile = h * NT;
    const uint64_t kv_res_noc = get_noc_addr(kv_res);
    const uint32_t idx_base_l1 = get_write_ptr(cb_idx_1);
    const uint32_t o_out_base = get_write_ptr(cb_o_out);
    uint32_t batch_seq = 0;

    for (uint32_t ti = 0; ti < nrt; ++ti) {
        const uint32_t rt = rt0 + ti;
        const uint32_t r_tile = rt << 5;
        if (r_tile >= L) break;
        const uint32_t r_cnt = (L - r_tile < 32u) ? (L - r_tile) : 32u;

        // Wait before reusing double-buffered o_out tile slot.
        if (ti >= 2u) noc_async_write_barrier();
        const uint32_t o_out_addr = o_out_base + (ti & 1u) * TILE_B;
        uint32_t* o_out_u32 = reinterpret_cast<uint32_t*>(o_out_addr);

        for (uint32_t off_h = 0; off_h < r_cnt; off_h += R_BLK) {
            const uint32_t h_cnt = (r_cnt - off_h < R_BLK) ? (r_cnt - off_h) : R_BLK;

            // Phase A: gather second K/2 keys for all `h_cnt` rows.
            for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                const uint32_t r_start = r_tile + off_h + hb;
                const uint32_t idx_buf = idx_base_l1 + (batch_seq & 1u) * (BATCH * IDX_HALF_B);
                ++batch_seq;

                for (uint32_t b = 0; b < cur; ++b) {
                    noc_async_read(s_idx.get_noc_addr(r_start + b) + IDX_HALF_B, idx_buf + b * IDX_HALF_B, IDX_HALF_B);
                }
                cb_reserve_back(cb_kv_rm_1, cur * RM_TILES_PER_ROW);
                noc_async_read_barrier();

                if constexpr (DIAG != 1) {
                    uint32_t dst = get_write_ptr(cb_kv_rm_1);
                    noc_async_read_one_packet_set_state(kv_res_noc, KV_ROW_B);
                    for (uint32_t b = 0; b < cur; ++b) {
                        const uint32_t* idx = reinterpret_cast<const uint32_t*>(idx_buf + b * IDX_HALF_B);
                        for (uint32_t s = 0; s < K_HALF; s += 4) {
                            noc_async_read_one_packet_with_state(kv_res + (idx[s + 0] << 7), dst + 0);
                            noc_async_read_one_packet_with_state(kv_res + (idx[s + 1] << 7), dst + 128);
                            noc_async_read_one_packet_with_state(kv_res + (idx[s + 2] << 7), dst + 256);
                            noc_async_read_one_packet_with_state(kv_res + (idx[s + 3] << 7), dst + 384);
                            dst += 512;
                        }
                    }
                    noc_async_read_barrier();
                }
                cb_push_back(cb_kv_rm_1, cur * RM_TILES_PER_ROW);
            }

            // Phase C: collect row r_in directly from cb_o[b] into o_out tile.
            for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                cb_wait_front(cb_o, cur);
                if constexpr (DIAG != 2) {
                    const uint32_t* o_base = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_o));
                    for (uint32_t b = 0; b < cur; ++b) {
                        const uint32_t r_in = off_h + hb + b;
                        const uint32_t off = ((r_in & 16u) << 4) + ((r_in & 15u) << 3);
                        const uint32_t* os = o_base + b * TILE_W + off;
                        uint32_t* od = o_out_u32 + off;
                        copy_8u32(os, od);
                        copy_8u32(os + 128, od + 128);
                    }
                }
                cb_pop_front(cb_o, cur);
            }
        }

        __asm__ volatile("" ::: "memory");
        noc_async_write(o_out_addr, s_o.get_noc_addr(base_tile + rt), TILE_B);
    }
    noc_async_write_barrier();
    if constexpr (N_LEADERS == 0) {
        cb_pop_front(cb_kv_res, 2 * NT);
    }
}
