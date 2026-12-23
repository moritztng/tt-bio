// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sparse_atom_sdpa_v4: BRISC (NOC_0) reader + half-key 128B interleaved [K_j|V_j] gatherer.
//   1. Init (once/core): streams K[h,t] and V[h,t] pairs into cb_kv_in (width 2 tiles = [32,64] bf16).
//      TRISC untilizes width-2 -> cb_kv_res where row j is contiguous 128B [K_j | V_j].
//   2. Per query tile rt: reads full Q tile (1 tile) and full bias tiles (KT tiles) with ZERO row scatter.
//   3. Per half-tile (R_BLK=16) and batch (BATCH=4):
//      - Reads first K/2 uint32s (256B) of idx[r] per row.
//      - Gathers K/2 interleaved [K_j|V_j] 128B rows per query row via 1x 128B NOC one-packet reads.
//      - Overlaps delayed copy of row r_in from cb_sc_row[0..KT-1] into cb_sc_packed[0..KT-1]
//        (16x-32x fewer softmax tiles on TRISC).
#include "api/dataflow/dataflow_api.h"

static FORCE_INLINE void copy_8u32(const uint32_t* s, uint32_t* d) {
    uint32_t a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3];
    uint32_t a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3;
    d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
}

static FORCE_INLINE void scatter_sc_rows(
    uint32_t sc_row_base,
    uint32_t sc_packed_base,
    uint32_t r_start_in,
    uint32_t cnt,
    uint32_t kt_n
) {
    constexpr uint32_t TILE_W = 512;
    const uint32_t* src_base = reinterpret_cast<const uint32_t*>(sc_row_base);
    uint32_t* dst_base = reinterpret_cast<uint32_t*>(sc_packed_base);
    for (uint32_t b = 0; b < cnt; ++b) {
        const uint32_t r_in = r_start_in + b;
        const uint32_t off = ((r_in & 16u) << 4) + ((r_in & 15u) << 3);
        for (uint32_t kt = 0; kt < kt_n; ++kt) {
            const uint32_t* s = src_base + (b * kt_n + kt) * TILE_W + off;
            uint32_t* d = dst_base + kt * TILE_W + off;
            copy_8u32(s, d);
            copy_8u32(s + 128, d + 128);
        }
    }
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
    constexpr auto q_args = TensorAccessorArgs<8>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t h = get_arg_val<uint32_t>(0);
    const uint32_t rt0 = get_arg_val<uint32_t>(1);
    const uint32_t nrt = get_arg_val<uint32_t>(2);
    if (nrt == 0) return;

    constexpr uint32_t cb_kv_res = 0;
    constexpr uint32_t cb_kv_in = 1;
    constexpr uint32_t cb_kv_rm_0 = 2;
    constexpr uint32_t cb_q_in = 6;
    constexpr uint32_t cb_b_in = 8;
    constexpr uint32_t cb_sc_row = 9;
    constexpr uint32_t cb_sc_packed = 10;
    constexpr uint32_t cb_one = 18;
    constexpr uint32_t cb_idx_0 = 19;

    constexpr uint32_t TILE_B = 2048;
    constexpr uint32_t TILE_W = 512;
    constexpr uint32_t K_HALF = K / 2;
    constexpr uint32_t KT_HALF = KT / 2;
    constexpr uint32_t RM_TILES_PER_ROW = 2 * KT_HALF;  // [K_HALF, 64] bf16
    constexpr uint32_t IDX_ROW_B = K * 4;
    constexpr uint32_t IDX_HALF_B = K_HALF * 4;
    constexpr uint32_t KV_ROW_B = 128;

    const auto s_q = TensorAccessor(q_args, q_addr, TILE_B);
    const auto s_k = TensorAccessor(k_args, k_addr, TILE_B);
    const auto s_v = TensorAccessor(v_args, v_addr, TILE_B);
    const auto s_b = TensorAccessor(b_args, b_addr, TILE_B);
    const auto s_idx = TensorAccessor(idx_args, idx_addr, IDX_ROW_B);

    // Fill scaler tile with bf16(1.0) once for reduce_tile.
    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* one_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t w = 0; w < TILE_W; ++w) one_p[w] = 0x3F803F80u;
    cb_push_back(cb_one, 1);

    // Init: stream interleaved [K[h,t], V[h,t]] pairs for TRISC width-2 untilize into cb_kv_res.
    const uint32_t base_tile = h * NT;
    if constexpr (N_LEADERS == 0) {
        constexpr uint32_t U_PAIRS = 8;  // 16 tiles = 32 KB
        for (uint32_t t = 0; t < NT; t += U_PAIRS) {
            const uint32_t cnt = (NT - t < U_PAIRS) ? (NT - t) : U_PAIRS;
            cb_reserve_back(cb_kv_in, 2 * cnt);
            const uint32_t p = get_write_ptr(cb_kv_in);
            for (uint32_t i = 0; i < cnt; ++i) {
                noc_async_read(s_k.get_noc_addr(base_tile + t + i), p + (2 * i) * TILE_B, TILE_B);
                noc_async_read(s_v.get_noc_addr(base_tile + t + i), p + (2 * i + 1) * TILE_B, TILE_B);
            }
            noc_async_read_barrier();
            cb_push_back(cb_kv_in, 2 * cnt);
        }
        cb_wait_front(cb_kv_res, 2 * NT);
    } else {
        const int32_t lid = static_cast<int32_t>(get_arg_val<uint32_t>(3));
        const uint32_t t0 = get_arg_val<uint32_t>(4);
        const uint32_t t1 = get_arg_val<uint32_t>(5);
        constexpr uint32_t U_PAIRS = 4;  // 8 tiles = 16 KB
        if (lid >= 0) {
            for (uint32_t t = t0; t < t1; t += U_PAIRS) {
                const uint32_t cnt = (t1 - t < U_PAIRS) ? (t1 - t) : U_PAIRS;
                cb_reserve_back(cb_kv_in, 2 * cnt);
                const uint32_t p = get_write_ptr(cb_kv_in);
                for (uint32_t i = 0; i < cnt; ++i) {
                    noc_async_read(s_k.get_noc_addr(base_tile + t + i), p + (2 * i) * TILE_B, TILE_B);
                    noc_async_read(s_v.get_noc_addr(base_tile + t + i), p + (2 * i + 1) * TILE_B, TILE_B);
                }
                noc_async_read_barrier();
                cb_push_back(cb_kv_in, 2 * cnt);
            }
        }
        // NCRISC clears peer semaphores and sets sem_go (id = N_LEADERS) once all leaders' chunks are in L1.
        volatile tt_l1_ptr uint32_t* sem_go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(N_LEADERS));
        noc_semaphore_wait(sem_go, 1);
        noc_semaphore_set(sem_go, 0);
    }
    if constexpr (DIAG == 4) {
        return;
    }

    const uint32_t kv_res = get_read_ptr(cb_kv_res);
    const uint64_t kv_res_noc = get_noc_addr(kv_res);
    const uint32_t idx_base_l1 = get_write_ptr(cb_idx_0);
    uint32_t batch_seq = 0;

    for (uint32_t ti = 0; ti < nrt; ++ti) {
        const uint32_t rt = rt0 + ti;
        const uint32_t r_tile = rt << 5;
        if (r_tile >= L) break;
        const uint32_t r_cnt = (L - r_tile < 32u) ? (L - r_tile) : 32u;

        // Read full Q tile (1 tile) + full bias tiles (KT tiles) directly.
        cb_reserve_back(cb_q_in, 1);
        cb_reserve_back(cb_b_in, KT);
        const uint32_t q_ptr = get_write_ptr(cb_q_in);
        const uint32_t b_ptr = get_write_ptr(cb_b_in);
        noc_async_read(s_q.get_noc_addr(base_tile + rt), q_ptr, TILE_B);
        const uint32_t b_tile_base = (base_tile + rt) * KT;
        for (uint32_t kt = 0; kt < KT; ++kt) {
            noc_async_read(s_b.get_noc_addr(b_tile_base + kt), b_ptr + kt * TILE_B, TILE_B);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q_in, 1);
        cb_push_back(cb_b_in, KT);

        for (uint32_t off_h = 0; off_h < r_cnt; off_h += R_BLK) {
            const uint32_t h_cnt = (r_cnt - off_h < R_BLK) ? (r_cnt - off_h) : R_BLK;

            if constexpr (DIAG != 2) {
                cb_reserve_back(cb_sc_packed, KT);
            }
            const uint32_t sc_p_base = (DIAG != 2) ? get_write_ptr(cb_sc_packed) : 0;
            uint32_t prev_r = 0;
            uint32_t prev_cur = 0;

            for (uint32_t hb = 0; hb < h_cnt; hb += BATCH) {
                const uint32_t cur = (h_cnt - hb < BATCH) ? (h_cnt - hb) : BATCH;
                const uint32_t r_start = r_tile + off_h + hb;
                const uint32_t idx_buf = idx_base_l1 + (batch_seq & 1u) * (BATCH * IDX_HALF_B);
                ++batch_seq;

                // 1. Read first K/2 indices (256B/row).
                for (uint32_t b = 0; b < cur; ++b) {
                    noc_async_read(s_idx.get_noc_addr(r_start + b), idx_buf + b * IDX_HALF_B, IDX_HALF_B);
                }
                cb_reserve_back(cb_kv_rm_0, cur * RM_TILES_PER_ROW);
                noc_async_read_barrier();

                // 2. Gather K/2 interleaved [K_j|V_j] 128B rows per query row.
                if constexpr (DIAG != 1) {
                    uint32_t dst = get_write_ptr(cb_kv_rm_0);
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
                cb_push_back(cb_kv_rm_0, cur * RM_TILES_PER_ROW);

                // 3. Delayed scatter of previous batch's Q@K^T row r_in -> cb_sc_packed.
                if constexpr (DIAG != 2) {
                    if (prev_cur > 0) {
                        const uint32_t sc_cnt = prev_cur * KT;
                        cb_wait_front(cb_sc_row, sc_cnt);
                        scatter_sc_rows(get_read_ptr(cb_sc_row), sc_p_base, prev_r, prev_cur, KT);
                        cb_pop_front(cb_sc_row, sc_cnt);
                    }
                    prev_r = off_h + hb;
                    prev_cur = cur;
                }
            }

            if constexpr (DIAG != 2) {
                if (prev_cur > 0) {
                    const uint32_t sc_cnt = prev_cur * KT;
                    cb_wait_front(cb_sc_row, sc_cnt);
                    scatter_sc_rows(get_read_ptr(cb_sc_row), sc_p_base, prev_r, prev_cur, KT);
                    cb_pop_front(cb_sc_row, sc_cnt);
                }
                __asm__ volatile("" ::: "memory");
                cb_push_back(cb_sc_packed, KT);
            }
        }
    }
}
