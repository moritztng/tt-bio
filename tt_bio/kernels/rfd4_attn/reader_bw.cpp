// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn backward reader (tt_bio/rfd4/attn_fused.py):
// Streams Q_chunk, K, bias[0..Qt-1] row-by-row, dO_chunk, V.
// When P_WAYS > 1:
//   - Leader core p=0 reads K and V once from DRAM and forwards them over L1 NOC to workers p=1..P-1
//     (cutting K/V DRAM traffic by P_WAYS!).
//   - Workers send dV_part^T and dK_part^T over L1 NOC to leader p=0 for fp32 accumulation.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t Qt = get_compile_time_arg_val(3);
    constexpr uint32_t P_WAYS = get_compile_time_arg_val(4);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(5);

    constexpr auto q_args = TensorAccessorArgs<6>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto do_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<do_args.next_compile_time_args_offset()>();

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    const auto do_acc = TensorAccessor(do_args, get_common_arg_val<uint32_t>(3));
    const auto bias_acc = TensorAccessor(bias_args, get_common_arg_val<uint32_t>(4));

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);
    const uint32_t p_idx = get_arg_val<uint32_t>(2);
    const uint32_t bshift = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_do = tt::CBIndex::c_3;
    constexpr uint32_t cb_bias = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_5;
    constexpr uint32_t cb_peer_dv = tt::CBIndex::c_18;
    constexpr uint32_t cb_peer_dk = tt::CBIndex::c_19;
    constexpr uint32_t cb_send_part = tt::CBIndex::c_20;

    const uint32_t tb_q = get_tile_size(cb_q);
    const uint32_t tb_k = get_tile_size(cb_k);
    const uint32_t tb_v = get_tile_size(cb_v);
    const uint32_t tb_do = get_tile_size(cb_do);
    const uint32_t tb_bias = get_tile_size(cb_bias);

    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;
    constexpr uint32_t qcol_tiles = Qt * Dt;

    const uint32_t k_l1_base = get_write_ptr(cb_k);
    const uint32_t v_l1_base = get_write_ptr(cb_v);
    const uint32_t peer_dv_base = (P_WAYS > 1) ? get_write_ptr(cb_peer_dv) : 0;
    const uint32_t peer_dk_base = (P_WAYS > 1) ? get_write_ptr(cb_peer_dk) : 0;
    const uint32_t sem_dv_addr = (P_WAYS > 1) ? get_semaphore(0) : 0;
    const uint32_t sem_dk_addr = (P_WAYS > 1) ? get_semaphore(1) : 0;
    const uint32_t sem_k_addr = (P_WAYS > 1) ? get_semaphore(2) : 0;
    const uint32_t sem_v_addr = (P_WAYS > 1) ? get_semaphore(3) : 0;

    bool scaler_ready = false;

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t h = u % H;
        const uint32_t b = u / H;
        const uint32_t r0 = p_idx * Qt;

        // 1. Read Q_chunk (always) and K (DRAM on p==0, L1 recv on p>0 when P_WAYS>1).
        cb_reserve_back(cb_q, qcol_tiles);
        cb_reserve_back(cb_k, col_tiles);
        uint32_t wq = get_write_ptr(cb_q);
        uint32_t wk = get_write_ptr(cb_k);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < Qt; ++r) {
                const uint32_t row_off = (b_row_base + r0 + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, wq += tb_q) {
                    noc_async_read_page(row_off + d, q_acc, wq);
                }
            }
            if (P_WAYS == 1 || p_idx == 0) {
                for (uint32_t r = 0; r < Nt; ++r) {
                    const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                    for (uint32_t d = 0; d < Dt; ++d, wk += tb_k) {
                        noc_async_read_page(row_off + d, k_acc, wk);
                    }
                }
            }
        } else {
            const uint32_t base = u * col_tiles;
            const uint32_t q_base = base + r0 * Dt;
            for (uint32_t i = 0; i < qcol_tiles; ++i, wq += tb_q) {
                noc_async_read_page(q_base + i, q_acc, wq);
            }
            if (P_WAYS == 1 || p_idx == 0) {
                for (uint32_t i = 0; i < col_tiles; ++i, wk += tb_k) {
                    noc_async_read_page(base + i, k_acc, wk);
                }
            }
        }
        if (!scaler_ready) {
            cb_reserve_back(cb_scaler, 1);
            auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
            for (uint32_t i = 0; i < 512; ++i) {
                sp[i] = 0x3f803f80u;
            }
            cb_push_back(cb_scaler, 1);
            scaler_ready = true;
        }
        noc_async_read_barrier();
        if constexpr (P_WAYS > 1) {
            const uint32_t kv_bytes = col_tiles * tb_k;
            if (p_idx == 0) {
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(4 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(5 + 2 * q);
                    noc_async_write(k_l1_base, get_noc_addr(px, py, k_l1_base), kv_bytes);
                }
                noc_async_write_barrier();
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(4 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(5 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_k_addr), 1);
                }
            } else {
                auto* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_k_addr);
                noc_semaphore_wait(sk, 1);
                noc_semaphore_set(sk, 0);
            }
        }
        cb_push_back(cb_q, qcol_tiles);
        cb_push_back(cb_k, col_tiles);

        // 2. Stream bias rows one by one while compute runs Q @ K^T and softmax.
        const uint32_t bias_base = (u * Nt + r0) * Nt;
        for (uint32_t r = 0; r < Qt; ++r) {
            cb_reserve_back(cb_bias, Nt);
            const uint32_t wb = get_write_ptr(cb_bias);
            const uint32_t row_off = bias_base + r * Nt;
            uint32_t j = bshift;
            for (uint32_t t = 0; t < Nt; ++t) {
                noc_async_read_page(row_off + j, bias_acc, wb + j * tb_bias);
                if (++j == Nt) j = 0;
            }
            noc_async_read_barrier();
            cb_push_back(cb_bias, Nt);
        }

        // 3. Read dO_chunk (always) and V (DRAM on p==0, L1 recv on p>0 when P_WAYS>1).
        cb_reserve_back(cb_do, qcol_tiles);
        cb_reserve_back(cb_v, col_tiles);
        uint32_t wdo = get_write_ptr(cb_do);
        uint32_t wv = get_write_ptr(cb_v);
        if constexpr (layout_bnhd) {
            const uint32_t b_row_base = b * Nt;
            const uint32_t h_col = h * Dt;
            for (uint32_t r = 0; r < Qt; ++r) {
                const uint32_t row_off = (b_row_base + r0 + r) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, wdo += tb_do) {
                    noc_async_read_page(row_off + d, do_acc, wdo);
                }
            }
            if (P_WAYS == 1 || p_idx == 0) {
                for (uint32_t r = 0; r < Nt; ++r) {
                    const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                    for (uint32_t d = 0; d < Dt; ++d, wv += tb_v) {
                        noc_async_read_page(row_off + d, v_acc, wv);
                    }
                }
            }
        } else {
            const uint32_t base = u * col_tiles;
            const uint32_t do_base = base + r0 * Dt;
            for (uint32_t i = 0; i < qcol_tiles; ++i, wdo += tb_do) {
                noc_async_read_page(do_base + i, do_acc, wdo);
            }
            if (P_WAYS == 1 || p_idx == 0) {
                for (uint32_t i = 0; i < col_tiles; ++i, wv += tb_v) {
                    noc_async_read_page(base + i, v_acc, wv);
                }
            }
        }
        noc_async_read_barrier();
        if constexpr (P_WAYS > 1) {
            const uint32_t kv_bytes = col_tiles * tb_v;
            if (p_idx == 0) {
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(4 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(5 + 2 * q);
                    noc_async_write(v_l1_base, get_noc_addr(px, py, v_l1_base), kv_bytes);
                }
                noc_async_write_barrier();
                for (uint32_t q = 0; q < P_WAYS - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(4 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(5 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_v_addr), 1);
                }
            } else {
                auto* sv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_v_addr);
                noc_semaphore_wait(sv, 1);
                noc_semaphore_set(sv, 0);
            }
        }
        cb_push_back(cb_do, qcol_tiles);
        cb_push_back(cb_v, col_tiles);

        // 4. P_WAYS > 1 cross-core L1 reduction of dV_part then dK_part (col_tiles fp32 tiles each).
        if constexpr (P_WAYS > 1) {
            constexpr uint32_t PART_BYTES = col_tiles * 4096;
            if (p_idx > 0) {
                const uint32_t lx = get_arg_val<uint32_t>(4);
                const uint32_t ly = get_arg_val<uint32_t>(5);
                cb_wait_front(cb_send_part, col_tiles);
                noc_async_write(
                    get_read_ptr(cb_send_part),
                    get_noc_addr(lx, ly, peer_dv_base + (p_idx - 1) * PART_BYTES),
                    PART_BYTES);
                noc_async_write_barrier();
                cb_pop_front(cb_send_part, col_tiles);
                noc_semaphore_inc(get_noc_addr(lx, ly, sem_dv_addr), 1);

                cb_wait_front(cb_send_part, col_tiles);
                noc_async_write(
                    get_read_ptr(cb_send_part),
                    get_noc_addr(lx, ly, peer_dk_base + (p_idx - 1) * PART_BYTES),
                    PART_BYTES);
                noc_async_write_barrier();
                cb_pop_front(cb_send_part, col_tiles);
                noc_semaphore_inc(get_noc_addr(lx, ly, sem_dk_addr), 1);
            } else {
                cb_reserve_back(cb_peer_dv, (P_WAYS - 1) * col_tiles);
                auto* sv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_dv_addr);
                noc_semaphore_wait(sv, P_WAYS - 1);
                noc_semaphore_set(sv, 0);
                cb_push_back(cb_peer_dv, (P_WAYS - 1) * col_tiles);

                cb_reserve_back(cb_peer_dk, (P_WAYS - 1) * col_tiles);
                auto* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_dk_addr);
                noc_semaphore_wait(sk, P_WAYS - 1);
                noc_semaphore_set(sk, 0);
                cb_push_back(cb_peer_dk, (P_WAYS - 1) * col_tiles);
            }
        }
    }
}
