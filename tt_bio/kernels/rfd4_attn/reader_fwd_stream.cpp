// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn row-streamed forward reader (v2, tt_bio/rfd4/attn_fused.py):
// Loads K and V ONCE per unit (or once per head via KV_SHARE across peer chunks), and streams
// Q_r (Dt tiles) and bias_r (Nt tiles) one query tile-row at a time with double-buffering so
// row r+1's DRAM reads overlap row r's compute. Eliminates cb_s and cb_p from L1 (~248 KB total
// at N=352, fitting Qt=Nt=11 in a single 64-core round at 336 b4 with zero wasted rows).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t Qt = get_compile_time_arg_val(3);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(4);
    constexpr uint32_t KV_SHARE = get_compile_time_arg_val(5);
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(6);
    constexpr uint32_t TAIL_VALID = get_compile_time_arg_val(7);
    constexpr uint32_t MASK_VAL_BF16 = get_compile_time_arg_val(8);

    constexpr auto q_args = TensorAccessorArgs<9>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto mask_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto k_acc = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto v_acc = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    const auto bias_acc = TensorAccessor(bias_args, get_common_arg_val<uint32_t>(3));
    const auto mask_acc = TensorAccessor(mask_args, (HAS_MASK == 1) ? get_common_arg_val<uint32_t>(4) : 0);

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);
    const uint32_t bshift = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_q = tt::CBIndex::c_0;
    constexpr uint32_t cb_k = tt::CBIndex::c_1;
    constexpr uint32_t cb_v = tt::CBIndex::c_2;
    constexpr uint32_t cb_bias = tt::CBIndex::c_3;
    constexpr uint32_t cb_scaler = tt::CBIndex::c_4;
    constexpr uint32_t cb_mask = tt::CBIndex::c_11;

    const uint32_t tb_q = get_tile_size(cb_q);
    const uint32_t tb_k = get_tile_size(cb_k);
    const uint32_t tb_v = get_tile_size(cb_v);
    const uint32_t tb_bias = get_tile_size(cb_bias);
    const uint32_t tb_mask = (HAS_MASK == 1) ? get_tile_size(cb_mask) : 0;

    constexpr uint32_t nq_chunks = (Nt + Qt - 1) / Qt;
    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;

    const uint32_t k_l1_base = get_write_ptr(cb_k);
    const uint32_t v_l1_base = get_write_ptr(cb_v);
    const uint32_t sem_k_addr = KV_SHARE ? get_semaphore(0) : 0;
    const uint32_t sem_v_addr = KV_SHARE ? get_semaphore(1) : 0;

    bool scaler_ready = false;

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t qc = u % nq_chunks;
        const uint32_t bh = u / nq_chunks;
        const uint32_t h = bh % H;
        const uint32_t b = bh / H;
        const uint32_t r0 = qc * Qt;
        const uint32_t q_len = (r0 + Qt <= Nt) ? Qt : (Nt - r0);
        const uint32_t bh_base = bh * col_tiles;
        const uint32_t b_row_base = b * Nt;
        const uint32_t h_col = h * Dt;
        const uint32_t bh_nt = bh * Nt;
        const uint32_t b_nt = b * Nt;

        // 1. Fetch K (DRAM on qc==0 or !KV_SHARE; L1 recv on qc>0) and row 0 of Q + bias.
        cb_reserve_back(cb_k, col_tiles);
        cb_reserve_back(cb_q, Dt);
        cb_reserve_back(cb_bias, Nt);
        uint32_t wk = get_write_ptr(cb_k);
        uint32_t wq = get_write_ptr(cb_q);
        uint32_t wb = get_write_ptr(cb_bias);
        uint32_t wm = 0;
        if constexpr (HAS_MASK == 1) {
            cb_reserve_back(cb_mask, Nt);
            wm = get_write_ptr(cb_mask);
        }

        if constexpr (layout_bnhd) {
            const uint32_t q0_off = (b_row_base + r0) * hd_tiles + h_col;
            for (uint32_t d = 0; d < Dt; ++d, wq += tb_q) {
                noc_async_read_page(q0_off + d, q_acc, wq);
            }
            if (!KV_SHARE || qc == 0) {
                for (uint32_t r = 0; r < Nt; ++r) {
                    const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                    for (uint32_t d = 0; d < Dt; ++d, wk += tb_k) {
                        noc_async_read_page(row_off + d, k_acc, wk);
                    }
                }
            }
        } else {
            const uint32_t q0_off = bh_base + r0 * Dt;
            for (uint32_t d = 0; d < Dt; ++d, wq += tb_q) {
                noc_async_read_page(q0_off + d, q_acc, wq);
            }
            if (!KV_SHARE || qc == 0) {
                for (uint32_t i = 0; i < col_tiles; ++i, wk += tb_k) {
                    noc_async_read_page(bh_base + i, k_acc, wk);
                }
            }
        }
        {
            const uint32_t row_off = (bh_nt + r0) * Nt;
            const uint32_t m_off = (b_nt + r0) * Nt;
            uint32_t j = bshift;
            for (uint32_t t = 0; t < Nt; ++t) {
                noc_async_read_page(row_off + j, bias_acc, wb + j * tb_bias);
                if constexpr (HAS_MASK == 1) {
                    noc_async_read_page(m_off + j, mask_acc, wm + j * tb_mask);
                }
                if (++j == Nt) j = 0;
            }
        }

        if (!scaler_ready) {
            cb_reserve_back(cb_scaler, 1);
            auto* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
            for (uint32_t i = 0; i < 512; ++i) {
                sp[i] = 0x3f803f80u;
            }
            cb_push_back(cb_scaler, 1);
            if constexpr (HAS_MASK == 2) {
                cb_reserve_back(cb_mask, 1);
                auto* mp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mask));
                for (uint32_t f = 0; f < 4; ++f) {
                    const uint32_t c0 = (f & 1) ? 16 : 0;
                    for (uint32_t row = 0; row < 16; ++row) {
                        const uint32_t base_w = f * 128 + row * 8;
                        for (uint32_t k = 0; k < 8; ++k) {
                            const uint32_t c_even = c0 + 2 * k;
                            const uint32_t v0 = (c_even >= TAIL_VALID) ? MASK_VAL_BF16 : 0u;
                            const uint32_t v1 = (c_even + 1 >= TAIL_VALID) ? MASK_VAL_BF16 : 0u;
                            mp[base_w + k] = (v1 << 16) | v0;
                        }
                    }
                }
                cb_push_back(cb_mask, 1);
            }
            scaler_ready = true;
        }
        noc_async_read_barrier();
        if constexpr (KV_SHARE) {
            const uint32_t kv_bytes = col_tiles * tb_k;
            if (qc == 0) {
                for (uint32_t q = 0; q < nq_chunks - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(3 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(4 + 2 * q);
                    noc_async_write(k_l1_base, get_noc_addr(px, py, k_l1_base), kv_bytes);
                }
                noc_async_write_barrier();
                for (uint32_t q = 0; q < nq_chunks - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(3 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(4 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_k_addr), 1);
                }
            } else {
                auto* sk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_k_addr);
                noc_semaphore_wait(sk, 1);
                noc_semaphore_set(sk, 0);
            }
        }
        cb_push_back(cb_k, col_tiles);
        cb_push_back(cb_q, Dt);
        cb_push_back(cb_bias, Nt);
        if constexpr (HAS_MASK == 1) {
            cb_push_back(cb_mask, Nt);
        }

        // 2. Fetch V while compute runs row 0's Q_0 @ K^T + softmax!
        cb_reserve_back(cb_v, col_tiles);
        if (!KV_SHARE || qc == 0) {
            uint32_t wv = get_write_ptr(cb_v);
            if constexpr (layout_bnhd) {
                for (uint32_t r = 0; r < Nt; ++r) {
                    const uint32_t row_off = (b_row_base + r) * hd_tiles + h_col;
                    for (uint32_t d = 0; d < Dt; ++d, wv += tb_v) {
                        noc_async_read_page(row_off + d, v_acc, wv);
                    }
                }
            } else {
                for (uint32_t i = 0; i < col_tiles; ++i, wv += tb_v) {
                    noc_async_read_page(bh_base + i, v_acc, wv);
                }
            }
            noc_async_read_barrier();
            if constexpr (KV_SHARE) {
                const uint32_t kv_bytes = col_tiles * tb_v;
                for (uint32_t q = 0; q < nq_chunks - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(3 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(4 + 2 * q);
                    noc_async_write(v_l1_base, get_noc_addr(px, py, v_l1_base), kv_bytes);
                }
                noc_async_write_barrier();
                for (uint32_t q = 0; q < nq_chunks - 1; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(3 + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(4 + 2 * q);
                    noc_semaphore_inc(get_noc_addr(px, py, sem_v_addr), 1);
                }
            }
        } else {
            auto* sv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_v_addr);
            noc_semaphore_wait(sv, 1);
            noc_semaphore_set(sv, 0);
        }
        cb_push_back(cb_v, col_tiles);

        // 3. Stream remaining query rows r = 1 .. q_len - 1 (double-buffered Q_r + bias_r).
        for (uint32_t r = 1; r < q_len; ++r) {
            const uint32_t rr = r0 + r;
            cb_reserve_back(cb_q, Dt);
            cb_reserve_back(cb_bias, Nt);
            wq = get_write_ptr(cb_q);
            wb = get_write_ptr(cb_bias);
            if constexpr (HAS_MASK == 1) {
                cb_reserve_back(cb_mask, Nt);
                wm = get_write_ptr(cb_mask);
            }
            if constexpr (layout_bnhd) {
                const uint32_t qr_off = (b_row_base + rr) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, wq += tb_q) {
                    noc_async_read_page(qr_off + d, q_acc, wq);
                }
            } else {
                const uint32_t qr_off = bh_base + rr * Dt;
                for (uint32_t d = 0; d < Dt; ++d, wq += tb_q) {
                    noc_async_read_page(qr_off + d, q_acc, wq);
                }
            }
            const uint32_t row_off = (bh_nt + rr) * Nt;
            const uint32_t m_off = (b_nt + rr) * Nt;
            uint32_t j = bshift;
            for (uint32_t t = 0; t < Nt; ++t) {
                noc_async_read_page(row_off + j, bias_acc, wb + j * tb_bias);
                if constexpr (HAS_MASK == 1) {
                    noc_async_read_page(m_off + j, mask_acc, wm + j * tb_mask);
                }
                if (++j == Nt) j = 0;
            }
            noc_async_read_barrier();
            cb_push_back(cb_q, Dt);
            cb_push_back(cb_bias, Nt);
            if constexpr (HAS_MASK == 1) {
                cb_push_back(cb_mask, Nt);
            }
        }
    }
}
