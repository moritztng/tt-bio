// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV (+ optional QK-RMSNorm + optional NeoX RoPE) + Head-Split forward reader.
// Disjoint core roles:
//   role == 0 (Q): reads flat q, q_gamma, optional cos/sin, fills 1-tile bf16 scaler for FPU
//                  reduce_tile, plus broadcasts col-0 of 1-tile rstd when X_FP32=1.
//   role == 1 (K): reads flat k, k_gamma, optional cos/sin, fills 1-tile bf16 scaler,
//                  plus broadcasts col-0 of 1-tile rstd when X_FP32=1.
//   role == 2 (V): streams flat v into cb_v (zero compute).
#include "api/dataflow/dataflow_api.h"

static inline void fill_tile_bf16(uint32_t cb, uint32_t packed_pair) {
    cb_reserve_back(cb, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 512; ++i) {
        p[i] = packed_pair;
    }
    cb_push_back(cb, 1);
}

static inline void broadcast_col0_fp32(uint32_t src_cb, uint32_t dst_cb) {
    cb_wait_front(src_cb, 1);
    cb_reserve_back(dst_cb, 1);
    auto* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(src_cb));
    auto* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(dst_cb));
    for (uint32_t i = 0; i < 32; ++i) {
        const uint32_t left = (i < 16 ? 0 : 512) + (i & 15) * 16;
        const uint32_t v = s[left];
        for (uint32_t j = 0; j < 16; ++j) {
            d[left + j] = v;
            d[left + 256 + j] = v;
        }
    }
    cb_push_back(dst_cb, 1);
    cb_pop_front(src_cb, 1);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);       // 0=Q, 1=K, 2=V
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t LT = get_compile_time_arg_val(1);
    constexpr uint32_t VC = get_compile_time_arg_val(2);
    constexpr uint32_t RS = get_compile_time_arg_val(3);
    constexpr uint32_t TO = get_compile_time_arg_val(4);
    constexpr uint32_t DO_RMS = get_compile_time_arg_val(5);
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(6);
    constexpr uint32_t SCALER = get_compile_time_arg_val(7);
    constexpr uint32_t X_FP32 = get_compile_time_arg_val(8);

    constexpr uint32_t cb_x = 0, cb_cos = 1, cb_sin = 2, cb_gamma = 3, cb_scaler = 4,
                       cb_rstd_raw = 8, cb_rstd = 9, cb_v = 21;

    constexpr auto q_args = TensorAccessorArgs<9>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto sv = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);
    const uint32_t col_off = role * TO;

    if (passthrough) {
        const uint32_t tv = get_tile_size(cb_v);
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t row_base = (first_row + i) * RS + col_off;
            for (uint32_t c0 = 0; c0 < Kt; c0 += VC) {
                cb_reserve_back(cb_v, VC);
                uint32_t w = get_write_ptr(cb_v);
                if (role == 0) {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) noc_async_read_page(row_base + c0 + c, sq, w);
                } else if (role == 1) {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) noc_async_read_page(row_base + c0 + c, sk, w);
                } else {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) noc_async_read_page(row_base + c0 + c, sv, w);
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, VC);
            }
        }
        return;
    }

    if constexpr (DO_RMS) {
        fill_tile_bf16(cb_scaler, SCALER);
        const uint32_t tg = get_tile_size(cb_gamma);
        cb_reserve_back(cb_gamma, Kt);
        uint32_t w = get_write_ptr(cb_gamma);
        if (role == 0) {
            const auto sgq = TensorAccessor(gq_args, get_common_arg_val<uint32_t>(3));
            for (uint32_t c = 0; c < Kt; ++c, w += tg) noc_async_read_page(c, sgq, w);
        } else {
            const auto sgk = TensorAccessor(gk_args, get_common_arg_val<uint32_t>(4));
            for (uint32_t c = 0; c < Kt; ++c, w += tg) noc_async_read_page(c, sgk, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gamma, Kt);
    }

    const auto scos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(5));
    const auto ssin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(6));
    const uint32_t tx = get_tile_size(cb_x);

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t r = first_row + i;
        const uint32_t row_base = r * RS + col_off;
        cb_reserve_back(cb_x, Kt);
        uint32_t wx = get_write_ptr(cb_x);
        if (role == 0) {
            for (uint32_t c = 0; c < Kt; ++c, wx += tx) noc_async_read_page(row_base + c, sq, wx);
        } else {
            for (uint32_t c = 0; c < Kt; ++c, wx += tx) noc_async_read_page(row_base + c, sk, wx);
        }
        if constexpr (DO_ROPE) {
            const uint32_t lt = r % LT;
            cb_reserve_back(cb_cos, 1);
            cb_reserve_back(cb_sin, 1);
            noc_async_read_page(lt * 2, scos, get_write_ptr(cb_cos));
            noc_async_read_page(lt * 2, ssin, get_write_ptr(cb_sin));
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, Kt);
        if constexpr (DO_ROPE) {
            cb_push_back(cb_cos, 1);
            cb_push_back(cb_sin, 1);
        }
        if constexpr (DO_RMS && (X_FP32 || DO_ROPE)) {
            broadcast_col0_fp32(cb_rstd_raw, cb_rstd);
        }
    }
}
