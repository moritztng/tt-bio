// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) reader.
// Fills 1-tile bf16 scaler for hardware FPU reduce_tile<REDUCE_ROW>; hardware unary_bcast<ROW>
// handles gamma in compute; reader only broadcasts col-0 of 1-tile rstd and 1-tile b.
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
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t VC = get_compile_time_arg_val(3);
    constexpr uint32_t DO_RMS = get_compile_time_arg_val(4);
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(5);
    constexpr uint32_t SCALER = get_compile_time_arg_val(6);
    constexpr uint32_t H = Kt / DT;

    constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3,
                       cb_cos = 5, cb_sin = 6,
                       cb_rstd_raw = 8, cb_rstd = 9,
                       cb_b_raw = 11, cb_b = 12, cb_v = 21;

    constexpr auto dqh_args = TensorAccessorArgs<7>();
    constexpr auto dkh_args = TensorAccessorArgs<dqh_args.next_compile_time_args_offset()>();
    constexpr auto dvh_args = TensorAccessorArgs<dkh_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<dvh_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const auto sdqh = TensorAccessor(dqh_args, get_common_arg_val<uint32_t>(0));
    const auto sdkh = TensorAccessor(dkh_args, get_common_arg_val<uint32_t>(1));
    const auto sdvh = TensorAccessor(dvh_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);

    if (passthrough) {
        const uint32_t tv = get_tile_size(cb_v);
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t r = first_row + i;
            const uint32_t b = r / LT;
            const uint32_t lt = r - b * LT;
            for (uint32_t c0 = 0; c0 < Kt; c0 += VC) {
                cb_reserve_back(cb_v, VC);
                uint32_t w = get_write_ptr(cb_v);
                if (role == 0) {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) {
                        const uint32_t h = (c0 + c) / DT, s = (c0 + c) - h * DT;
                        noc_async_read_page(((b * H + h) * LT + lt) * DT + s, sdqh, w);
                    }
                } else if (role == 1) {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) {
                        const uint32_t h = (c0 + c) / DT, s = (c0 + c) - h * DT;
                        noc_async_read_page(((b * H + h) * LT + lt) * DT + s, sdkh, w);
                    }
                } else {
                    for (uint32_t c = 0; c < VC; ++c, w += tv) {
                        const uint32_t h = (c0 + c) / DT, s = (c0 + c) - h * DT;
                        noc_async_read_page(((b * H + h) * LT + lt) * DT + s, sdvh, w);
                    }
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
            const auto sgq = TensorAccessor(gq_args, get_common_arg_val<uint32_t>(5));
            for (uint32_t c = 0; c < Kt; ++c, w += tg) noc_async_read_page(c, sgq, w);
        } else {
            const auto sgk = TensorAccessor(gk_args, get_common_arg_val<uint32_t>(6));
            for (uint32_t c = 0; c < Kt; ++c, w += tg) noc_async_read_page(c, sgk, w);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gamma, Kt);
    }

    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(3));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(4));
    const auto scos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(7));
    const auto ssin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(8));
    const uint32_t tg_in = get_tile_size(cb_g);

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t r = first_row + i;
        const uint32_t b = r / LT;
        const uint32_t lt = r - b * LT;

        cb_reserve_back(cb_g, Kt);
        uint32_t wg = get_write_ptr(cb_g);
        if (role == 0) {
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t hp = ((b * H + h) * LT + lt) * DT;
                for (uint32_t s = 0; s < DT; ++s, wg += tg_in) noc_async_read_page(hp + s, sdqh, wg);
            }
        } else {
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t hp = ((b * H + h) * LT + lt) * DT;
                for (uint32_t s = 0; s < DT; ++s, wg += tg_in) noc_async_read_page(hp + s, sdkh, wg);
            }
        }
        if constexpr (DO_ROPE) {
            cb_reserve_back(cb_cos, 1);
            cb_reserve_back(cb_sin, 1);
            noc_async_read_page(lt * 2, scos, get_write_ptr(cb_cos));
            noc_async_read_page(lt * 2, ssin, get_write_ptr(cb_sin));
        }
        if constexpr (DO_RMS) {
            const uint32_t tx = get_tile_size(cb_x);
            cb_reserve_back(cb_x, Kt);
            uint32_t wx = get_write_ptr(cb_x);
            const uint32_t rb = r * Kt;
            if (role == 0) {
                for (uint32_t c = 0; c < Kt; ++c, wx += tx) noc_async_read_page(rb + c, sq, wx);
            } else {
                for (uint32_t c = 0; c < Kt; ++c, wx += tx) noc_async_read_page(rb + c, sk, wx);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_g, Kt);
        if constexpr (DO_ROPE) {
            cb_push_back(cb_cos, 1);
            cb_push_back(cb_sin, 1);
        }
        if constexpr (DO_RMS) {
            cb_push_back(cb_x, Kt);
            broadcast_col0_fp32(cb_rstd_raw, cb_rstd);
            broadcast_col0_fp32(cb_b_raw, cb_b);
        }
    }
}
