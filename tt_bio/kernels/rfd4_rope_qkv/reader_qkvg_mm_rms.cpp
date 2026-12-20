// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Weight-pinned Q/K/V/G fused projection + QK-RMSNorm + Head-Split forward reader.
// Each core belongs to one role (0=Q, 1=K, 2=V, 3=G). One sender core per role
// (local_core == 0) reads its [K, C] bfp8 weight chunk (612 KB for RFD4) + bias
// (+ gamma for Q/K) from DRAM once and multicasts them via weight_mcast::send_rects
// to every peer in its role (reducing DRAM weight reads 18x on WH 8x9, 27.5x on BH 11x10).
#include "api/dataflow/dataflow_api.h"
#include "../common/weight_mcast.hpp"

static inline void fill_tile_bf16(uint32_t cb, uint32_t packed_pair) {
    cb_reserve_back(cb, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 512; ++i) {
        p[i] = packed_pair;
    }
    cb_push_back(cb, 1);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);       // 0=Q, 1=K, 2=V, 3=G
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    const uint32_t sender_xy = get_arg_val<uint32_t>(4);
    const uint32_t nrect = get_arg_val<uint32_t>(5);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);     // K/32 == C/32 (24 for RFD4)
    constexpr uint32_t NT_TOT = get_compile_time_arg_val(1); // 4 * Kt (96 for RFD4)
    constexpr uint32_t DO_RMS = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);
    constexpr uint32_t M_BLK = get_compile_time_arg_val(4);

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_b = 2, cb_gamma = 3, cb_scaler = 4;

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const uint32_t col_off = role * Kt;
    const uint32_t kt_shift = (local_core * 3) % Kt;

    const uint32_t tw = get_tile_size(cb_w);
    const uint32_t tb = get_tile_size(cb_b);
    const uint32_t tx = get_tile_size(cb_x);
    const bool do_qk_rms = (DO_RMS != 0) && (role < 2);

    // Reserve resident CBs on EVERY core before multicast so L1 addresses match across peers.
    cb_reserve_back(cb_w, Kt * Kt);
    cb_reserve_back(cb_b, Kt);
    const uint32_t ww_base = get_write_ptr(cb_w);
    const uint32_t wb_base = get_write_ptr(cb_b);
    uint32_t wg_base = 0;
    uint32_t tg = 0;
    if (do_qk_rms) {
        tg = get_tile_size(cb_gamma);
        cb_reserve_back(cb_gamma, Kt);
        wg_base = get_write_ptr(cb_gamma);
    }

    if (local_core == 0) {
        const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
        const auto sb = TensorAccessor(b_args, get_common_arg_val<uint32_t>(2));
        for (uint32_t k = 0; k < Kt; ++k) {
            const uint32_t row_w = k * NT_TOT + col_off;
            const uint32_t dst_row = ww_base + k * Kt * tw;
            for (uint32_t n = 0; n < Kt; ++n) {
                noc_async_read_page(row_w + n, sw, dst_row + n * tw);
            }
        }
        for (uint32_t n = 0; n < Kt; ++n) {
            noc_async_read_page(col_off + n, sb, wb_base + n * tb);
        }
        if (do_qk_rms) {
            if (role == 0) {
                const auto sgq = TensorAccessor(gq_args, get_common_arg_val<uint32_t>(3));
                for (uint32_t n = 0; n < Kt; ++n) noc_async_read_page(n, sgq, wg_base + n * tg);
            } else {
                const auto sgk = TensorAccessor(gk_args, get_common_arg_val<uint32_t>(4));
                for (uint32_t n = 0; n < Kt; ++n) noc_async_read_page(n, sgk, wg_base + n * tg);
            }
            fill_tile_bf16(cb_scaler, SCALER);
        }
        noc_async_read_barrier();

        if (nrect > 0) {
            uint32_t addrs[3] = {ww_base, wb_base, wg_base};
            uint32_t bytes[3] = {Kt * Kt * tw, Kt * tb, Kt * tg};
            weight_mcast::send_rects<0, 1>(addrs, bytes, do_qk_rms ? 3 : 2, 5);
        }

        // Start first M_BLK rows' x read after multicast is queued.
        const uint32_t mb0 = (M_BLK < num_rows) ? M_BLK : num_rows;
        cb_reserve_back(cb_x, mb0 * Kt);
        const uint32_t wx0 = get_write_ptr(cb_x);
        for (uint32_t m = 0; m < mb0; ++m) {
            const uint32_t r_base = (first_row + m) * Kt;
            const uint32_t dst_m = wx0 + m * Kt * tx;
            for (uint32_t j = 0; j < Kt; ++j) {
                uint32_t c = j + kt_shift;
                if (c >= Kt) c -= Kt;
                noc_async_read_page(r_base + c, sx, dst_m + c * tx);
            }
        }
        noc_async_read_barrier();
    } else {
        // Overlap first M_BLK rows' x read and scaler fill with the sender's weight DRAM read.
        const uint32_t mb0 = (M_BLK < num_rows) ? M_BLK : num_rows;
        cb_reserve_back(cb_x, mb0 * Kt);
        const uint32_t wx0 = get_write_ptr(cb_x);
        for (uint32_t m = 0; m < mb0; ++m) {
            const uint32_t r_base = (first_row + m) * Kt;
            const uint32_t dst_m = wx0 + m * Kt * tx;
            for (uint32_t j = 0; j < Kt; ++j) {
                uint32_t c = j + kt_shift;
                if (c >= Kt) c -= Kt;
                noc_async_read_page(r_base + c, sx, dst_m + c * tx);
            }
        }
        if (do_qk_rms) {
            fill_tile_bf16(cb_scaler, SCALER);
        }
        weight_mcast::receive_from<0, 1>(sender_xy);
        noc_async_read_barrier();
    }

    const uint32_t mb0 = (M_BLK < num_rows) ? M_BLK : num_rows;
    cb_push_back(cb_w, Kt * Kt);
    cb_push_back(cb_b, Kt);
    if (do_qk_rms) {
        cb_push_back(cb_gamma, Kt);
    }
    cb_push_back(cb_x, mb0 * Kt);

    // Stream remaining rows in M_BLK chunks (double-buffered cb_x overlaps DRAM with compute).
    for (uint32_t i = mb0; i < num_rows; i += M_BLK) {
        const uint32_t mb = (i + M_BLK <= num_rows) ? M_BLK : (num_rows - i);
        cb_reserve_back(cb_x, mb * Kt);
        const uint32_t wx = get_write_ptr(cb_x);
        for (uint32_t m = 0; m < mb; ++m) {
            const uint32_t r_base = (first_row + i + m) * Kt;
            const uint32_t dst_m = wx + m * Kt * tx;
            for (uint32_t j = 0; j < Kt; ++j) {
                uint32_t c = j + kt_shift;
                if (c >= Kt) c -= Kt;
                noc_async_read_page(r_base + c, sx, dst_m + c * tx);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, mb * Kt);
    }
}
