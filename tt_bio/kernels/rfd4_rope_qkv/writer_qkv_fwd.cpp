// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV (+ optional QK-RMSNorm + optional NeoX RoPE) + Head-Split forward writer.
// Head split is pure tile-page re-indexing:
//   column tile c = h * DT + s of row tile r = b * LT + lt maps to
//   page ((b * H + h) * LT + lt) * DT + s in [B, H, N, D].
#include "api/dataflow/dataflow_api.h"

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
    constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(6);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t cb_out = 16, cb_v = 21;

    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto sv = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);
    const uint32_t src_cb = passthrough ? cb_v : cb_out;
    const uint32_t chunk = passthrough ? VC : OUT_CHUNK;
    const uint32_t tb = get_tile_size(src_cb);

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t r = first_row + i;
        const uint32_t b = r / LT;
        const uint32_t lt = r % LT;
        const uint32_t base = (b * H * LT + lt) * DT;
        for (uint32_t c0 = 0; c0 < Kt; c0 += chunk) {
            cb_wait_front(src_cb, chunk);
            uint32_t rd = get_read_ptr(src_cb);
            if (role == 0) {
                for (uint32_t c = c0; c < c0 + chunk; ++c, rd += tb) {
                    const uint32_t p = base + (c / DT) * LT * DT + (c % DT);
                    noc_async_write_page(p, sq, rd);
                }
            } else if (role == 1) {
                for (uint32_t c = c0; c < c0 + chunk; ++c, rd += tb) {
                    const uint32_t p = base + (c / DT) * LT * DT + (c % DT);
                    noc_async_write_page(p, sk, rd);
                }
            } else {
                for (uint32_t c = c0; c < c0 + chunk; ++c, rd += tb) {
                    const uint32_t p = base + (c / DT) * LT * DT + (c % DT);
                    noc_async_write_page(p, sv, rd);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(src_cb, chunk);
        }
    }
}
