// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) writer.
// Writes flat [B, N, H*D] gradients dq, dk, dv (or packed [B, N, 3*H*D] when RS=3*Kt, TO=Kt),
// plus optional per-core dgamma partials into q_parts[local_core] / k_parts[local_core].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);       // 0=Q, 1=K, 2=V
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t VC = get_compile_time_arg_val(1);
    constexpr uint32_t RS = get_compile_time_arg_val(2);       // Kt (separate) or 3*Kt (packed)
    constexpr uint32_t TO = get_compile_time_arg_val(3);       // 0 (separate) or Kt (packed)
    constexpr uint32_t DO_RMS = get_compile_time_arg_val(4);
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(5);
    constexpr uint32_t DO_W = get_compile_time_arg_val(6);
    constexpr uint32_t cb_out = 16, cb_wo_gn = 17, cb_v = 21;

    constexpr auto dq_args = TensorAccessorArgs<7>();
    constexpr auto dk_args = TensorAccessorArgs<dq_args.next_compile_time_args_offset()>();
    constexpr auto dv_args = TensorAccessorArgs<dk_args.next_compile_time_args_offset()>();
    constexpr auto pq_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
    constexpr auto pk_args = TensorAccessorArgs<pq_args.next_compile_time_args_offset()>();

    const auto sdq = TensorAccessor(dq_args, get_common_arg_val<uint32_t>(0));
    const auto sdk = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(1));
    const auto sdv = TensorAccessor(dv_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);
    const uint32_t col_off = role * TO;

    if (passthrough) {
        const uint32_t tv = get_tile_size(cb_v);
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t row_base = (first_row + i) * RS + col_off;
            for (uint32_t c0 = 0; c0 < Kt; c0 += VC) {
                cb_wait_front(cb_v, VC);
                uint32_t rd = get_read_ptr(cb_v);
                if (role == 0) {
                    for (uint32_t c = 0; c < VC; ++c, rd += tv) {
                        noc_async_write_page(row_base + c0 + c, sdq, rd);
                    }
                } else if (role == 1) {
                    for (uint32_t c = 0; c < VC; ++c, rd += tv) {
                        noc_async_write_page(row_base + c0 + c, sdk, rd);
                    }
                } else {
                    for (uint32_t c = 0; c < VC; ++c, rd += tv) {
                        noc_async_write_page(row_base + c0 + c, sdv, rd);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_v, VC);
            }
        }
        return;
    }

    const uint32_t to = get_tile_size(cb_out);
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t row_base = (first_row + i) * RS + col_off;
        cb_wait_front(cb_out, Kt);
        uint32_t rd = get_read_ptr(cb_out);
        if (role == 0) {
            for (uint32_t c = 0; c < Kt; ++c, rd += to) {
                noc_async_write_page(row_base + c, sdq, rd);
            }
        } else {
            for (uint32_t c = 0; c < Kt; ++c, rd += to) {
                noc_async_write_page(row_base + c, sdk, rd);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, Kt);
    }

    if constexpr (DO_RMS && DO_W) {
        const uint32_t ta = get_tile_size(cb_wo_gn);
        cb_wait_front(cb_wo_gn, Kt);
        uint32_t ra = get_read_ptr(cb_wo_gn);
        if (role == 0) {
            const auto spq = TensorAccessor(pq_args, get_common_arg_val<uint32_t>(3));
            for (uint32_t c = 0; c < Kt; ++c, ra += ta) {
                noc_async_write_page(local_core * Kt + c, spq, ra);
            }
        } else {
            const auto spk = TensorAccessor(pk_args, get_common_arg_val<uint32_t>(4));
            for (uint32_t c = 0; c < Kt; ++c, ra += ta) {
                noc_async_write_page(local_core * Kt + c, spk, ra);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_wo_gn, Kt);
    }
}
