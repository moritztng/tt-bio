// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) writer (v2).
// Optimizations:
//   - Bank-staggered DRAM writes for dq/dk/dv + noc_async_writes_flushed() pipelining
//   - In-kernel L1 reduce-scatter coordination for dq_gamma / dk_gamma (writes final [1, C]
//     dq_gamma / dk_gamma directly from reducer cores, eliminating 6.3 MB DRAM parts + 2nd dispatch)
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);        // 0=Q, 1=K, 2=V
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    const uint32_t group_size = get_arg_val<uint32_t>(4);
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
    constexpr uint32_t SEM_READY_ID = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_FREE_ID = get_compile_time_arg_val(8);
    constexpr uint32_t OUT_CHUNK = get_compile_time_arg_val(9);
    constexpr uint32_t cb_out = 16, cb_acc_gn = 17, cb_dg_out = 19, cb_v = 21;

    constexpr auto dq_args = TensorAccessorArgs<10>();
    constexpr auto dk_args = TensorAccessorArgs<dq_args.next_compile_time_args_offset()>();
    constexpr auto dv_args = TensorAccessorArgs<dk_args.next_compile_time_args_offset()>();
    constexpr auto dqg_args = TensorAccessorArgs<dv_args.next_compile_time_args_offset()>();
    constexpr auto dkg_args = TensorAccessorArgs<dqg_args.next_compile_time_args_offset()>();

    const auto sdq = TensorAccessor(dq_args, get_common_arg_val<uint32_t>(0));
    const auto sdk = TensorAccessor(dk_args, get_common_arg_val<uint32_t>(1));
    const auto sdv = TensorAccessor(dv_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);
    const uint32_t col_off = role * TO;
    const uint32_t vc_shift = local_core % VC;
    const uint32_t kt_shift = (local_core * 3) % Kt;

    if (passthrough) {
        const uint32_t tv = get_tile_size(cb_v);
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t row_base = (first_row + i) * RS + col_off;
            for (uint32_t c0 = 0; c0 < Kt; c0 += VC) {
                cb_wait_front(cb_v, VC);
                const uint32_t rd_base = get_read_ptr(cb_v);
                if (role == 0) {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        noc_async_write_page(row_base + c0 + k, sdq, rd_base + k * tv);
                    }
                } else if (role == 1) {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        noc_async_write_page(row_base + c0 + k, sdk, rd_base + k * tv);
                    }
                } else {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        noc_async_write_page(row_base + c0 + k, sdv, rd_base + k * tv);
                    }
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_v, VC);
            }
        }
        noc_async_write_barrier();
        return;
    }

    const uint32_t to = get_tile_size(cb_out);
    const uint32_t oc_shift = local_core % OUT_CHUNK;
    const uint32_t n_red = (group_size < Kt) ? group_size : Kt;
    const uint32_t sem_ready_addr = get_semaphore(SEM_READY_ID);

    // When num_rows == 1 (mbs4/mbs1), cb_acc_gn is finished in Step 2b BEFORE Step 2c/2d/2e!
    // Signal sem_ready immediately so reducer readers pull peer L1 tiles in parallel with Step 2c-2e.
    if constexpr (DO_RMS && DO_W) {
        if (num_rows == 1) {
            cb_wait_front(cb_acc_gn, Kt);
            for (uint32_t p = 0; p < n_red; ++p) {
                const uint32_t pw = get_arg_val<uint32_t>(5 + p);
                const uint32_t px = pw >> 17;
                const uint32_t py = (pw >> 1) & 0xFFFF;
                noc_semaphore_inc(get_noc_addr(px, py, sem_ready_addr), 1);
            }
        }
    }

    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t row_base = (first_row + i) * RS + col_off;
        for (uint32_t c0 = 0; c0 < Kt; c0 += OUT_CHUNK) {
            cb_wait_front(cb_out, OUT_CHUNK);
            const uint32_t rd_base = get_read_ptr(cb_out);
            if (role == 0) {
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + oc_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    noc_async_write_page(row_base + c0 + k, sdq, rd_base + k * to);
                }
            } else {
                for (uint32_t j = 0; j < OUT_CHUNK; ++j) {
                    uint32_t k = j + oc_shift;
                    if (k >= OUT_CHUNK) k -= OUT_CHUNK;
                    noc_async_write_page(row_base + c0 + k, sdk, rd_base + k * to);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, OUT_CHUNK);
        }
    }

    // In-kernel L1 reduce-scatter for dq_gamma / dk_gamma:
    if constexpr (DO_RMS && DO_W) {
        if (num_rows > 1) {
            cb_wait_front(cb_acc_gn, Kt);
            for (uint32_t p = 0; p < n_red; ++p) {
                const uint32_t pw = get_arg_val<uint32_t>(5 + p);
                const uint32_t px = pw >> 17;
                const uint32_t py = (pw >> 1) & 0xFFFF;
                noc_semaphore_inc(get_noc_addr(px, py, sem_ready_addr), 1);
            }
        }
        volatile tt_l1_ptr uint32_t* sem_free_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_FREE_ID));

        // If this core is a reducer, write reduced [1, C] tiles directly to dq_gamma / dk_gamma.
        if (local_core < Kt) {
            if (role == 0) {
                const auto sdqg = TensorAccessor(dqg_args, get_common_arg_val<uint32_t>(3));
                for (uint32_t c = local_core; c < Kt; c += group_size) {
                    cb_wait_front(cb_dg_out, 1);
                    noc_async_write_page(c, sdqg, get_read_ptr(cb_dg_out));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_dg_out, 1);
                }
            } else {
                const auto sdkg = TensorAccessor(dkg_args, get_common_arg_val<uint32_t>(4));
                for (uint32_t c = local_core; c < Kt; c += group_size) {
                    cb_wait_front(cb_dg_out, 1);
                    noc_async_write_page(c, sdkg, get_read_ptr(cb_dg_out));
                    noc_async_writes_flushed();
                    cb_pop_front(cb_dg_out, 1);
                }
            }
        }

        // Wait until all reducers finish reading our cb_acc_gn before popping / exiting.
        noc_semaphore_wait(sem_free_ptr, n_red);
        cb_pop_front(cb_acc_gn, Kt);
    }
    noc_async_write_barrier();
}
