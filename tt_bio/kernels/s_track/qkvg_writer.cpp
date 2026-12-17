// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_ln_qkvg writer (tt_bio/s_track_fused.py):
//   Writes each core's [B, nc] output column tiles per batch to qkv_out (is_g==0) or g_out (is_g==1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t HPT = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_NC = get_compile_time_arg_val(1);
    constexpr uint32_t B_MAX = get_compile_time_arg_val(2);
    constexpr auto qkv_args = TensorAccessorArgs<3>();
    constexpr auto g_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();

    const auto qkv_acc = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto g_acc = TensorAccessor(g_args, get_common_arg_val<uint32_t>(1));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t is_g = get_arg_val<uint32_t>(2);
    const uint32_t n0 = get_arg_val<uint32_t>(3);
    const uint32_t nc = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_out = tt::CBIndex::c_2;
    const uint32_t tb = get_tile_size(cb_out);
    const uint32_t stride = is_g ? HPT : (3 * HPT);

    for (uint32_t r = 0; r < nr; r += B_MAX) {
        const uint32_t B = (nr - r < B_MAX) ? (nr - r) : B_MAX;
        cb_wait_front(cb_out, B * MAX_NC);
        const uint32_t base = get_read_ptr(cb_out);
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t src = base + b * MAX_NC * tb;
            const uint32_t page0 = (r0 + r + b) * stride + n0;
            for (uint32_t j = 0; j < nc; ++j, src += tb) {
                if (is_g) noc_async_write_page(page0 + j, g_acc, src);
                else noc_async_write_page(page0 + j, qkv_acc, src);
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, B * MAX_NC);
    }
    noc_async_write_barrier();
}
