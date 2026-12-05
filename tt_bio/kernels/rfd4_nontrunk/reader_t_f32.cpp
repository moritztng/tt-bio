// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Bit-exact IEEE-754 float32 (32-bit) 2-D / batched 3-D TILE transpose reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Replaces the 13-op 3-part bf16 split transpose_exact_f32 with 1 single op!
//   Transposes every 32x32 fp32 tile bit-exactly as raw uint32 across its 4 16x16 faces
//   (0.0 ULP error on all finite, subnormal, Inf, and NaN bit patterns).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    constexpr uint32_t Ht = get_compile_time_arg_val(0);
    constexpr uint32_t Wt = get_compile_time_arg_val(1);
    constexpr uint32_t HW = Ht * Wt;
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t cb_in = tt::CBIndex::c_0;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto src_args = TensorAccessorArgs<2>();
    const auto ssrc = TensorAccessor(src_args, src_addr);

    for (uint32_t k = 0; k < num_tiles; ++k) {
        const uint32_t out_idx = first_tile + k;
        const uint32_t b = out_idx / HW;
        const uint32_t rem = out_idx - b * HW;
        // Output tile (out_r, out_c) in [Wt, Ht] reads source tile (in_r=out_c, in_c=out_r) in [Ht, Wt]
        const uint32_t out_r = rem / Ht;
        const uint32_t out_c = rem - out_r * Ht;
        const uint32_t src_idx = b * HW + out_c * Wt + out_r;

        cb_reserve_back(cb_in, 1);
        const uint32_t in_l1 = get_write_ptr(cb_in);
        noc_async_read_page(src_idx, ssrc, in_l1);
        noc_async_read_barrier();

        cb_reserve_back(cb_out, 1);
        const uint32_t out_l1 = get_write_ptr(cb_out);
        const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(in_l1);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);

        // 4-face exact uint32 transpose: F0->F0, F1->F2, F2->F1, F3->F3
        for (uint32_t r = 0; r < 16; ++r) {
            const uint32_t r16 = r << 4;
            for (uint32_t c = 0; c < 16; ++c) {
                const uint32_t c16 = c << 4;
                d[c16 + r] = s[r16 + c];
                d[512 + c16 + r] = s[256 + r16 + c];
                d[256 + c16 + r] = s[512 + r16 + c];
                d[768 + c16 + r] = s[768 + r16 + c];
            }
        }

        cb_push_back(cb_in, 1);
        cb_pop_front(cb_in, 1);
        cb_push_back(cb_out, 1);
    }
}
