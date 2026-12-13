// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-RISC bit-exact IEEE-754 float32 (32-bit) TILE transpose (BRISC half, NOC0)
// (tt_bio/rfd4/nontrunk_fused.py):
//   - BRISC (NOC0) and NCRISC (NOC1) split each core's tiles 50/50 (240 RISCs active!).
//   - Double-buffered async DRAM read prefetch overlapped with non-volatile 4-face uint32 transpose
//     and async DRAM writeback (0.0 ULP exact on finite, subnormal, -0.0, Inf, NaN).
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE uint32_t src_tile_of(uint32_t out_idx, uint32_t Ht, uint32_t Wt, uint32_t HW) {
    const uint32_t b = out_idx / HW;
    const uint32_t rem = out_idx - b * HW;
    const uint32_t out_r = rem / Ht;
    const uint32_t out_c = rem - out_r * Ht;
    return b * HW + out_c * Wt + out_r;
}

FORCE_INLINE void transpose_tile_u32(uint32_t in_l1, uint32_t out_l1) {
    const uint32_t* s0 = reinterpret_cast<const uint32_t*>(in_l1);
    const uint32_t* s1 = s0 + 256;
    const uint32_t* s2 = s0 + 512;
    const uint32_t* s3 = s0 + 768;
    uint32_t* d0 = reinterpret_cast<uint32_t*>(out_l1);
    uint32_t* d1 = d0 + 256;
    uint32_t* d2 = d0 + 512;
    uint32_t* d3 = d0 + 768;
    // 4-face exact uint32 transpose: F0->F0, F1->F2, F2->F1, F3->F3
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t r16 = r << 4;
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 16; ++c) {
            const uint32_t dst_i = (c << 4) + r;
            const uint32_t src_i = r16 + c;
            d0[dst_i] = s0[src_i];
            d2[dst_i] = s1[src_i];
            d1[dst_i] = s2[src_i];
            d3[dst_i] = s3[src_i];
        }
    }
}

}  // namespace

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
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
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto ssrc = TensorAccessor(src_args, src_addr);
    const auto sdst = TensorAccessor(dst_args, dst_addr);

    cb_reserve_back(cb_in, 2);
    cb_reserve_back(cb_out, 2);
    const uint32_t in_buf[2] = {get_write_ptr(cb_in), get_write_ptr(cb_in) + 4096u};
    const uint32_t out_buf[2] = {get_write_ptr(cb_out), get_write_ptr(cb_out) + 4096u};

    noc_async_read_page(src_tile_of(first_tile, Ht, Wt, HW), ssrc, in_buf[0]);

    for (uint32_t k = 0; k < num_tiles; ++k) {
        const uint32_t cur = k & 1u;
        noc_async_read_barrier();
        if (k + 1u < num_tiles) {
            noc_async_read_page(src_tile_of(first_tile + k + 1u, Ht, Wt, HW), ssrc, in_buf[cur ^ 1u]);
        }
        if (k >= 2u) {
            noc_async_writes_flushed();
        }
        transpose_tile_u32(in_buf[cur], out_buf[cur]);
        asm volatile("" ::: "memory");
        noc_async_write_page(first_tile + k, sdst, out_buf[cur]);
    }
    noc_async_write_barrier();
}
