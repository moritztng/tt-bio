// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 2 reader:
// - If DO_PI: streams c_count partial fp32 tiles in batches of RED_BATCH=3 per barrier with
//   bank-staggered starting index c_off = (cid & 7) % c_count.
// - If DO_PJ: reads 32 ROW_MAJOR fp32 slices (128 B each) into L1 scratch and unrolled-swizzles
//   into 32x32 fp32 tile face layout into cb_dpj_in.
// Common runtime args: [dpi_part_addr, dpj_rm_addr].
// Per-core runtime args: [cid, num_tiles, (tid, c_start, c_count) x num_tiles].
#ifndef DO_PI
#define DO_PI 1
#endif
#ifndef DO_PJ
#define DO_PJ 1
#endif

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t ROW_TILES = NT * KT;
    constexpr uint32_t RED_BATCH = 3;

    constexpr auto a0 = TensorAccessorArgs<3>();
    constexpr auto a1 = TensorAccessorArgs<a0.next_compile_time_args_offset()>();

#if DO_PI
    const auto sdpi = TensorAccessor(a0, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t cb_dpi_in = 0;
    const uint32_t dpi_s = get_tile_size(cb_dpi_in);
#endif
#if DO_PJ
    const auto sdpj = TensorAccessor(a1, get_common_arg_val<uint32_t>(1));
    constexpr uint32_t cb_dpj_in = 1;
    constexpr uint32_t cb_rm_scratch = 2;
    cb_reserve_back(cb_rm_scratch, 1);
    const uint32_t scratch_addr = get_write_ptr(cb_rm_scratch);
    const uint32_t* scratch = reinterpret_cast<const uint32_t*>(scratch_addr);
#endif

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);

    for (uint32_t idx = 0; idx < num_tiles; ++idx) {
        const uint32_t tid = get_arg_val<uint32_t>(2 + idx * 3);
        const uint32_t c_start = get_arg_val<uint32_t>(2 + idx * 3 + 1);
        const uint32_t c_count = get_arg_val<uint32_t>(2 + idx * 3 + 2);

        const uint32_t b = tid / ROW_TILES;
        const uint32_t lt = tid % ROW_TILES;
        const uint32_t it = lt / KT;
        const uint32_t ct = lt % KT;

#if DO_PI
        {
            uint32_t c_idx = (cid & 7) % c_count;
            for (uint32_t c0 = 0; c0 < c_count; c0 += RED_BATCH) {
                const uint32_t rem = c_count - c0;
                const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
                cb_reserve_back(cb_dpi_in, RED_BATCH);
                uint32_t w = get_write_ptr(cb_dpi_in);
                for (uint32_t k = 0; k < cnt; ++k, w += dpi_s) {
                    noc_async_read_page((c_start + c_idx) * ROW_TILES + lt, sdpi, w);
                    if (++c_idx == c_count) {
                        c_idx = 0;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_dpi_in, RED_BATCH);
            }
        }
#endif

#if DO_PJ
        {
            const uint32_t byte_off = ct * 128;  // 32 fp32 = 128 bytes
            const uint32_t row_base = b * N + it * 32;
            uint32_t r_idx = (cid & 7) << 2;     // stagger row reads by 4 across banks
            for (uint32_t k = 0; k < 32; ++k) {
                noc_async_read(sdpj.get_noc_addr(row_base + r_idx, byte_off), scratch_addr + r_idx * 128, 128);
                r_idx = (r_idx + 1) & 31;
            }
            noc_async_read_barrier();

            cb_reserve_back(cb_dpj_in, 1);
            uint32_t* dst = reinterpret_cast<uint32_t*>(get_write_ptr(cb_dpj_in));
            uint32_t* f1 = dst + 256;
            uint32_t* f2 = dst + 512;
            uint32_t* f3 = dst + 768;
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t s_top = r * 32;
                const uint32_t s_bot = (r + 16) * 32;
                const uint32_t d_row = r * 16;
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dst[d_row + q] = scratch[s_top + q];
                    f1[d_row + q] = scratch[s_top + 16 + q];
                    f2[d_row + q] = scratch[s_bot + q];
                    f3[d_row + q] = scratch[s_bot + 16 + q];
                }
            }
            asm volatile("" ::: "memory");
            cb_push_back(cb_dpj_in, 1);
        }
#endif
    }
}
