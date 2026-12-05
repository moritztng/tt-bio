// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_opm backward Stage 2 reader:
// Each core processes [t0 .. t0 + nt - 1] output tiles of [B, N, C] (linear tile index tid = (b*NT + it)*KT + ct):
// - If DO_PI: streams c_count partial fp32 tiles from dpi_part[(c_start + c) * ROW_TILES + lt] into cb_dpi_in (c_0).
// - If DO_PJ: reads 32 consecutive ROW_MAJOR fp32 slices (32 floats = 128 bytes at offset ct*128) from dpj_rm
//   into L1 scratch cb_rm_scratch (c_2), swizzles into 32x32 fp32 tile face layout into cb_dpj_in (c_1).
// Common runtime args: [dpi_part_addr, dpj_rm_addr].
// Per-core runtime args: [num_tiles, (tid, c_start, c_count) x num_tiles].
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
    volatile tt_l1_ptr uint32_t* scratch = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_addr);
#endif

    const uint32_t num_tiles = get_arg_val<uint32_t>(0);

    for (uint32_t idx = 0; idx < num_tiles; ++idx) {
        const uint32_t tid = get_arg_val<uint32_t>(1 + idx * 3);
        const uint32_t c_start = get_arg_val<uint32_t>(1 + idx * 3 + 1);
        const uint32_t c_count = get_arg_val<uint32_t>(1 + idx * 3 + 2);

        const uint32_t b = tid / ROW_TILES;
        const uint32_t lt = tid % ROW_TILES;
        const uint32_t it = lt / KT;
        const uint32_t ct = lt % KT;

#if DO_PI
        for (uint32_t c = 0; c < c_count; ++c) {
            cb_reserve_back(cb_dpi_in, 1);
            const uint32_t w = get_write_ptr(cb_dpi_in);
            noc_async_read_page((c_start + c) * ROW_TILES + lt, sdpi, w);
            noc_async_read_barrier();
            cb_push_back(cb_dpi_in, 1);
        }
#endif

#if DO_PJ
        {
            const uint32_t byte_off = ct * 128;  // 32 fp32 = 128 bytes (64-byte aligned)
            const uint32_t row_base = b * N + it * 32;
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_read(sdpj.get_noc_addr(row_base + r, byte_off), scratch_addr + r * 128, 128);
            }
            noc_async_read_barrier();

            cb_reserve_back(cb_dpj_in, 1);
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dpj_in));
            // Swizzle 32x32 fp32 row-major into 4 faces (16x16 fp32 each = 256 uint32/face)
            for (uint32_t r = 0; r < 16; ++r) {
                const uint32_t s_top = r * 32;
                const uint32_t s_bot = (r + 16) * 32;
                const uint32_t d_row = r * 16;
                for (uint32_t q = 0; q < 16; ++q) {
                    dst[0 + d_row + q] = scratch[s_top + q];
                    dst[256 + d_row + q] = scratch[s_top + 16 + q];
                    dst[512 + d_row + q] = scratch[s_bot + q];
                    dst[768 + d_row + q] = scratch[s_bot + 16 + q];
                }
            }
            cb_push_back(cb_dpj_in, 1);
        }
#endif
    }
}
