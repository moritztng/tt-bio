// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_prologue writer (tt_bio/opm_prologue.py):
//   Per (sb, it) unit:
//     1. Stream s_local = 0 .. valid_s - 1 from cb_a_raw / cb_b_raw ([32(i), 32(c/d)]) and scatter
//        row i into row s_local of cb_a_stage[i] / cb_b_stage[i] ([32(s), 32(c/d)]).
//        Zero rows s_local = valid_s .. 31 when Sc is ragged.
//     2. Push cb_a_stage (32) and cb_b_stage (32) to compute for hardware transpose_wh ([c/d, s]).
//     3. Stream 32 transposed tiles from cb_out -> a_out DRAM page (it*32 + i) * st_total + (sb_offset + sb),
//        then 32 transposed tiles from cb_out -> b_out DRAM page (it*32 + i) * st_total + (sb_offset + sb).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef BG_CPU
#define BG_CPU 1
#endif

static inline uint32_t row_off(uint32_t r) {
    return ((r >> 4) << 10) + (r & 15) * 32;
}

static inline void copy_row32_cpu(uint32_t dst_addr, uint32_t src_addr) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
    d[4] = s[4]; d[5] = s[5]; d[6] = s[6]; d[7] = s[7];
}

static inline void zero_row32_cpu(uint32_t dst_addr) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
    d[4] = 0; d[5] = 0; d[6] = 0; d[7] = 0;
}

static inline void scatter_tile(uint32_t src_tile, uint32_t stage_base, uint32_t dst_row) {
    if constexpr (BG_CPU) {
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t src_row = src_tile + row_off(i);
            const uint32_t dst_tile = stage_base + i * 2048 + dst_row;
            copy_row32_cpu(dst_tile, src_row);
            copy_row32_cpu(dst_tile + 512, src_row + 512);
        }
    } else {
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t src_row = src_tile + row_off(i);
            const uint32_t dst_tile = stage_base + i * 2048 + dst_row;
            noc_async_read(get_noc_addr(src_row), dst_tile, 32);
            noc_async_read(get_noc_addr(src_row + 512), dst_tile + 512, 32);
        }
    }
}

void kernel_main() {
    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    const auto a_acc = TensorAccessor(a_args, get_common_arg_val<uint32_t>(0));
    const auto b_acc = TensorAccessor(b_args, get_common_arg_val<uint32_t>(1));
    const uint32_t Sc = get_common_arg_val<uint32_t>(2);
    const uint32_t It = get_common_arg_val<uint32_t>(3);
    const uint32_t st_total = get_common_arg_val<uint32_t>(4);
    const uint32_t sb_offset = get_common_arg_val<uint32_t>(5);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);

    if (nu == 0) {
        return;
    }

    constexpr uint32_t cb_a_raw = tt::CBIndex::c_13;
    constexpr uint32_t cb_b_raw = tt::CBIndex::c_14;
    constexpr uint32_t cb_a_stage = tt::CBIndex::c_15;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_b_stage = tt::CBIndex::c_24;
    constexpr uint32_t TILE_BYTES = 2048;

    for (uint32_t idx = 0; idx < nu; ++idx) {
        const uint32_t u = u0 + idx;
        const uint32_t sb = u / It;
        const uint32_t it = u % It;
        const uint32_t s_start = sb * 32;
        const uint32_t valid_s = (Sc - s_start < 32) ? (Sc - s_start) : 32;

        cb_reserve_back(cb_a_stage, 32);
        cb_reserve_back(cb_b_stage, 32);
        const uint32_t a_stage = get_write_ptr(cb_a_stage);
        const uint32_t b_stage = get_write_ptr(cb_b_stage);

        for (uint32_t sl = 0; sl < valid_s; ++sl) {
            const uint32_t dst_row = row_off(sl);
            cb_wait_front(cb_b_raw, 1);
            scatter_tile(get_read_ptr(cb_b_raw), b_stage, dst_row);
            if constexpr (!BG_CPU) {
                noc_async_read_barrier();
            }
            cb_pop_front(cb_b_raw, 1);

            cb_wait_front(cb_a_raw, 1);
            scatter_tile(get_read_ptr(cb_a_raw), a_stage, dst_row);
            if constexpr (!BG_CPU) {
                noc_async_read_barrier();
            }
            cb_pop_front(cb_a_raw, 1);
        }

        for (uint32_t sl = valid_s; sl < 32; ++sl) {
            const uint32_t dst_row = row_off(sl);
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t da = a_stage + i * TILE_BYTES + dst_row;
                const uint32_t db = b_stage + i * TILE_BYTES + dst_row;
                zero_row32_cpu(da);
                zero_row32_cpu(da + 512);
                zero_row32_cpu(db);
                zero_row32_cpu(db + 512);
            }
        }

        cb_push_back(cb_a_stage, 32);
        cb_push_back(cb_b_stage, 32);

        const uint32_t sb_out = sb_offset + sb;
        const uint32_t i_base = it * 32;

        // Write 32 transposed tiles for a_out
        for (uint32_t i0 = 0; i0 < 32; i0 += 4) {
            cb_wait_front(cb_out, 4);
            const uint32_t src = get_read_ptr(cb_out);
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t page = (i_base + i0 + d) * st_total + sb_out;
                noc_async_write_page(page, a_acc, src + d * TILE_BYTES);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
        }

        // Write 32 transposed tiles for b_out
        for (uint32_t i0 = 0; i0 < 32; i0 += 4) {
            cb_wait_front(cb_out, 4);
            const uint32_t src = get_read_ptr(cb_out);
            for (uint32_t d = 0; d < 4; ++d) {
                const uint32_t page = (i_base + i0 + d) * st_total + sb_out;
                noc_async_write_page(page, b_acc, src + d * TILE_BYTES);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 4);
        }
    }

    noc_async_write_barrier();
}
