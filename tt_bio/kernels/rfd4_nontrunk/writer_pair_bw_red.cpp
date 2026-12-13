// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer writer (tt_bio/rfd4/nontrunk_fused.py):
//   Parallelized across 3 * Wt cores: each core packs row 0 of its `num_groups` reduced tiles
//   into rows 0..num_groups-1 of 1 clean fp32 TILE_LAYOUT tile and writes page `col_j`.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_bl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_gl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_lnw_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t which = get_arg_val<uint32_t>(0);       // 0=bl, 1=gl, 2=lnw
    const uint32_t col_j = get_arg_val<uint32_t>(1);       // 0..Wt-1
    const uint32_t num_groups = get_arg_val<uint32_t>(2);  // B (<= 32) or 1
    const uint32_t group_sz = get_arg_val<uint32_t>(3);

    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_pack = tt::CBIndex::c_17;  // 1 fp32 tile scratch in L1
    constexpr auto o_args = TensorAccessorArgs<0>();
    const uint32_t addr = (which == 0) ? out_bl_addr : ((which == 1) ? out_gl_addr : out_lnw_addr);
    const auto so = TensorAccessor(o_args, addr);

    if (num_groups == 1) {
        cb_wait_front(cb_out, 1);
        const uint32_t rd = get_read_ptr(cb_out);
        uint32_t* t = reinterpret_cast<uint32_t*>(rd);
        for (uint32_t k = 16; k < 256; ++k) t[k] = 0;
        for (uint32_t k = 272; k < 1024; ++k) t[k] = 0;
        asm volatile("" ::: "memory");
        noc_async_write_page(col_j, so, rd);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
        return;
    }

    cb_reserve_back(cb_pack, 1);
    const uint32_t pack_base = get_write_ptr(cb_pack);
    uint32_t* dst = reinterpret_cast<uint32_t*>(pack_base);
    for (uint32_t i = 0; i < 1024; ++i) {
        dst[i] = 0;
    }

    for (uint32_t g = 0; g < num_groups; ++g) {
        cb_wait_front(cb_out, 1);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_out));
        const uint32_t face_row_off = ((g & 16u) << 5) | ((g & 15u) << 4);
#pragma GCC unroll 8
        for (uint32_t c = 0; c < 16; ++c) {
            dst[face_row_off + c] = src[c];
            dst[face_row_off + 256 + c] = src[256 + c];
        }
        cb_pop_front(cb_out, 1);
    }
    asm volatile("" ::: "memory");
    noc_async_write_page(col_j, so, pack_base);
    noc_async_write_barrier();
    cb_push_back(cb_pack, 1);
    cb_pop_front(cb_pack, 1);
}
