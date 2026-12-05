// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 sum-of-squares reader (sq_norm_fused).
// Streams tiles for each assigned output group and masks padded rows/cols to exact 0.0 on
// non-32-aligned edge tiles in L1 before handing tiles to compute.
#include "api/dataflow/dataflow_api.h"

namespace {
inline void mask_tile_tail(uint32_t l1_addr, uint32_t vh, uint32_t vw) {
    volatile tt_l1_ptr uint32_t* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t r_off = (f >= 2) ? 16 : 0;
        const uint32_t c_off = (f & 1) ? 16 : 0;
        volatile tt_l1_ptr uint32_t* fp = tile + f * 256;
        if (r_off >= vh || c_off >= vw) {
            for (uint32_t i = 0; i < 256; ++i) {
                fp[i] = 0;
            }
            continue;
        }
        const uint32_t vr = (vh - r_off < 16) ? (vh - r_off) : 16;
        const uint32_t vc = (vw - c_off < 16) ? (vw - c_off) : 16;
        if (vc < 16) {
            for (uint32_t r = 0; r < vr; ++r) {
                volatile tt_l1_ptr uint32_t* row = fp + r * 16;
                for (uint32_t c = vc; c < 16; ++c) {
                    row[c] = 0;
                }
            }
        }
        if (vr < 16) {
            for (uint32_t r = vr; r < 16; ++r) {
                volatile tt_l1_ptr uint32_t* row = fp + r * 16;
                for (uint32_t c = 0; c < 16; ++c) {
                    row[c] = 0;
                }
            }
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in = 0;
    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t HT = get_compile_time_arg_val(1);
    constexpr uint32_t WT = get_compile_time_arg_val(2);
    constexpr uint32_t REM_H = get_compile_time_arg_val(3);
    constexpr uint32_t REM_W = get_compile_time_arg_val(4);
    constexpr uint32_t NEED_MASK = (REM_H < 32 || REM_W < 32) ? 1 : 0;
    constexpr uint32_t TILES_PER_SLICE = HT * WT;

    constexpr auto s_args = TensorAccessorArgs<5>();
    const auto sx = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0));

    // Per-core args: [n_groups, first_tile, tiles_per_group]
    // Each group is a contiguous tile run of length tiles_per_group.
    const uint32_t n_groups = get_arg_val<uint32_t>(0);
    const uint32_t first_tile = get_arg_val<uint32_t>(1);
    const uint32_t tiles_per_group = get_arg_val<uint32_t>(2);

    const uint32_t tile_bytes = get_tile_size(cb_in);
    uint32_t page = first_tile;

    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t i = 0; i < tiles_per_group; i += GRAN) {
            const uint32_t n = (tiles_per_group - i < GRAN) ? (tiles_per_group - i) : GRAN;
            cb_reserve_back(cb_in, n);
            const uint32_t w_base = get_write_ptr(cb_in);
            uint32_t w = w_base;
            for (uint32_t j = 0; j < n; ++j) {
                noc_async_read_page(page + j, sx, w);
                w += tile_bytes;
            }
            noc_async_read_barrier();

            if constexpr (NEED_MASK) {
                uint32_t wm = w_base;
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t local = (page + j) % TILES_PER_SLICE;
                    const uint32_t ht = local / WT;
                    const uint32_t wt = local % WT;
                    const uint32_t vh = (ht == HT - 1) ? REM_H : 32;
                    const uint32_t vw = (wt == WT - 1) ? REM_W : 32;
                    if (vh < 32 || vw < 32) {
                        mask_tile_tail(wm, vh, vw);
                    }
                    wm += tile_bytes;
                }
            }

            cb_push_back(cb_in, n);
            page += n;
        }
    }
}
