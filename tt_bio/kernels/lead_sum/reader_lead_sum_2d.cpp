// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unified Blackhole 12x10 2D-parallel leading-axis sum reader (BRISC, NOC 0).
//
// Zero per-core runtime args: every core derives its exact (first_out, num_out, r_start, n0)
// slice from (get_absolute_logical_x(), get_absolute_logical_y()) in O(1), cutting host dispatch
// latency by ~5-10x on small shapes. Streams n0 rows via NOC 0 in RED_BATCH=3 batches with 8/8
// GDDR6 bank stagger while NCRISC concurrently streams n1 rows via NOC 1.
#include "api/dataflow/dataflow_api.h"

template <uint32_t IN_IS_FP32, uint32_t REM_ROWS>
static FORCE_INLINE void zero_ragged_tile_rows(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    if constexpr (IN_IS_FP32) {
        if constexpr (REM_ROWS < 16) {
            for (uint32_t i = REM_ROWS * 16; i < 256; ++i) p[i] = 0;
            for (uint32_t i = 256 + REM_ROWS * 16; i < 512; ++i) p[i] = 0;
            for (uint32_t i = 512; i < 1024; ++i) p[i] = 0;
        } else {
            constexpr uint32_t r2 = REM_ROWS - 16;
            for (uint32_t i = 512 + r2 * 16; i < 768; ++i) p[i] = 0;
            for (uint32_t i = 768 + r2 * 16; i < 1024; ++i) p[i] = 0;
        }
    } else {
        if constexpr (REM_ROWS < 16) {
            for (uint32_t i = REM_ROWS * 8; i < 128; ++i) p[i] = 0;
            for (uint32_t i = 128 + REM_ROWS * 8; i < 256; ++i) p[i] = 0;
            for (uint32_t i = 256; i < 512; ++i) p[i] = 0;
        } else {
            constexpr uint32_t r2 = REM_ROWS - 16;
            for (uint32_t i = 256 + r2 * 8; i < 384; ++i) p[i] = 0;
            for (uint32_t i = 384 + r2 * 8; i < 512; ++i) p[i] = 0;
        }
    }
}

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);

    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t GX = get_compile_time_arg_val(3);
    constexpr uint32_t NCORES = get_compile_time_arg_val(4);
    constexpr uint32_t IN_IS_FP32 = get_compile_time_arg_val(5);
    constexpr uint32_t REM_ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t HT_PER_B = get_compile_time_arg_val(7);
    constexpr uint32_t RED_BATCH = 3;

    const uint32_t cid = get_absolute_logical_y() * GX + get_absolute_logical_x();
    uint32_t first_out, num_out, r_start, n0;
    if constexpr (P > 1) {
        constexpr uint32_t BASE_R = ROWS / P;
        constexpr uint32_t REM_R = ROWS % P;
        const uint32_t t = cid / P;
        const uint32_t p_idx = cid - t * P;
        const uint32_t n_rows = BASE_R + (p_idx < REM_R ? 1u : 0u);
        r_start = p_idx * BASE_R + (p_idx < REM_R ? p_idx : REM_R);
        n0 = (n_rows + 1u) >> 1;
        first_out = t;
        num_out = 1;
    } else {
        constexpr uint32_t BASE_T = T / NCORES;
        constexpr uint32_t REM_T = T % NCORES;
        first_out = cid * BASE_T + (cid < REM_T ? cid : REM_T);
        num_out = BASE_T + (cid < REM_T ? 1u : 0u);
        r_start = 0;
        n0 = (ROWS + 1u) >> 1;
    }

    if (num_out == 0 || n0 == 0) {
        return;
    }

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr auto src_args = TensorAccessorArgs<8>();
    const auto ssrc = TensorAccessor(src_args, src_addr);
    const uint32_t tb = get_tile_size(cb_in0);
    const uint32_t r_shift = (cid * 3u) % n0;

    for (uint32_t ot = 0; ot < num_out; ++ot) {
        const uint32_t t = first_out + ot;
        uint32_t idx = r_shift;
        for (uint32_t k0 = 0; k0 < n0; k0 += RED_BATCH) {
            const uint32_t rem = n0 - k0;
            const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
            cb_reserve_back(cb_in0, RED_BATCH);
            const uint32_t w0 = get_write_ptr(cb_in0);
            uint32_t w = w0;
            uint32_t rows_batch[RED_BATCH];
            for (uint32_t c = 0; c < cnt; ++c, w += tb) {
                const uint32_t r = r_start + idx;
                rows_batch[c] = r;
                noc_async_read_page(r * T + t, ssrc, w);
                if (++idx == n0) {
                    idx = 0;
                }
            }
            noc_async_read_barrier();
            if constexpr (REM_ROWS != 0) {
                bool touched = false;
                for (uint32_t c = 0; c < cnt; ++c) {
                    if ((rows_batch[c] % HT_PER_B) == (HT_PER_B - 1)) {
                        zero_ragged_tile_rows<IN_IS_FP32, REM_ROWS>(w0 + c * tb);
                        touched = true;
                    }
                }
                if (touched) {
                    asm volatile("" ::: "memory");
                }
            }
            cb_push_back(cb_in0, RED_BATCH);
        }
    }
}
