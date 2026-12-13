// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unified Blackhole 12x10 2D-parallel leading-axis sum writer + NOC-1 dual reader (NCRISC).
//
// Zero per-core runtime args: derives slice and physical leader NOC coordinates from logical
// core coordinates and packed 8-word Cartesian PHYS_X/PHYS_Y compile-time LUTs.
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

template <uint32_t OUT_IS_BF16>
static FORCE_INLINE void zero_non_row0(uint32_t l1_addr) {
    uint32_t* p = reinterpret_cast<uint32_t*>(l1_addr);
    if constexpr (OUT_IS_BF16) {
        for (uint32_t i = 8; i < 128; ++i) p[i] = 0;
        for (uint32_t i = 136; i < 512; ++i) p[i] = 0;
    } else {
        for (uint32_t i = 16; i < 256; ++i) p[i] = 0;
        for (uint32_t i = 272; i < 1024; ++i) p[i] = 0;
    }
    asm volatile("" ::: "memory");
}

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);

    constexpr uint32_t T = get_compile_time_arg_val(0);
    constexpr uint32_t ROWS = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t GX = get_compile_time_arg_val(3);
    constexpr uint32_t NCORES = get_compile_time_arg_val(4);
    constexpr uint32_t DO_REDUCE_COL = get_compile_time_arg_val(5);
    constexpr uint32_t IN_IS_FP32 = get_compile_time_arg_val(6);
    constexpr uint32_t OUT_IS_BF16 = get_compile_time_arg_val(7);
    constexpr uint32_t REM_ROWS = get_compile_time_arg_val(8);
    constexpr uint32_t HT_PER_B = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_ID = get_compile_time_arg_val(10);
    // Packed Cartesian logical -> physical NOC coordinate LUT (up to 16 cols x 16 rows).
    constexpr uint32_t PX0 = get_compile_time_arg_val(11);
    constexpr uint32_t PX1 = get_compile_time_arg_val(12);
    constexpr uint32_t PX2 = get_compile_time_arg_val(13);
    constexpr uint32_t PX3 = get_compile_time_arg_val(14);
    constexpr uint32_t PY0 = get_compile_time_arg_val(15);
    constexpr uint32_t PY1 = get_compile_time_arg_val(16);
    constexpr uint32_t PY2 = get_compile_time_arg_val(17);
    constexpr uint32_t PY3 = get_compile_time_arg_val(18);
    constexpr uint32_t RED_BATCH = 3;

    const uint32_t cid = get_absolute_logical_y() * GX + get_absolute_logical_x();
    uint32_t first_out, num_out, r_start1, n1, p_idx, leader_x, leader_y;
    if constexpr (P > 1) {
        constexpr uint32_t BASE_R = ROWS / P;
        constexpr uint32_t REM_R = ROWS % P;
        const uint32_t t = cid / P;
        p_idx = cid - t * P;
        const uint32_t n_rows = BASE_R + (p_idx < REM_R ? 1u : 0u);
        const uint32_t r_start = p_idx * BASE_R + (p_idx < REM_R ? p_idx : REM_R);
        const uint32_t n0 = (n_rows + 1u) >> 1;
        r_start1 = r_start + n0;
        n1 = n_rows - n0;
        first_out = t;
        num_out = 1;

        const uint32_t lcid = t * P;
        const uint32_t lcy = lcid / GX;
        const uint32_t lcx = lcid - lcy * GX;
        const uint32_t px_words[4] = {PX0, PX1, PX2, PX3};
        const uint32_t py_words[4] = {PY0, PY1, PY2, PY3};
        leader_x = (px_words[lcx >> 2] >> ((lcx & 3u) * 8u)) & 0xFFu;
        leader_y = (py_words[lcy >> 2] >> ((lcy & 3u) * 8u)) & 0xFFu;
    } else {
        constexpr uint32_t BASE_T = T / NCORES;
        constexpr uint32_t REM_T = T % NCORES;
        first_out = cid * BASE_T + (cid < REM_T ? cid : REM_T);
        num_out = BASE_T + (cid < REM_T ? 1u : 0u);
        const uint32_t n0 = (ROWS + 1u) >> 1;
        r_start1 = n0;
        n1 = ROWS - n0;
        p_idx = 0;
        leader_x = 0;
        leader_y = 0;
    }

    if (num_out == 0) {
        return;
    }

    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_recv = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_loc = tt::CBIndex::c_17;

    constexpr auto src_args = TensorAccessorArgs<19>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto ssrc = TensorAccessor(src_args, src_addr);
    const auto sdst = TensorAccessor(dst_args, dst_addr);

    const uint32_t tb_in = get_tile_size(cb_in1);
    const uint32_t r_shift = (n1 > 0) ? ((cid * 5u) % n1) : 0;

    if constexpr (P > 1) {
        const uint32_t recv_base = get_write_ptr(cb_recv);
        const uint32_t sem_addr = get_semaphore(SEM_ID);
        if (p_idx == 0) {
            cb_reserve_back(cb_recv, P - 1);
        }

        if (n1 > 0) {
            uint32_t idx = r_shift;
            for (uint32_t k0 = 0; k0 < n1; k0 += RED_BATCH) {
                const uint32_t rem = n1 - k0;
                const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
                cb_reserve_back(cb_in1, RED_BATCH);
                const uint32_t w0 = get_write_ptr(cb_in1);
                uint32_t w = w0;
                uint32_t rows_batch[RED_BATCH];
                for (uint32_t c = 0; c < cnt; ++c, w += tb_in) {
                    const uint32_t r = r_start1 + idx;
                    rows_batch[c] = r;
                    noc_async_read_page(r * T + first_out, ssrc, w);
                    if (++idx == n1) {
                        idx = 0;
                    }
                }
                noc_async_read_barrier();
                if constexpr (REM_ROWS != 0) {
                    bool touched = false;
                    for (uint32_t c = 0; c < cnt; ++c) {
                        if ((rows_batch[c] % HT_PER_B) == (HT_PER_B - 1)) {
                            zero_ragged_tile_rows<IN_IS_FP32, REM_ROWS>(w0 + c * tb_in);
                            touched = true;
                        }
                    }
                    if (touched) {
                        asm volatile("" ::: "memory");
                    }
                }
                cb_push_back(cb_in1, RED_BATCH);
            }
        }

        if (p_idx > 0) {
            constexpr uint32_t fp32_tile_bytes = 32 * 32 * 4;
            cb_wait_front(cb_loc, 1);
            const uint32_t rd_loc = get_read_ptr(cb_loc);
            const uint64_t dst_noc = get_noc_addr(
                leader_x, leader_y, recv_base + (p_idx - 1) * fp32_tile_bytes);
            noc_async_write(rd_loc, dst_noc, fp32_tile_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(leader_x, leader_y, sem_addr), 1);
            noc_async_atomic_barrier();
            cb_pop_front(cb_loc, 1);
            return;
        }

        volatile tt_l1_ptr uint32_t* sem_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait(sem_ptr, P - 1);
        noc_semaphore_set(sem_ptr, 0);
        invalidate_l1_cache();
        cb_push_back(cb_recv, P - 1);

        cb_wait_front(cb_out, 1);
        const uint32_t rd = get_read_ptr(cb_out);
        if constexpr (DO_REDUCE_COL) {
            zero_non_row0<OUT_IS_BF16>(rd);
        }
        noc_async_write_page(first_out, sdst, rd);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1);
    } else {
        for (uint32_t ot = 0; ot < num_out; ++ot) {
            const uint32_t t = first_out + ot;
            if (n1 > 0) {
                uint32_t idx = r_shift;
                for (uint32_t k0 = 0; k0 < n1; k0 += RED_BATCH) {
                    const uint32_t rem = n1 - k0;
                    const uint32_t cnt = (rem < RED_BATCH) ? rem : RED_BATCH;
                    cb_reserve_back(cb_in1, RED_BATCH);
                    const uint32_t w0 = get_write_ptr(cb_in1);
                    uint32_t w = w0;
                    uint32_t rows_batch[RED_BATCH];
                    for (uint32_t c = 0; c < cnt; ++c, w += tb_in) {
                        const uint32_t r = r_start1 + idx;
                        rows_batch[c] = r;
                        noc_async_read_page(r * T + t, ssrc, w);
                        if (++idx == n1) {
                            idx = 0;
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (REM_ROWS != 0) {
                        bool touched = false;
                        for (uint32_t c = 0; c < cnt; ++c) {
                            if ((rows_batch[c] % HT_PER_B) == (HT_PER_B - 1)) {
                                zero_ragged_tile_rows<IN_IS_FP32, REM_ROWS>(w0 + c * tb_in);
                                touched = true;
                            }
                        }
                        if (touched) {
                            asm volatile("" ::: "memory");
                        }
                    }
                    cb_push_back(cb_in1, RED_BATCH);
                }
            }
            cb_wait_front(cb_out, 1);
            const uint32_t rd = get_read_ptr(cb_out);
            if constexpr (DO_REDUCE_COL) {
                zero_non_row0<OUT_IS_BF16>(rd);
            }
            noc_async_write_page(t, sdst, rd);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
        noc_async_write_barrier();
    }
}
