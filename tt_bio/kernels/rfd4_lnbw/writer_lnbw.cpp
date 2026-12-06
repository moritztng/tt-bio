// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pipelined LayerNorm / RMSNorm backward writer with single-barrier row writes and
// in-kernel cross-core L1 semaphore reduction (tt_bio/lnbw.py).
// - EXACT_RED=0 (bf16 inputs): hardware REDUCE_COL in compute (zero soft-float BRISC loop).
// - EXACT_RED=1 (fp32 inputs): exact 24-bit IEEE-754 fp32 fold on reducer cores.
#include "api/dataflow/dataflow_api.h"

namespace {
FORCE_INLINE void zero_tail_rows(uint32_t base_addr, uint32_t num_cores, uint32_t n_red_tiles, uint32_t rounds) {
    const uint32_t last_tile = n_red_tiles - 1;
    const uint32_t start_r = num_cores - last_tile * 32;
    if (start_r >= 32) {
        return;
    }
    for (uint32_t slot = 0; slot < rounds; ++slot) {
        const uint32_t tile_addr = base_addr + (slot * n_red_tiles + last_tile) * 4096;
        for (uint32_t r = start_r; r < 32; ++r) {
            const uint32_t off0 = (r < 16) ? (r * 64) : (2048 + (r - 16) * 64);
            const uint32_t off1 = (r < 16) ? (1024 + r * 64) : (3072 + (r - 16) * 64);
            volatile tt_l1_ptr uint32_t* p0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr + off0);
            volatile tt_l1_ptr uint32_t* p1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr + off1);
            for (uint32_t i = 0; i < 16; ++i) {
                p0[i] = 0;
                p1[i] = 0;
            }
        }
    }
}

FORCE_INLINE void fold_32_rows_exact_fp32(uint32_t tile_addr) {
    volatile tt_l1_ptr float* p = reinterpret_cast<volatile tt_l1_ptr float*>(tile_addr);
    float acc0[16], acc1[16];
    for (uint32_t c = 0; c < 16; ++c) {
        acc0[c] = p[c];
        acc1[c] = p[256 + c];
    }
    for (uint32_t r = 1; r < 16; ++r) {
        const uint32_t b0 = r * 16;
        const uint32_t b1 = 256 + b0;
        for (uint32_t c = 0; c < 16; ++c) {
            acc0[c] += p[b0 + c];
            acc1[c] += p[b1 + c];
        }
    }
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t b2 = 512 + r * 16;
        const uint32_t b3 = 768 + r * 16;
        for (uint32_t c = 0; c < 16; ++c) {
            acc0[c] += p[b2 + c];
            acc1[c] += p[b3 + c];
        }
    }
    for (uint32_t c = 0; c < 16; ++c) {
        p[c] = acc0[c];
        p[256 + c] = acc1[c];
    }
    volatile tt_l1_ptr uint32_t* pu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_addr);
    for (uint32_t i = 16; i < 256; ++i) {
        pu[i] = 0;
        pu[256 + i] = 0;
    }
    for (uint32_t i = 512; i < 1024; ++i) {
        pu[i] = 0;
    }
}
}  // namespace

void kernel_main() {
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_W = get_compile_time_arg_val(1);
    constexpr uint32_t DO_BETA = get_compile_time_arg_val(2);
    constexpr uint32_t IN_KERNEL_RED = get_compile_time_arg_val(3);
    constexpr uint32_t NUM_CORES = get_compile_time_arg_val(4);
    constexpr uint32_t N_RED_CORES = get_compile_time_arg_val(5);
    constexpr uint32_t N_RED_TILES = get_compile_time_arg_val(6);
    constexpr uint32_t ROUNDS = get_compile_time_arg_val(7);
    constexpr uint32_t SEM_ID = get_compile_time_arg_val(8);
    constexpr uint32_t EXACT_RED = get_compile_time_arg_val(9);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_wo_gn = 20;
    constexpr uint32_t cb_red_gn = 21;
    constexpr uint32_t cb_red_b = 22;
    constexpr uint32_t cb_red_out = 23;

    constexpr auto d_args = TensorAccessorArgs<10>();
    constexpr auto p_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();

    const auto sd = TensorAccessor(d_args, dst_addr);
    const uint32_t tb = get_tile_size(cb_out);

    uint32_t rx_gn_base = 0;
    uint32_t rx_b_base = 0;
    const uint32_t core = DO_W ? get_arg_val<uint32_t>(2) : 0;
    if constexpr (DO_W && IN_KERNEL_RED) {
        rx_gn_base = get_write_ptr(cb_red_gn);
        if constexpr (DO_BETA) {
            rx_b_base = get_write_ptr(cb_red_b);
        }
        if (core < N_RED_CORES) {
            zero_tail_rows(rx_gn_base, NUM_CORES, N_RED_TILES, ROUNDS);
            if constexpr (DO_BETA) {
                zero_tail_rows(rx_b_base, NUM_CORES, N_RED_TILES, ROUNDS);
            }
        }
    }

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t page = (first_row + r) * Wt;
        cb_wait_front(cb_out, Wt);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < Wt; ++j, rd += tb) {
            noc_async_write_page(page + j, sd, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, Wt);
    }

    if constexpr (DO_W) {
        const auto sgn = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1));
        const uint32_t ta = get_tile_size(cb_wo_gn);

        if constexpr (!IN_KERNEL_RED) {
            if (num_rows > 0) {
                cb_wait_front(cb_wo_gn, Wt);
                uint32_t ra = get_read_ptr(cb_wo_gn);
                for (uint32_t j = 0; j < Wt; ++j, ra += ta) {
                    noc_async_write_page(j, sgn, ra);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_wo_gn, Wt);
                if constexpr (DO_BETA) {
                    const auto sb = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));
                    cb_wait_front(cb_wo_gn, Wt);
                    uint32_t rb = get_read_ptr(cb_wo_gn);
                    for (uint32_t j = 0; j < Wt; ++j, rb += ta) {
                        noc_async_write_page(j, sb, rb);
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_wo_gn, Wt);
                }
            }
        } else {
            const uint32_t sem_addr = get_semaphore(SEM_ID);
            const uint32_t tile_idx = core >> 5;
            const uint32_t row_in_tile = core & 31;
            const uint32_t off0 = (row_in_tile < 16) ? (row_in_tile * 64) : (2048 + (row_in_tile - 16) * 64);
            const uint32_t off1 = (row_in_tile < 16) ? (1024 + row_in_tile * 64) : (3072 + (row_in_tile - 16) * 64);

            cb_wait_front(cb_wo_gn, Wt);
            uint32_t ra = get_read_ptr(cb_wo_gn);
            for (uint32_t j = 0; j < Wt; ++j, ra += ta) {
                const uint32_t rc = (N_RED_CORES == Wt) ? j : (j % N_RED_CORES);
                const uint32_t slot = (N_RED_CORES == Wt) ? 0 : (j / N_RED_CORES);
                const uint32_t packed_xy = get_common_arg_val<uint32_t>(3 + rc);
                const uint32_t rx_x = packed_xy >> 16;
                const uint32_t rx_y = packed_xy & 0xFFFF;
                const uint32_t dst_tile_base = rx_gn_base + (slot * N_RED_TILES + tile_idx) * 4096;
                noc_async_write(ra, get_noc_addr(rx_x, rx_y, dst_tile_base + off0), 64);
                noc_async_write(ra + 1024, get_noc_addr(rx_x, rx_y, dst_tile_base + off1), 64);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_wo_gn, Wt);

            if constexpr (DO_BETA) {
                cb_wait_front(cb_wo_gn, Wt);
                uint32_t rb = get_read_ptr(cb_wo_gn);
                for (uint32_t j = 0; j < Wt; ++j, rb += ta) {
                    const uint32_t rc = (N_RED_CORES == Wt) ? j : (j % N_RED_CORES);
                    const uint32_t slot = (N_RED_CORES == Wt) ? 0 : (j / N_RED_CORES);
                    const uint32_t packed_xy = get_common_arg_val<uint32_t>(3 + rc);
                    const uint32_t rx_x = packed_xy >> 16;
                    const uint32_t rx_y = packed_xy & 0xFFFF;
                    const uint32_t dst_tile_base = rx_b_base + (slot * N_RED_TILES + tile_idx) * 4096;
                    noc_async_write(rb, get_noc_addr(rx_x, rx_y, dst_tile_base + off0), 64);
                    noc_async_write(rb + 1024, get_noc_addr(rx_x, rx_y, dst_tile_base + off1), 64);
                }
                noc_async_writes_flushed();
                cb_pop_front(cb_wo_gn, Wt);
            }

            noc_async_write_barrier();
            for (uint32_t rc = 0; rc < N_RED_CORES; ++rc) {
                const uint32_t packed_xy = get_common_arg_val<uint32_t>(3 + rc);
                const uint32_t rx_x = packed_xy >> 16;
                const uint32_t rx_y = packed_xy & 0xFFFF;
                noc_semaphore_inc(get_noc_addr(rx_x, rx_y, sem_addr), 1);
            }
            noc_async_atomic_barrier();

            if (core < N_RED_CORES) {
                volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
                noc_semaphore_wait(sem_ptr, NUM_CORES);
                noc_semaphore_set(sem_ptr, 0);

                cb_reserve_back(cb_red_gn, ROUNDS * N_RED_TILES);
                cb_push_back(cb_red_gn, ROUNDS * N_RED_TILES);
                if constexpr (DO_BETA) {
                    cb_reserve_back(cb_red_b, ROUNDS * N_RED_TILES);
                    cb_push_back(cb_red_b, ROUNDS * N_RED_TILES);
                }

                for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
                    const uint32_t j = core + slot * N_RED_CORES;
                    if (j < Wt) {
                        cb_wait_front(cb_red_out, 1);
                        const uint32_t ptr = get_read_ptr(cb_red_out);
                        if constexpr (EXACT_RED) {
                            fold_32_rows_exact_fp32(ptr);
                        }
                        noc_async_write_page(j, sgn, ptr);
                        noc_async_writes_flushed();
                        cb_pop_front(cb_red_out, 1);
                    }
                }
                if constexpr (DO_BETA) {
                    const auto sb = TensorAccessor(p_args, get_common_arg_val<uint32_t>(2));
                    for (uint32_t slot = 0; slot < ROUNDS; ++slot) {
                        const uint32_t j = core + slot * N_RED_CORES;
                        if (j < Wt) {
                            cb_wait_front(cb_red_out, 1);
                            const uint32_t ptr = get_read_ptr(cb_red_out);
                            if constexpr (EXACT_RED) {
                                fold_32_rows_exact_fp32(ptr);
                            }
                            noc_async_write_page(j, sb, ptr);
                            noc_async_writes_flushed();
                            cb_pop_front(cb_red_out, 1);
                        }
                    }
                }
            }
        }
    }
    noc_async_write_barrier();
}
