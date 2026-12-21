// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x8 (64-core) Wormhole hardware-multicast in0 reader + gate/resid reader (2x3 output tiles/core).
// When MM_GRES_SIG is defined, preloads cb_gate BEFORE block 0 so TRISC computes sigmoid during block-0 DRAM read.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(5);
    constexpr uint32_t phys_x[8] = {
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13),
    };
    constexpr uint32_t phys_y[8] = {
        get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19),
        get_compile_time_arg_val(20), get_compile_time_arg_val(21),
    };
    constexpr auto x_args = TensorAccessorArgs<22>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);
    const uint32_t g_shared = get_common_arg_val<uint32_t>(4);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

    const uint32_t m_start = r_idx * 2 * M_CHUNKS;
    const uint32_t n_start = c_idx * 3;
    const bool is_sender = (c_idx == 7);
    constexpr uint32_t ND = 7;

    const auto x = TensorAccessor(x_args, x_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const auto r = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;

    const uint32_t tb_x = get_tile_size(cb_in0);
    const uint32_t tb_g = get_tile_size(cb_gate);
    const uint32_t tb_r = get_tile_size(cb_resid);
    constexpr uint32_t blk_tiles = 2 * KB;
    const uint32_t blk_bytes = blk_tiles * tb_x;

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t valid_addr = get_semaphore(1);

    const uint32_t ry = phys_y[r_idx];
    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(phys_x[6], ry, phys_x[0], ry, 0)
        : 0;
    const uint64_t sready_noc = !is_sender
        ? get_noc_addr(phys_x[7], ry, get_semaphore(0))
        : 0;

    if (is_sender) *sem_valid = 1;

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;
        uint32_t gr0 = row0, gr1 = row1;
        if (g_shared) {
            while (gr0 >= g_shared) gr0 -= g_shared;
            while (gr1 >= g_shared) gr1 -= g_shared;
        }

#ifdef MM_GRES_SIG
        cb_reserve_back(cb_gate, 6);
        {
            uint32_t gw = get_write_ptr(cb_gate);
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(gr0 * G_STRIDE + g_col_off + n_start + j, g, gw + j * tb_g);
            for (uint32_t j = 0; j < 3; ++j)
                noc_async_read_page(gr1 * G_STRIDE + g_col_off + n_start + j, g, gw + (3 + j) * tb_g);
            noc_async_read_barrier();
        }
        cb_push_back(cb_gate, 6);
#endif

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in0, blk_tiles);
            if (is_sender) {
                const uint32_t k0 = b * KB;
                const uint32_t ptr = get_write_ptr(cb_in0);
                uint32_t p0 = ptr, p1 = ptr + KB * tb_x;
                uint32_t base0 = row0 * KT + k0, base1 = row1 * KT + k0;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(base0 + k, x, p0); p0 += tb_x;
                    noc_async_read_page(base1 + k, x, p1); p1 += tb_x;
                }
                noc_async_read_barrier();
                noc_semaphore_wait(sem_ready, ND);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, ND, true);
                noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, ND, false);
            } else {
                noc_semaphore_set(sem_valid, 0);
                noc_semaphore_inc(sready_noc, 1);
                noc_semaphore_wait(sem_valid, 1);
            }
            cb_push_back(cb_in0, blk_tiles);

            if (b + 1 == NB) {
#ifndef MM_GRES_SIG
                cb_reserve_back(cb_gate, 6);
                uint32_t gw = get_write_ptr(cb_gate);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(gr0 * G_STRIDE + g_col_off + n_start + j, g, gw + j * tb_g);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(gr1 * G_STRIDE + g_col_off + n_start + j, g, gw + (3 + j) * tb_g);
#endif
                cb_reserve_back(cb_resid, 6);
                uint32_t rw = get_write_ptr(cb_resid);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row0 * NT + n_start + j, r, rw + j * tb_r);
                for (uint32_t j = 0; j < 3; ++j)
                    noc_async_read_page(row1 * NT + n_start + j, r, rw + (3 + j) * tb_r);

                noc_async_read_barrier();
#ifndef MM_GRES_SIG
                cb_push_back(cb_gate, 6);
#endif
                cb_push_back(cb_resid, 6);
            }
        }
    }
    if (is_sender) noc_async_write_barrier();
}
