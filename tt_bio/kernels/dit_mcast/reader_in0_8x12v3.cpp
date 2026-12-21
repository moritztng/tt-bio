// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x12 (96-core) hardware-multicast in0 reader + gate/resid reader.
// When MM_GRES_SIG is defined, preloads cb_gate BEFORE block 0 so TRISC computes sigmoid during block-0 DRAM read!
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(5);
    constexpr uint32_t W_BAND = get_compile_time_arg_val(6);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(7),  get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11), get_compile_time_arg_val(12),
        get_compile_time_arg_val(13), get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17), get_compile_time_arg_val(18),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(19), get_compile_time_arg_val(20), get_compile_time_arg_val(21),
        get_compile_time_arg_val(22), get_compile_time_arg_val(23), get_compile_time_arg_val(24),
        get_compile_time_arg_val(25), get_compile_time_arg_val(26), get_compile_time_arg_val(27),
    };
    constexpr auto x_args = TensorAccessorArgs<28>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
#ifdef MM_GRES_IN_GATE
    constexpr auto ig_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
#endif

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);
#ifdef MM_GRES_IN_GATE
    const uint32_t ig_addr = get_common_arg_val<uint32_t>(4);
    const auto ig = TensorAccessor(ig_args, ig_addr);
    constexpr uint32_t cb_o_raw = tt::CBIndex::c_7;
    constexpr uint32_t cb_g_raw = tt::CBIndex::c_8;
    constexpr uint32_t cb_xg = tt::CBIndex::c_9;
#endif

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t m_start = r_idx * 2 * M_CHUNKS;
    const uint32_t n_start = c_idx * 2;

    const uint32_t role = (c_idx == W_BAND - 1) ? 1u : ((W_BAND == 11 && c_idx == 11) ? 2u : 0u);
    constexpr uint32_t ND = W_BAND - 1;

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
#ifdef MM_GRES_IN_GATE
    volatile tt_l1_ptr uint32_t* sem_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t one_addr = get_semaphore(4);
    *sem_one = 1;
#endif

    const uint32_t ry = phys_y[r_idx];
    const uint64_t mcast_base = (role == 1)
        ? get_noc_multicast_addr(phys_x[W_BAND - 2], ry, phys_x[0], ry, 0)
        : 0;
    const uint64_t sready_noc = (role == 0)
        ? get_noc_addr(phys_x[W_BAND - 1], ry, get_semaphore(0))
        : 0;

    if (role == 1) *sem_valid = 1;

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

#ifdef MM_GRES_SIG
        // Preload gate tiles first so TRISC runs fp32 sigmoid during block-0 DRAM weight read!
        cb_reserve_back(cb_gate, 4);
        {
            uint32_t gw = get_write_ptr(cb_gate);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g, gw);
            noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g, gw + tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g, gw + 2 * tb_g);
            noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g, gw + 3 * tb_g);
            noc_async_read_barrier();
        }
        cb_push_back(cb_gate, 4);
#endif

#ifdef MM_GRES_IN_GATE
        // Parallel-row preload: all NB cores in each row fetch their own x & ig slice simultaneously!
        if (c_idx < NB) {
            const uint32_t k0 = c_idx * KB;
            cb_reserve_back(cb_o_raw, blk_tiles);
            cb_reserve_back(cb_g_raw, blk_tiles);
            const uint32_t po = get_write_ptr(cb_o_raw);
            const uint32_t pg = get_write_ptr(cb_g_raw);
            uint32_t po0 = po, po1 = po + KB * tb_x;
            uint32_t pg0 = pg, pg1 = pg + KB * tb_x;
            uint32_t base0 = row0 * KT + k0, base1 = row1 * KT + k0;
            for (uint32_t k = 0; k < KB; ++k) {
                noc_async_read_page(base0 + k, x, po0); po0 += tb_x;
                noc_async_read_page(base1 + k, x, po1); po1 += tb_x;
                noc_async_read_page(base0 + k, ig, pg0); pg0 += tb_x;
                noc_async_read_page(base1 + k, ig, pg1); pg1 += tb_x;
            }
            noc_async_read_barrier();
            cb_push_back(cb_o_raw, blk_tiles);
            cb_push_back(cb_g_raw, blk_tiles);
        }
#endif
        for (uint32_t b = 0; b < NB; ++b) {
#ifdef MM_GRES_IN_GATE
            cb_reserve_back(cb_in0, blk_tiles);
            if (c_idx == b) {
                cb_wait_front(cb_xg, blk_tiles);
                const uint32_t src_ptr = get_read_ptr(cb_xg);
                const uint32_t dst_ptr = get_write_ptr(cb_in0);
                noc_semaphore_wait(sem_ready, ND);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write(src_ptr, get_noc_addr(mx, my, dst_ptr), blk_bytes);
                if (b > 0) {
                    const uint64_t mc_l = get_noc_multicast_addr(phys_x[b - 1], ry, phys_x[0], ry, 0);
                    noc_async_write_multicast(src_ptr, mc_l | dst_ptr, blk_bytes, b, true);
                    noc_semaphore_set_multicast(one_addr, mc_l | valid_addr, b, false);
                }
                if (b + 1 < W_BAND) {
                    if (b > 0) noc_async_writes_flushed();
                    const uint64_t mc_r = get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[b + 1], ry, 0);
                    noc_async_write_multicast(src_ptr, mc_r | dst_ptr, blk_bytes, W_BAND - 1 - b, true);
                    noc_semaphore_set_multicast(one_addr, mc_r | valid_addr, W_BAND - 1 - b, false);
                }
                noc_async_write_barrier();
                cb_pop_front(cb_xg, blk_tiles);
            } else {
                noc_semaphore_set(sem_valid, 0);
                noc_semaphore_inc(get_noc_addr(phys_x[b], ry, get_semaphore(0)), 1);
                noc_semaphore_wait(sem_valid, 1);
            }
            cb_push_back(cb_in0, blk_tiles);
#else
            cb_reserve_back(cb_in0, blk_tiles);
            if (role != 0) {
                const uint32_t k0 = b * KB;
                const uint32_t ptr = get_write_ptr(cb_in0);
                uint32_t p0 = ptr, p1 = ptr + KB * tb_x;
                uint32_t base0 = row0 * KT + k0, base1 = row1 * KT + k0;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(base0 + k, x, p0); p0 += tb_x;
                    noc_async_read_page(base1 + k, x, p1); p1 += tb_x;
                }
                noc_async_read_barrier();
                if (role == 1) {
                    noc_semaphore_wait(sem_ready, ND);
                    noc_semaphore_set(sem_ready, 0);
                    noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, ND, true);
                    noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, ND, false);
                }
            } else {
                noc_semaphore_set(sem_valid, 0);
                noc_semaphore_inc(sready_noc, 1);
                noc_semaphore_wait(sem_valid, 1);
            }
            cb_push_back(cb_in0, blk_tiles);
#endif

            if (b + 1 == NB) {
#ifndef MM_GRES_SIG
                cb_reserve_back(cb_gate, 4);
                uint32_t gw = get_write_ptr(cb_gate);
                noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g, gw);
                noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g, gw + tb_g);
                noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g, gw + 2 * tb_g);
                noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g, gw + 3 * tb_g);
#endif
                cb_reserve_back(cb_resid, 4);
                uint32_t rw = get_write_ptr(cb_resid);
                noc_async_read_page(row0 * NT + n_start,     r, rw);
                noc_async_read_page(row0 * NT + n_start + 1, r, rw + tb_r);
                noc_async_read_page(row1 * NT + n_start,     r, rw + 2 * tb_r);
                noc_async_read_page(row1 * NT + n_start + 1, r, rw + 3 * tb_r);

                noc_async_read_barrier();
#ifndef MM_GRES_SIG
                cb_push_back(cb_gate, 4);
#endif
                cb_push_back(cb_resid, 4);
            }
        }
    }
    if (role == 1) noc_async_write_barrier();
}
