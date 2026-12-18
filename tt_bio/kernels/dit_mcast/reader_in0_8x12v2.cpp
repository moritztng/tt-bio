// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): 8x12 (96-core) single-sender torus-aligned (-x) hardware multicast for in0 ([2, KB] tiles),
// linked semaphore (zero writes_flushed in K-loop), plus overlapped 2x2 gate & resid reads.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(5);
    constexpr uint32_t IS_SENDER = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    uint32_t a = 0;
    const uint32_t m_start = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t sx = get_arg_val<uint32_t>(a++); // sender x (if recv) or mcast x0 (if send)
    const uint32_t sy = get_arg_val<uint32_t>(a++); // sender y (if recv) or mcast y0 (if send)
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t ry1 = get_arg_val<uint32_t>(a++);
    const uint32_t nd = get_arg_val<uint32_t>(a++);
    const uint32_t has_extra = get_arg_val<uint32_t>(a++);
    const uint32_t ex_x = get_arg_val<uint32_t>(a++);
    const uint32_t ex_y = get_arg_val<uint32_t>(a++);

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

    const uint64_t mcast_base = IS_SENDER
        ? (noc_index == 0 ? get_noc_multicast_addr(sx, sy, rx1, ry1, 0)
                          : get_noc_multicast_addr(rx1, ry1, sx, sy, 0))
        : 0;
    const uint64_t sready_noc = IS_SENDER ? 0 : get_noc_addr(sx, sy, get_semaphore(0));
    const uint64_t ex_base = (IS_SENDER && has_extra) ? get_noc_addr(ex_x, ex_y, 0) : 0;

    if constexpr (IS_SENDER) {
        *sem_valid = 1;
    }

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in0, blk_tiles);
            if constexpr (IS_SENDER) {
                const uint32_t k0 = b * KB;
                const uint32_t ptr = get_write_ptr(cb_in0);
                const uint32_t base0 = row0 * KT + k0;
                const uint32_t base1 = row1 * KT + k0;
                uint32_t p0 = ptr;
                uint32_t p1 = ptr + KB * tb_x;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(base0 + k, x, p0);
                    p0 += tb_x;
                    noc_async_read_page(base1 + k, x, p1);
                    p1 += tb_x;
                }
                noc_async_read_barrier();
                noc_semaphore_wait(sem_ready, nd + has_extra);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, nd, true);
                noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, nd, false);
                if (has_extra) {
                    noc_async_write(ptr, ex_base | ptr, blk_bytes);
                    noc_semaphore_set_remote(valid_addr, ex_base | valid_addr);
                }
            } else {
                noc_semaphore_set(sem_valid, 0);
                noc_semaphore_inc(sready_noc, 1);
                noc_semaphore_wait(sem_valid, 1);
            }
            cb_push_back(cb_in0, blk_tiles);

            // Overlap gate & resid reads with the last K-block compute
            if (b + 1 == NB) {
                cb_reserve_back(cb_gate, 4);
                uint32_t gw = get_write_ptr(cb_gate);
                noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start,     g, gw);
                noc_async_read_page(row0 * G_STRIDE + g_col_off + n_start + 1, g, gw + tb_g);
                noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start,     g, gw + 2 * tb_g);
                noc_async_read_page(row1 * G_STRIDE + g_col_off + n_start + 1, g, gw + 3 * tb_g);

                cb_reserve_back(cb_resid, 4);
                uint32_t rw = get_write_ptr(cb_resid);
                noc_async_read_page(row0 * NT + n_start,     r, rw);
                noc_async_read_page(row0 * NT + n_start + 1, r, rw + tb_r);
                noc_async_read_page(row1 * NT + n_start,     r, rw + 2 * tb_r);
                noc_async_read_page(row1 * NT + n_start + 1, r, rw + 3 * tb_r);

                noc_async_read_barrier();
                cb_push_back(cb_gate, 4);
                cb_push_back(cb_resid, 4);
            }
        }
    }
    if constexpr (IS_SENDER) {
        noc_async_write_barrier();
    }
}
