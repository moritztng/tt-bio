// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): 8x12 (96-core) 2-sender split hardware multicast for in0 (1 tile-row per sender!),
// plus 2x2 gate & resid reads for the fused gated-residual epilogue.
// role: 0 = recv r0 & r1, 1 = send r0 & recv r1, 2 = recv r0 & send r1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(5); // number of 2-row chunks per core (1 at 512aa)
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    uint32_t a = 0;
    const uint32_t role = get_arg_val<uint32_t>(a++);
    const uint32_t m_start = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t r0_sx = get_arg_val<uint32_t>(a++); // sender x (if recv) or mcast x0 (if send)
    const uint32_t r0_sy = get_arg_val<uint32_t>(a++);
    const uint32_t r0_x1 = get_arg_val<uint32_t>(a++); // mcast x1 (if send)
    const uint32_t r0_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t r0_nd = get_arg_val<uint32_t>(a++); // mcast dests
    const uint32_t r1_sx = get_arg_val<uint32_t>(a++);
    const uint32_t r1_sy = get_arg_val<uint32_t>(a++);
    const uint32_t r1_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t r1_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t r1_nd = get_arg_val<uint32_t>(a++);
    const uint32_t has_extra = get_arg_val<uint32_t>(a++); // 1 on 11x10 senders to unicast to 12th col core
    const uint32_t ex_x = get_arg_val<uint32_t>(a++);
    const uint32_t ex_y = get_arg_val<uint32_t>(a++);

    const auto x = TensorAccessor(x_args, x_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const auto r = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_r0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_r1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_gate = tt::CBIndex::c_4;
    constexpr uint32_t cb_resid = tt::CBIndex::c_5;

    const uint32_t tb_x = get_tile_size(cb_r0);
    const uint32_t tb_g = get_tile_size(cb_gate);
    const uint32_t tb_r = get_tile_size(cb_resid);
    const uint32_t blk_bytes = KB * tb_x;

    volatile tt_l1_ptr uint32_t* r0_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* r0_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* r1_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* r1_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t r0_valid_addr = get_semaphore(1);
    const uint32_t r1_valid_addr = get_semaphore(3);

    const uint64_t r0_mcast = (role == 1)
        ? (noc_index == 0 ? get_noc_multicast_addr(r0_sx, r0_sy, r0_x1, r0_y1, 0)
                          : get_noc_multicast_addr(r0_x1, r0_y1, r0_sx, r0_sy, 0))
        : 0;
    const uint64_t r1_mcast = (role == 2)
        ? (noc_index == 0 ? get_noc_multicast_addr(r1_sx, r1_sy, r1_x1, r1_y1, 0)
                          : get_noc_multicast_addr(r1_x1, r1_y1, r1_sx, r1_sy, 0))
        : 0;
    const uint64_t r0_sready = (role != 1) ? get_noc_addr(r0_sx, r0_sy, get_semaphore(0)) : 0;
    const uint64_t r1_sready = (role != 2) ? get_noc_addr(r1_sx, r1_sy, get_semaphore(2)) : 0;
    const uint64_t ex_base = has_extra ? get_noc_addr(ex_x, ex_y, 0) : 0;

    if (role == 1) *r0_valid = 1;
    if (role == 2) *r1_valid = 1;

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t k0 = b * KB;
            cb_reserve_back(cb_r0, KB);
            cb_reserve_back(cb_r1, KB);

            // Step 1: non-blocking receiver ready signals + start sender reads
            if (role != 1) {
                noc_semaphore_set(r0_valid, 0);
                noc_semaphore_inc(r0_sready, 1);
            }
            if (role != 2) {
                noc_semaphore_set(r1_valid, 0);
                noc_semaphore_inc(r1_sready, 1);
            }
            uint32_t send_ptr = 0;
            if (role == 1) {
                send_ptr = get_write_ptr(cb_r0);
                const uint32_t base_tile = row0 * KT + k0;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(base_tile + k, x, send_ptr + k * tb_x);
                }
            } else if (role == 2) {
                send_ptr = get_write_ptr(cb_r1);
                const uint32_t base_tile = row1 * KT + k0;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(base_tile + k, x, send_ptr + k * tb_x);
                }
            }

            // Step 2: sender barrier + multicast (+ optional extra unicast to 12th col on 11x10)
            if (role == 1) {
                noc_async_read_barrier();
                noc_semaphore_wait(r0_ready, r0_nd + has_extra);
                noc_semaphore_set(r0_ready, 0);
                noc_async_write_multicast(send_ptr, r0_mcast | send_ptr, blk_bytes, r0_nd);
                noc_semaphore_set_multicast(r0_valid_addr, r0_mcast | r0_valid_addr, r0_nd);
                if (has_extra) {
                    noc_async_write(send_ptr, ex_base | send_ptr, blk_bytes);
                    noc_semaphore_set_remote(r0_valid_addr, ex_base | r0_valid_addr);
                }
                noc_async_writes_flushed();
            } else if (role == 2) {
                noc_async_read_barrier();
                noc_semaphore_wait(r1_ready, r1_nd + has_extra);
                noc_semaphore_set(r1_ready, 0);
                noc_async_write_multicast(send_ptr, r1_mcast | send_ptr, blk_bytes, r1_nd);
                noc_semaphore_set_multicast(r1_valid_addr, r1_mcast | r1_valid_addr, r1_nd);
                if (has_extra) {
                    noc_async_write(send_ptr, ex_base | send_ptr, blk_bytes);
                    noc_semaphore_set_remote(r1_valid_addr, ex_base | r1_valid_addr);
                }
                noc_async_writes_flushed();
            }

            // Step 3: receiver wait
            if (role != 1) noc_semaphore_wait(r0_valid, 1);
            if (role != 2) noc_semaphore_wait(r1_valid, 1);

            cb_push_back(cb_r0, KB);
            cb_push_back(cb_r1, KB);
        }

        // Read 2x2 gate & resid tiles in order [r0c0, r0c1, r1c0, r1c1]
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
    if (role != 0) noc_async_write_barrier();
}
