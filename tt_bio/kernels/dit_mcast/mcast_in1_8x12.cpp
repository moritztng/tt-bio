// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): 8x12 (96-core) 2-sender split hardware multicast for in1 (24 DRAM readers in parallel!),
// plus 2x2 output writer.
// role: 0 = recv c0 & c1, 1 = send c0 & recv c1, 2 = recv c0 & send c1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(4);
    constexpr auto w_args = TensorAccessorArgs<5>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);

    uint32_t a = 0;
    const uint32_t role = get_arg_val<uint32_t>(a++);
    const uint32_t m_start = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t c0_sx = get_arg_val<uint32_t>(a++);
    const uint32_t c0_sy = get_arg_val<uint32_t>(a++);
    const uint32_t c0_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t c0_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t c0_nd = get_arg_val<uint32_t>(a++);
    const uint32_t c1_sx = get_arg_val<uint32_t>(a++);
    const uint32_t c1_sy = get_arg_val<uint32_t>(a++);
    const uint32_t c1_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t c1_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t c1_nd = get_arg_val<uint32_t>(a++);

    const auto w = TensorAccessor(w_args, w_addr);
    const auto out = TensorAccessor(o_args, o_addr);

    constexpr uint32_t cb_c0 = tt::CBIndex::c_2;
    constexpr uint32_t cb_c1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_6;

    const uint32_t tb_w = get_tile_size(cb_c0);
    const uint32_t tb_o = get_tile_size(cb_out);
    const uint32_t blk_bytes = KB * tb_w;

    volatile tt_l1_ptr uint32_t* c0_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    volatile tt_l1_ptr uint32_t* c0_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* c1_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    volatile tt_l1_ptr uint32_t* c1_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
    const uint32_t c0_valid_addr = get_semaphore(5);
    const uint32_t c1_valid_addr = get_semaphore(7);

    const uint64_t c0_mcast = (role == 1)
        ? (noc_index == 0 ? get_noc_multicast_addr(c0_sx, c0_sy, c0_x1, c0_y1, 0)
                          : get_noc_multicast_addr(c0_x1, c0_y1, c0_sx, c0_sy, 0))
        : 0;
    const uint64_t c1_mcast = (role == 2)
        ? (noc_index == 0 ? get_noc_multicast_addr(c1_sx, c1_sy, c1_x1, c1_y1, 0)
                          : get_noc_multicast_addr(c1_x1, c1_y1, c1_sx, c1_sy, 0))
        : 0;
    const uint64_t c0_sready = (role != 1) ? get_noc_addr(c0_sx, c0_sy, get_semaphore(4)) : 0;
    const uint64_t c1_sready = (role != 2) ? get_noc_addr(c1_sx, c1_sy, get_semaphore(6)) : 0;

    if (role == 1) *c0_valid = 1;
    if (role == 2) *c1_valid = 1;

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t k0 = b * KB;
            cb_reserve_back(cb_c0, KB);
            cb_reserve_back(cb_c1, KB);

            if (role != 1) {
                noc_semaphore_set(c0_valid, 0);
                noc_semaphore_inc(c0_sready, 1);
            }
            if (role != 2) {
                noc_semaphore_set(c1_valid, 0);
                noc_semaphore_inc(c1_sready, 1);
            }
            uint32_t send_ptr = 0;
            if (role == 1) {
                send_ptr = get_write_ptr(cb_c0);
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page((k0 + k) * NT + n_start, w, send_ptr + k * tb_w);
                }
            } else if (role == 2) {
                send_ptr = get_write_ptr(cb_c1);
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page((k0 + k) * NT + n_start + 1, w, send_ptr + k * tb_w);
                }
            }

            if (role == 1) {
                noc_async_read_barrier();
                noc_semaphore_wait(c0_ready, c0_nd);
                noc_semaphore_set(c0_ready, 0);
                noc_async_write_multicast(send_ptr, c0_mcast | send_ptr, blk_bytes, c0_nd);
                noc_semaphore_set_multicast(c0_valid_addr, c0_mcast | c0_valid_addr, c0_nd);
                noc_async_writes_flushed();
            } else if (role == 2) {
                noc_async_read_barrier();
                noc_semaphore_wait(c1_ready, c1_nd);
                noc_semaphore_set(c1_ready, 0);
                noc_async_write_multicast(send_ptr, c1_mcast | send_ptr, blk_bytes, c1_nd);
                noc_semaphore_set_multicast(c1_valid_addr, c1_mcast | c1_valid_addr, c1_nd);
                noc_async_writes_flushed();
            }

            if (role != 1) noc_semaphore_wait(c0_valid, 1);
            if (role != 2) noc_semaphore_wait(c1_valid, 1);

            cb_push_back(cb_c0, KB);
            cb_push_back(cb_c1, KB);
        }

        cb_wait_front(cb_out, 4);
        uint32_t ro = get_read_ptr(cb_out);
        noc_async_write_page(row0 * NT + n_start,     out, ro);
        noc_async_write_page(row0 * NT + n_start + 1, out, ro + tb_o);
        noc_async_write_page(row1 * NT + n_start,     out, ro + 2 * tb_o);
        noc_async_write_page(row1 * NT + n_start + 1, out, ro + 3 * tb_o);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
}
