// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x12 (96-core) hardware-multicast in1 reader + 2x2 output writer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(4);
    constexpr uint32_t W_BAND = get_compile_time_arg_val(5);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),  get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21), get_compile_time_arg_val(22), get_compile_time_arg_val(23),
        get_compile_time_arg_val(24), get_compile_time_arg_val(25), get_compile_time_arg_val(26),
    };
    constexpr auto w_args = TensorAccessorArgs<27>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i) { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t m_start = r_idx * 2 * M_CHUNKS;
    const uint32_t n_start = c_idx * 2;
    const bool is_sender = (r_idx == 0);

    const auto w = TensorAccessor(w_args, w_addr);
    const auto out = TensorAccessor(o_args, o_addr);

    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;

    const uint32_t tb_w = get_tile_size(cb_in1);
    const uint32_t tb_o = get_tile_size(cb_out);
    constexpr uint32_t blk_tiles = 2 * KB;
    const uint32_t blk_bytes = blk_tiles * tb_w;

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t valid_addr = get_semaphore(3);

    const uint64_t mcast_base = is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
            : get_noc_multicast_addr(phys_x[1], phys_y[8], phys_x[7], phys_y[8], 0))
        : 0;
    const uint64_t sready_noc = is_sender
        ? 0
        : ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
            : get_noc_addr(phys_x[0], phys_y[8], get_semaphore(2)));

    if (is_sender) *sem_valid = 1;

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in1, blk_tiles);
            if (is_sender) {
                const uint32_t k0 = b * KB;
                const uint32_t ptr = get_write_ptr(cb_in1);
                uint32_t p = ptr;
                uint32_t tile_id = k0 * NT + n_start;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page(tile_id,     w, p);
                    noc_async_read_page(tile_id + 1, w, p + tb_w);
                    p += 2 * tb_w;
                    tile_id += NT;
                }
                noc_async_read_barrier();
                noc_semaphore_wait(sem_ready, 7);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, 7, true);
                noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, 7, false);
            } else {
                noc_semaphore_set(sem_valid, 0);
                noc_semaphore_inc(sready_noc, 1);
                noc_semaphore_wait(sem_valid, 1);
            }
            cb_push_back(cb_in1, blk_tiles);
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
