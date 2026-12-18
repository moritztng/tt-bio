// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): 8x12 (96-core) single-sender torus-aligned (+y / +x) hardware multicast for in1 ([KB, 2] tiles),
// linked semaphore (zero writes_flushed in K-loop), plus 2x2 output writer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t M_CHUNKS = get_compile_time_arg_val(4);
    constexpr uint32_t IS_SENDER = get_compile_time_arg_val(5);
    constexpr auto w_args = TensorAccessorArgs<6>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);

    uint32_t a = 0;
    const uint32_t m_start = get_arg_val<uint32_t>(a++);
    const uint32_t n_start = get_arg_val<uint32_t>(a++);
    const uint32_t sx = get_arg_val<uint32_t>(a++);
    const uint32_t sy = get_arg_val<uint32_t>(a++);
    const uint32_t rx1 = get_arg_val<uint32_t>(a++);
    const uint32_t ry1 = get_arg_val<uint32_t>(a++);
    const uint32_t nd = get_arg_val<uint32_t>(a++);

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

    const uint64_t mcast_base = IS_SENDER
        ? (noc_index == 0 ? get_noc_multicast_addr(sx, sy, rx1, ry1, 0)
                          : get_noc_multicast_addr(rx1, ry1, sx, sy, 0))
        : 0;
    const uint64_t sready_noc = IS_SENDER ? 0 : get_noc_addr(sx, sy, get_semaphore(2));

    if constexpr (IS_SENDER) {
        *sem_valid = 1;
    }

    for (uint32_t mc = 0; mc < M_CHUNKS; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in1, blk_tiles);
            if constexpr (IS_SENDER) {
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
                noc_semaphore_wait(sem_ready, nd);
                noc_semaphore_set(sem_ready, 0);
                noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, nd, true);
                noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, nd, false);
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
