// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 10x12 (120-core) L1-resident weight multicast + 2x2 output writer.
// Loads each column's 2*KT weight tiles ONCE into cb_in1 and reuses across all my_pairs row chunks.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t TOTAL_PAIRS = get_compile_time_arg_val(2);
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(3),  get_compile_time_arg_val(4),  get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),  get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13), get_compile_time_arg_val(14),
    };
    constexpr uint32_t phys_y[10] = {
        get_compile_time_arg_val(15), get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21), get_compile_time_arg_val(22), get_compile_time_arg_val(23),
        get_compile_time_arg_val(24),
    };
    constexpr auto w_args = TensorAccessorArgs<25>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 12; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 10; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

    constexpr uint32_t base_p = TOTAL_PAIRS / 10;
    constexpr uint32_t rem_p = TOTAL_PAIRS % 10;
    const uint32_t my_pairs = base_p + (r_idx < rem_p ? 1u : 0u);
    const uint32_t pair_start = r_idx * base_p + (r_idx < rem_p ? r_idx : rem_p);
    const uint32_t m_start = pair_start * 2;
    const uint32_t n_start = c_idx * 2;
    const bool is_sender = (r_idx == 0);

    const auto w = TensorAccessor(w_args, w_addr);
    const auto out = TensorAccessor(o_args, o_addr);

    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;

    const uint32_t tb_w = get_tile_size(cb_in1);
    const uint32_t tb_o = get_tile_size(cb_out);
    constexpr uint32_t w_tiles = 2 * KT;
    const uint32_t w_bytes = w_tiles * tb_w;

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t valid_addr = get_semaphore(3);

    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[9], 0) : 0;
    const uint64_t sready_noc = is_sender
        ? 0 : get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2));

    if (is_sender) *sem_valid = 1;

    cb_reserve_back(cb_in1, w_tiles);
    if (is_sender) {
        const uint32_t ptr = get_write_ptr(cb_in1);
        uint32_t p = ptr;
        uint32_t tile_id = n_start;
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read_page(tile_id,     w, p);
            noc_async_read_page(tile_id + 1, w, p + tb_w);
            p += 2 * tb_w;
            tile_id += NT;
        }
        noc_async_read_barrier();
        noc_semaphore_wait(sem_ready, 9);
        noc_semaphore_set(sem_ready, 0);
        noc_async_write_multicast(ptr, mcast_base | ptr, w_bytes, 9, true);
        noc_semaphore_set_multicast(valid_addr, mcast_base | valid_addr, 9, false);
    } else {
        noc_semaphore_set(sem_valid, 0);
        noc_semaphore_inc(sready_noc, 1);
        noc_semaphore_wait(sem_valid, 1);
    }
    cb_push_back(cb_in1, w_tiles);

    for (uint32_t mc = 0; mc < my_pairs; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;
        cb_wait_front(cb_out, 4);
        uint32_t ro = get_read_ptr(cb_out);
        noc_async_write_page(row0 * NT + n_start,     out, ro);
        noc_async_write_page(row0 * NT + n_start + 1, out, ro + tb_o);
        noc_async_write_page(row1 * NT + n_start,     out, ro + 2 * tb_o);
        noc_async_write_page(row1 * NT + n_start + 1, out, ro + 3 * tb_o);
        noc_async_write_barrier();
        cb_pop_front(cb_out, 4);
    }
    if (is_sender) noc_async_write_barrier();
}
