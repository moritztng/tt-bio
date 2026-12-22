// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x12 (96-core) W_o vertical multicast + L1 output writer for apb_single_gres_384.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);     // 16
    constexpr uint32_t NT = get_compile_time_arg_val(1);     // 12
    constexpr uint32_t W_BAND = get_compile_time_arg_val(2); // 11 or 12
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(3+0),  get_compile_time_arg_val(3+1),  get_compile_time_arg_val(3+2),
        get_compile_time_arg_val(3+3),  get_compile_time_arg_val(3+4),  get_compile_time_arg_val(3+5),
        get_compile_time_arg_val(3+6),  get_compile_time_arg_val(3+7),  get_compile_time_arg_val(3+8),
        get_compile_time_arg_val(3+9),  get_compile_time_arg_val(3+10), get_compile_time_arg_val(3+11),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(15+0), get_compile_time_arg_val(15+1), get_compile_time_arg_val(15+2),
        get_compile_time_arg_val(15+3), get_compile_time_arg_val(15+4), get_compile_time_arg_val(15+5),
        get_compile_time_arg_val(15+6), get_compile_time_arg_val(15+7), get_compile_time_arg_val(15+8),
    };
    constexpr auto w_args = TensorAccessorArgs<24>();
    constexpr auto out_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const bool is_sender = (r_idx == 0);

    const auto w_acc = TensorAccessor(w_args, w_addr);
    const auto out_acc = TensorAccessor(out_args, out_addr);

    constexpr uint32_t cb_w   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_6;
    const uint32_t tb_w = get_tile_size(cb_w);
    const uint32_t tb_o = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);

    const uint64_t mc = is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
            : get_noc_multicast_addr(phys_x[1], phys_y[8], phys_x[7], phys_y[8], 0))
        : 0;
    const uint64_t sr = !is_sender
        ? ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
            : get_noc_addr(phys_x[0], phys_y[8], get_semaphore(2)))
        : 0;
    if (is_sender) *w_valid = 1;

    cb_reserve_back(cb_w, KT);
    if (is_sender) {
        uint32_t ptr = get_write_ptr(cb_w);
        uint32_t p = ptr;
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read_page(k * NT + c_idx, w_acc, p);
            p += tb_w;
        }
        noc_async_read_barrier();
        noc_semaphore_wait(w_ready, 7);
        noc_semaphore_set(w_ready, 0);
        noc_async_write_multicast(ptr, mc | ptr, KT * tb_w, 7, true);
        noc_semaphore_set_multicast(w_valid_addr, mc | w_valid_addr, 7, false);
    } else {
        noc_semaphore_set(w_valid, 0);
        noc_semaphore_inc(sr, 1);
        noc_semaphore_wait(w_valid, 1);
    }
    cb_push_back(cb_w, KT);

    cb_wait_front(cb_out, 2);
    const uint32_t ro = get_read_ptr(cb_out);
    noc_async_write_page(row0 * NT + c_idx, out_acc, ro);
    noc_async_write_page(row1 * NT + c_idx, out_acc, ro + tb_o);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 2);
}
