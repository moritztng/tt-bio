// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x12 (96-core) weight multicast + L1 output writer for apb_single_qkvg_384.
// c_idx == 0..3 read W_g (48 tiles: k=0..11 x 4 N-tiles); c_idx == 4..11 read W_qkv (72 tiles: k=0..11 x 6 N-tiles).
// 2 senders per col: r_idx == 0 reads k=0..5, r_idx == 7 reads k=6..11, both mcast vertically down x = c_idx.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);     // 12
    constexpr uint32_t NT_Q = get_compile_time_arg_val(1);   // 48
    constexpr uint32_t NT_G = get_compile_time_arg_val(2);   // 16
    constexpr uint32_t W_BAND = get_compile_time_arg_val(3); // 11 or 12
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(4+0),  get_compile_time_arg_val(4+1),  get_compile_time_arg_val(4+2),
        get_compile_time_arg_val(4+3),  get_compile_time_arg_val(4+4),  get_compile_time_arg_val(4+5),
        get_compile_time_arg_val(4+6),  get_compile_time_arg_val(4+7),  get_compile_time_arg_val(4+8),
        get_compile_time_arg_val(4+9),  get_compile_time_arg_val(4+10), get_compile_time_arg_val(4+11),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(16+0), get_compile_time_arg_val(16+1), get_compile_time_arg_val(16+2),
        get_compile_time_arg_val(16+3), get_compile_time_arg_val(16+4), get_compile_time_arg_val(16+5),
        get_compile_time_arg_val(16+6), get_compile_time_arg_val(16+7), get_compile_time_arg_val(16+8),
    };
    constexpr auto wq_args = TensorAccessorArgs<25>();
    constexpr auto wg_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto oq_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto og_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t wq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t og_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const bool is_q = (c_idx >= 4);
    const uint32_t n_sub = is_q ? 3 : 2;
    const uint32_t w_stride = is_q ? NT_Q : NT_G;
    const uint32_t n_start = is_q ? (c_idx - 4) * 6 : c_idx * 4;
    const bool is_s0 = (r_idx == 0);
    const bool is_s1 = (r_idx == 7);

    const auto wq_acc = TensorAccessor(wq_args, wq_addr);
    const auto wg_acc = TensorAccessor(wg_args, wg_addr);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr);
    const auto og_acc = TensorAccessor(og_args, og_addr);

    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    const uint32_t tb_w = get_tile_size(cb_w0);
    const uint32_t tb_o = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w0_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w0_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* w1_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
    volatile tt_l1_ptr uint32_t* w1_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8));
    const uint32_t w0_valid_addr = get_semaphore(3);
    const uint32_t w1_valid_addr = get_semaphore(8);

    const uint64_t mc0 = is_s0
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0)
            : get_noc_multicast_addr(phys_x[1], phys_y[8], phys_x[7], phys_y[8], 0))
        : 0;
    const uint64_t sr0 = !is_s0
        ? ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2))
            : get_noc_addr(phys_x[0], phys_y[8], get_semaphore(2)))
        : 0;
    const uint64_t mc1 = is_s1
        ? ((c_idx < W_BAND)
            ? get_noc_multicast_addr(phys_x[c_idx], phys_y[0], phys_x[c_idx], phys_y[6], 0)
            : get_noc_multicast_addr(phys_x[0], phys_y[8], phys_x[6], phys_y[8], 0))
        : 0;
    const uint64_t sr1 = !is_s1
        ? ((c_idx < W_BAND)
            ? get_noc_addr(phys_x[c_idx], phys_y[7], get_semaphore(7))
            : get_noc_addr(phys_x[7], phys_y[8], get_semaphore(7)))
        : 0;

    if (is_s0) *w0_valid = 1;
    if (is_s1) *w1_valid = 1;

    // Layout inside cb_w0/cb_w1: for each ns in 0..n_sub-1, 6 k-rows x 2 n-cols = 12 tiles
    auto read_half = [&](uint32_t base_ptr, uint32_t k0) {
        uint32_t p = base_ptr;
        for (uint32_t ns = 0; ns < n_sub; ++ns) {
            uint32_t col = n_start + ns * 2;
            uint32_t tid = k0 * w_stride + col;
            for (uint32_t k = 0; k < 6; ++k) {
                if (is_q) {
                    noc_async_read_page(tid,     wq_acc, p);
                    noc_async_read_page(tid + 1, wq_acc, p + tb_w);
                } else {
                    noc_async_read_page(tid,     wg_acc, p);
                    noc_async_read_page(tid + 1, wg_acc, p + tb_w);
                }
                p += 2 * tb_w;
                tid += w_stride;
            }
        }
    };

    const uint32_t half_tiles = n_sub * 12;
    const uint32_t half_bytes = half_tiles * tb_w;
    cb_reserve_back(cb_w0, half_tiles);
    cb_reserve_back(cb_w1, half_tiles);
    if (is_s0) read_half(get_write_ptr(cb_w0), 0);
    else { noc_semaphore_set(w0_valid, 0); noc_semaphore_inc(sr0, 1); }
    if (is_s1) read_half(get_write_ptr(cb_w1), 6);
    else { noc_semaphore_set(w1_valid, 0); noc_semaphore_inc(sr1, 1); }

    if (is_s0) {
        noc_async_read_barrier();
        const uint32_t ptr = get_write_ptr(cb_w0);
        noc_semaphore_wait(w0_ready, 7);
        noc_semaphore_set(w0_ready, 0);
        noc_async_write_multicast(ptr, mc0 | ptr, half_bytes, 7, true);
        noc_semaphore_set_multicast(w0_valid_addr, mc0 | w0_valid_addr, 7, false);
        cb_push_back(cb_w0, half_tiles);
        noc_semaphore_wait(w1_valid, 1);
        cb_push_back(cb_w1, half_tiles);
    } else if (is_s1) {
        noc_async_read_barrier();
        const uint32_t ptr = get_write_ptr(cb_w1);
        noc_semaphore_wait(w1_ready, 7);
        noc_semaphore_set(w1_ready, 0);
        noc_async_write_multicast(ptr, mc1 | ptr, half_bytes, 7, true);
        noc_semaphore_set_multicast(w1_valid_addr, mc1 | w1_valid_addr, 7, false);
        noc_semaphore_wait(w0_valid, 1);
        cb_push_back(cb_w0, half_tiles);
        cb_push_back(cb_w1, half_tiles);
    } else {
        noc_semaphore_wait(w0_valid, 1);
        cb_push_back(cb_w0, half_tiles);
        noc_semaphore_wait(w1_valid, 1);
        cb_push_back(cb_w1, half_tiles);
    }

    for (uint32_t ns = 0; ns < n_sub; ++ns) {
        cb_wait_front(cb_out, 4);
        const uint32_t ro = get_read_ptr(cb_out);
        const uint32_t oc = n_start + ns * 2;
        if (is_q) {
            noc_async_write_page(row0 * NT_Q + oc,     oq_acc, ro);
            noc_async_write_page(row0 * NT_Q + oc + 1, oq_acc, ro + tb_o);
            noc_async_write_page(row1 * NT_Q + oc,     oq_acc, ro + 2 * tb_o);
            noc_async_write_page(row1 * NT_Q + oc + 1, oq_acc, ro + 3 * tb_o);
        } else {
            noc_async_write_page(row0 * NT_G + oc,     og_acc, ro);
            noc_async_write_page(row0 * NT_G + oc + 1, og_acc, ro + tb_o);
            noc_async_write_page(row1 * NT_G + oc,     og_acc, ro + 2 * tb_o);
            noc_async_write_page(row1 * NT_G + oc + 1, og_acc, ro + 3 * tb_o);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 4);
    }
    noc_async_write_barrier();
    (void)KT;
}
