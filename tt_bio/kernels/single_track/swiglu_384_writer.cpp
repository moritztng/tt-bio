// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x12 (96-core) W12 (2-sender vertical mcast) + W3 + output writer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT1 = get_compile_time_arg_val(0);     // 12
    constexpr uint32_t NT1_TOT = get_compile_time_arg_val(1); // 96 (12 * 8)
    constexpr uint32_t HT = get_compile_time_arg_val(2);      // 48
    constexpr uint32_t NT2 = get_compile_time_arg_val(3);     // 12
    constexpr uint32_t W_BAND = get_compile_time_arg_val(4);  // 11 or 12
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(5+0),  get_compile_time_arg_val(5+1),  get_compile_time_arg_val(5+2),
        get_compile_time_arg_val(5+3),  get_compile_time_arg_val(5+4),  get_compile_time_arg_val(5+5),
        get_compile_time_arg_val(5+6),  get_compile_time_arg_val(5+7),  get_compile_time_arg_val(5+8),
        get_compile_time_arg_val(5+9),  get_compile_time_arg_val(5+10), get_compile_time_arg_val(5+11),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(17+0), get_compile_time_arg_val(17+1), get_compile_time_arg_val(17+2),
        get_compile_time_arg_val(17+3), get_compile_time_arg_val(17+4), get_compile_time_arg_val(17+5),
        get_compile_time_arg_val(17+6), get_compile_time_arg_val(17+7), get_compile_time_arg_val(17+8),
    };
    constexpr auto w1_args = TensorAccessorArgs<26>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto o_args  = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

    const uint32_t w1_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w2_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr  = get_common_arg_val<uint32_t>(2);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const bool is_s0 = (r_idx == 0);
    const bool is_s1 = (r_idx == 7);

    const auto w1_acc = TensorAccessor(w1_args, w1_addr);
    const auto w2_acc = TensorAccessor(w2_args, w2_addr);
    const auto o_acc  = TensorAccessor(o_args,  o_addr);

    constexpr uint32_t cb_w1  = tt::CBIndex::c_1; // 96t: sc0(fc1 24t, fc2 24t), sc1(fc1 24t, fc2 24t)
    constexpr uint32_t cb_w2  = tt::CBIndex::c_5; // 48t: fc3[:, c_idx]
    constexpr uint32_t cb_out = tt::CBIndex::c_7; // 2t

    const uint32_t tb_w1 = get_tile_size(cb_w1);
    const uint32_t tb_w2 = get_tile_size(cb_w2);
    const uint32_t tb_o  = get_tile_size(cb_out);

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

    // ---- Stage 1: W12 (4 blocks of 24t: sc0.fc1, sc0.fc2, sc1.fc1, sc1.fc2) ----
    // r0 sends sc0 (48t), r7 sends sc1 (48t) into cb_w1 (96t contiguous) in parallel!
    cb_reserve_back(cb_w1, 96);
    const uint32_t w1_base = get_write_ptr(cb_w1);
    const uint32_t w1_sc_bytes = 48 * tb_w1;
    auto read_sc = [&](uint32_t dst, uint32_t sc) {
        uint32_t p = dst;
        for (uint32_t prod = 0; prod < 2; ++prod) {
            uint32_t tid = c_idx * 8 + sc * 4 + prod * 2;
            for (uint32_t k = 0; k < KT1; ++k) {
                noc_async_read_page(tid,     w1_acc, p);
                noc_async_read_page(tid + 1, w1_acc, p + tb_w1);
                p += 2 * tb_w1;
                tid += NT1_TOT;
            }
        }
    };
    if (is_s0) read_sc(w1_base, 0);
    else { noc_semaphore_set(w0_valid, 0); noc_semaphore_inc(sr0, 1); }
    if (is_s1) read_sc(w1_base + w1_sc_bytes, 1);
    else { noc_semaphore_set(w1_valid, 0); noc_semaphore_inc(sr1, 1); }

    if (is_s0) {
        noc_async_read_barrier();
        noc_semaphore_wait(w0_ready, 7);
        noc_semaphore_set(w0_ready, 0);
        noc_async_write_multicast(w1_base, mc0 | w1_base, w1_sc_bytes, 7, true);
        noc_semaphore_set_multicast(w0_valid_addr, mc0 | w0_valid_addr, 7, false);
        noc_semaphore_wait(w1_valid, 1);
    } else if (is_s1) {
        noc_async_read_barrier();
        noc_semaphore_wait(w1_ready, 7);
        noc_semaphore_set(w1_ready, 0);
        noc_async_write_multicast(w1_base + w1_sc_bytes, mc1 | (w1_base + w1_sc_bytes), w1_sc_bytes, 7, true);
        noc_semaphore_set_multicast(w1_valid_addr, mc1 | w1_valid_addr, 7, false);
        noc_semaphore_wait(w0_valid, 1);
    } else {
        noc_semaphore_wait(w0_valid, 1);
        noc_semaphore_wait(w1_valid, 1);
    }
    cb_push_back(cb_w1, 96);

    // ---- Stage 2: W3 (48t: fc3[:, c_idx]) via 1-sender (r0) multicast ----
    cb_reserve_back(cb_w2, HT);
    const uint32_t w2_base = get_write_ptr(cb_w2);
    const uint32_t w2_bytes = HT * tb_w2;
    if (is_s0) {
        uint32_t p = w2_base;
        uint32_t tid = c_idx;
        for (uint32_t h = 0; h < HT; ++h) {
            noc_async_read_page(tid, w2_acc, p);
            p += tb_w2;
            tid += NT2;
        }
        noc_async_read_barrier();
        noc_semaphore_wait(w0_ready, 7);
        noc_semaphore_set(w0_ready, 0);
        noc_async_write_multicast(w2_base, mc0 | w2_base, w2_bytes, 7, true);
        noc_semaphore_set_multicast(w0_valid_addr, mc0 | w0_valid_addr, 7, false);
    } else {
        noc_semaphore_set(w0_valid, 0);
        noc_semaphore_inc(sr0, 1);
        noc_semaphore_wait(w0_valid, 1);
    }
    cb_push_back(cb_w2, HT);

    cb_wait_front(cb_out, 2);
    const uint32_t ro = get_read_ptr(cb_out);
    noc_async_write_page(row0 * NT2 + c_idx, o_acc, ro);
    noc_async_write_page(row1 * NT2 + c_idx, o_acc, ro + tb_o);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 2);
}
