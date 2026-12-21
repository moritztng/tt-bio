// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x8 (64-core) Wormhole/Blackhole 2-sender K-split writer for fused qkv+gate_proj.
// ly==0 reads/multicasts k=0..11 (cb_w0), ly==7 reads/multicasts k=12..23 (cb_w1). Pure ascending NOC_0 multicast.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);       // 24
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1);   // 8
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2);   // 3
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3);     // 96
    constexpr uint32_t NT_G = get_compile_time_arg_val(4);     // 32
    constexpr uint32_t OVLP_OUT = get_compile_time_arg_val(5);
    constexpr uint32_t phys_x[8] = {
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11),
        get_compile_time_arg_val(12), get_compile_time_arg_val(13),
    };
    constexpr uint32_t phys_y[8] = {
        get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19),
        get_compile_time_arg_val(20), get_compile_time_arg_val(21),
    };
    constexpr auto wq_args = TensorAccessorArgs<22>();
    constexpr auto wg_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto oq_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto og_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t wq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t og_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < 8; ++i) {
        if (phys_x[i] == mx) { lx = i; break; }
    }
    for (uint32_t i = 0; i < 8; ++i) {
        if (phys_y[i] == my) { ly = i; break; }
    }

#ifndef QKVG_M_CHUNKS
#define QKVG_M_CHUNKS 1
#endif
#ifndef QKVG_M_BLK
#define QKVG_M_BLK QKVG_M_CHUNKS
#endif
#define QKVG_M_PANELS (QKVG_M_CHUNKS / QKVG_M_BLK)

    constexpr uint32_t N_STRIDE = 16;
    constexpr uint32_t n_sub = 8;
    const uint32_t row0_base = ly * 2;
    const uint32_t n_start = lx * N_STRIDE;
    const bool is_g = (n_start >= NT_Q);
    const uint32_t w_stride = is_g ? NT_G : NT_Q;
    const uint32_t w_base_col = is_g ? (n_start - NT_Q) : n_start;

    const auto wq_acc = TensorAccessor(wq_args, wq_addr);
    const auto wg_acc = TensorAccessor(wg_args, wg_addr);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr);
    const auto og_acc = TensorAccessor(og_args, og_addr);

    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    const uint32_t tb_w = get_tile_size(cb_w0);
    const uint32_t tb_o = get_tile_size(cb_out);

    const bool is_s0 = (ly == 0);
    const bool is_s1 = (ly == 7);
    const uint32_t cx = phys_x[lx];

    volatile tt_l1_ptr uint32_t* w0_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w0_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* w1_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* w1_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    const uint32_t w0_valid_addr = get_semaphore(3);
    const uint32_t w1_valid_addr = get_semaphore(6);

    // WH/BH NOC_0 multicast: start <= end (ascending y).
    const uint64_t mc0 = is_s0 ? get_noc_multicast_addr(cx, phys_y[1], cx, phys_y[7], 0) : 0;
    const uint64_t sr0 = is_s0 ? 0 : get_noc_addr(cx, phys_y[0], get_semaphore(2));
    const uint64_t mc1 = is_s1 ? get_noc_multicast_addr(cx, phys_y[0], cx, phys_y[6], 0) : 0;
    const uint64_t sr1 = is_s1 ? 0 : get_noc_addr(cx, phys_y[7], get_semaphore(5));

    if (is_s0) *w0_valid = 1;
    if (is_s1) *w1_valid = 1;

    auto read_half = [&](uint32_t ptr, uint32_t k0, uint32_t w_col) {
        uint32_t p = ptr;
        uint32_t tile_id = k0 * w_stride + w_col;
        for (uint32_t k = 0; k < 12; ++k) {
            if (is_g) {
                noc_async_read_page(tile_id, wg_acc, p);
                noc_async_read_page(tile_id + 1, wg_acc, p + tb_w);
            } else {
                noc_async_read_page(tile_id, wq_acc, p);
                noc_async_read_page(tile_id + 1, wq_acc, p + tb_w);
            }
            p += 2 * tb_w;
            tile_id += w_stride;
        }
    };

    const uint32_t half_bytes = 24 * tb_w;
    for (uint32_t mp = 0; mp < QKVG_M_PANELS; ++mp) {
        const uint32_t mc_base = mp * QKVG_M_BLK;
        uint32_t out_ns = 0, out_ml = 0;
        auto drain_one = [&]() {
            const uint32_t oc = w_base_col + out_ns * 2;
            const uint32_t row0 = (mc_base + out_ml) * 16 + row0_base;
            const uint32_t row1 = row0 + 1;
            const uint32_t ro = get_read_ptr(cb_out);
            if (is_g) {
                noc_async_write_page(row0 * w_stride + oc, og_acc, ro);
                noc_async_write_page(row0 * w_stride + oc + 1, og_acc, ro + tb_o);
                noc_async_write_page(row1 * w_stride + oc, og_acc, ro + 2 * tb_o);
                noc_async_write_page(row1 * w_stride + oc + 1, og_acc, ro + 3 * tb_o);
            } else {
                noc_async_write_page(row0 * w_stride + oc, oq_acc, ro);
                noc_async_write_page(row0 * w_stride + oc + 1, oq_acc, ro + tb_o);
                noc_async_write_page(row1 * w_stride + oc, oq_acc, ro + 2 * tb_o);
                noc_async_write_page(row1 * w_stride + oc + 1, oq_acc, ro + 3 * tb_o);
            }
            cb_pop_front(cb_out, 4);
            if (++out_ml == QKVG_M_BLK) {
                out_ml = 0;
                ++out_ns;
            }
        };

        for (uint32_t ns = 0; ns < n_sub; ++ns) {
            const uint32_t w_col = w_base_col + ns * 2;
            cb_reserve_back(cb_w0, 24);
            cb_reserve_back(cb_w1, 24);

            if (is_s0) {
                read_half(get_write_ptr(cb_w0), 0, w_col);
            } else {
                noc_semaphore_set(w0_valid, 0);
                noc_semaphore_inc(sr0, 1);
            }
            if (is_s1) {
                read_half(get_write_ptr(cb_w1), 12, w_col);
            } else {
                noc_semaphore_set(w1_valid, 0);
                noc_semaphore_inc(sr1, 1);
            }

            if (is_s0) {
                noc_async_read_barrier();
                const uint32_t ptr = get_write_ptr(cb_w0);
                noc_semaphore_wait(w0_ready, 7);
                noc_semaphore_set(w0_ready, 0);
                noc_async_write_multicast(ptr, mc0 | ptr, half_bytes, 7, true);
                noc_semaphore_set_multicast(w0_valid_addr, mc0 | w0_valid_addr, 7, false);
                cb_push_back(cb_w0, 24);
                noc_semaphore_wait(w1_valid, 1);
                cb_push_back(cb_w1, 24);
            } else if (is_s1) {
                noc_async_read_barrier();
                const uint32_t ptr = get_write_ptr(cb_w1);
                noc_semaphore_wait(w1_ready, 7);
                noc_semaphore_set(w1_ready, 0);
                noc_async_write_multicast(ptr, mc1 | ptr, half_bytes, 7, true);
                noc_semaphore_set_multicast(w1_valid_addr, mc1 | w1_valid_addr, 7, false);
                noc_semaphore_wait(w0_valid, 1);
                cb_push_back(cb_w0, 24);
                cb_push_back(cb_w1, 24);
            } else {
                noc_semaphore_wait(w0_valid, 1);
                cb_push_back(cb_w0, 24);
                noc_semaphore_wait(w1_valid, 1);
                cb_push_back(cb_w1, 24);
            }

            if constexpr (OVLP_OUT) {
                while (cb_pages_available_at_front(cb_out, 4)) drain_one();
            }
#if QKVG_M_BLK > 1
            if (ns > 0) {
                while (out_ns < ns) {
                    cb_wait_front(cb_out, 4);
                    drain_one();
                }
            }
#endif
        }

        while (out_ns < n_sub) {
            cb_wait_front(cb_out, 4);
            drain_one();
        }
    }
    noc_async_write_barrier();
    (void)KT;
    (void)KB_IN0;
    (void)NB_IN0;
}
