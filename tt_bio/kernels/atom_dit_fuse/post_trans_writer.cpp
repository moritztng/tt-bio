// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr bool MCAST = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();
    constexpr auto w123_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto wb2a_args = TensorAccessorArgs<w123_args.next_compile_time_args_offset()>();

    // Common args: 0=a_out, 1=w123, 2=wb2a, 3..8=mcast(x0,y0,x1,y1,ncores,s0_xy)
    const auto oout = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    const auto aw123 = TensorAccessor(w123_args, get_common_arg_val<uint32_t>(1));
    const auto awb2a = TensorAccessor(wb2a_args, get_common_arg_val<uint32_t>(2));

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t sid = get_arg_val<uint32_t>(2); // 0..3 for the 4 senders, 255 otherwise

    constexpr uint32_t cb_w123 = tt::CBIndex::c_1; // 96 tiles (3 * 32)
    constexpr uint32_t cb_wb2a = tt::CBIndex::c_2; // 32 tiles
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t TB = 2048;
#ifndef W_TB
#define W_TB 2048
#endif
    constexpr uint32_t WT_B = W_TB;
    constexpr uint32_t CHUNK_T = 32;               // 64 KB per sender
#if defined(TWO_PROD) && TWO_PROD
    constexpr uint32_t W123_T = KT * 4 * KT;       // 64
    constexpr uint32_t W_CHUNKS = 2;
    constexpr uint32_t N_SEND = 3;
#else
    constexpr uint32_t W123_T = KT * 6 * KT;       // 96
    constexpr uint32_t W_CHUNKS = 3;
    constexpr uint32_t N_SEND = 4;
#endif
    constexpr uint32_t WB2A_T = 2 * KT * KT;       // 32

    // 4-sender parallel DRAM read + chained NOC-1 multicast of w123 (192 KB) + wb2a (64 KB),
    // fully overlapped with Compute running o*sigmoid(g) + o_proj + residual + Transition AdaLN.
    cb_reserve_back(cb_w123, W123_T);
    cb_reserve_back(cb_wb2a, WB2A_T);
    const uint32_t p_w123 = get_write_ptr(cb_w123);
    const uint32_t p_wb2a = get_write_ptr(cb_wb2a);

    if constexpr (MCAST) {
        const uint32_t x0 = get_common_arg_val<uint32_t>(3), y0 = get_common_arg_val<uint32_t>(4);
        const uint32_t x1 = get_common_arg_val<uint32_t>(5), y1 = get_common_arg_val<uint32_t>(6);
        const uint32_t ncores = get_common_arg_val<uint32_t>(7);
        const uint32_t s0_xy = get_common_arg_val<uint32_t>(8);
        const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                          : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
        volatile tt_l1_ptr uint32_t* v0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
        volatile tt_l1_ptr uint32_t* v1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        volatile tt_l1_ptr uint32_t* v2 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        volatile tt_l1_ptr uint32_t* v3 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));

        if (sid != 0) {
            noc_semaphore_inc(get_noc_addr(s0_xy >> 16, s0_xy & 0xffff, get_semaphore(2)), 1);
        }

        if (sid < N_SEND) {
            const uint32_t dst_addr = (sid < W_CHUNKS) ? (p_w123 + sid * CHUNK_T * WT_B) : p_wb2a;
            if (sid < W_CHUNKS) {
                const uint32_t t0 = sid * CHUNK_T;
                for (uint32_t t = 0; t < CHUNK_T; ++t) noc_async_read_page(t0 + t, aw123, dst_addr + t * WT_B);
            } else {
                for (uint32_t t = 0; t < WB2A_T; ++t) noc_async_read_page(t, awb2a, dst_addr + t * WT_B);
            }
            noc_async_read_barrier();

            if (sid == 0) {
                noc_semaphore_wait(ready, ncores - 1);
                noc_semaphore_set(ready, 0);
            } else {
                noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2 + sid)), 1);
            }

            const uint32_t bytes = ((sid < W_CHUNKS) ? CHUNK_T : WB2A_T) * WT_B;
            noc_async_write_multicast(dst_addr, m | dst_addr, bytes, ncores - 1, true);
            const uint32_t my_sem = get_semaphore(3 + sid);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_sem) = 1;
            noc_semaphore_set_multicast(my_sem, m | my_sem, ncores - 1);
            noc_async_write_barrier();
        }

        noc_semaphore_wait(v0, 1);
        noc_semaphore_wait(v1, 1);
        noc_semaphore_wait(v2, 1);
        if constexpr (N_SEND == 4) {
            noc_semaphore_wait(v3, 1);
            noc_semaphore_set(v3, 0);
        }
        noc_semaphore_set(v0, 0);
        noc_semaphore_set(v1, 0);
        noc_semaphore_set(v2, 0);
    } else {
        for (uint32_t t = 0; t < W123_T; ++t) noc_async_read_page(t, aw123, p_w123 + t * WT_B);
        for (uint32_t t = 0; t < WB2A_T; ++t) noc_async_read_page(t, awb2a, p_wb2a + t * WT_B);
        noc_async_read_barrier();
    }
    cb_push_back(cb_w123, W123_T);
    cb_push_back(cb_wb2a, WB2A_T);

    for (uint32_t r = r0; r < r0 + nr; ++r) {
        cb_wait_front(cb_out, KT);
        uint32_t p = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < KT; ++c, p += TB) {
            noc_async_write_page(r * KT + c, oout, p);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    }
    noc_async_write_barrier();
}
