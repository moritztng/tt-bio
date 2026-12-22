// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): Zero-RTA 8x8 (64-core) Wormhole fused AdaLN + qkvg weight streamer & output writer.
// Every col owns 6 QKV 2-tile sub-cols (12 N-tiles) and 2 G 2-tile sub-cols (4 N-tiles) -> N_SUB=8.
// Weights are loaded by r_idx==0 and multicast down the 8-row column (ascending NOC_0).
// When RESIDENT_W=1 (TOTAL_PAIRS > 8), all 8 sub-cols stay resident in cb_w (384t).
// When RESIDENT_W=0 (TOTAL_PAIRS <= 8), cb_w is double-buffered (96t), saving 306 KiB L1.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);   // 24
    constexpr uint32_t KB = get_compile_time_arg_val(1);   // 3
    constexpr uint32_t NB = get_compile_time_arg_val(2);   // 8
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3); // 96
    constexpr uint32_t NT_G = get_compile_time_arg_val(4); // 32
    constexpr uint32_t TOTAL_PAIRS = get_compile_time_arg_val(5);
    constexpr uint32_t RESIDENT_W = get_compile_time_arg_val(6);
    constexpr uint32_t phys_x[8] = {
        get_compile_time_arg_val(7),  get_compile_time_arg_val(8),
        get_compile_time_arg_val(9),  get_compile_time_arg_val(10),
        get_compile_time_arg_val(11), get_compile_time_arg_val(12),
        get_compile_time_arg_val(13), get_compile_time_arg_val(14),
    };
    constexpr uint32_t phys_y[8] = {
        get_compile_time_arg_val(15), get_compile_time_arg_val(16),
        get_compile_time_arg_val(17), get_compile_time_arg_val(18),
        get_compile_time_arg_val(19), get_compile_time_arg_val(20),
        get_compile_time_arg_val(21), get_compile_time_arg_val(22),
    };
    constexpr auto wq_args = TensorAccessorArgs<23>();
    constexpr auto wg_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto oq_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto og_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t wq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t og_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t c_idx = 0, r_idx = 0;
    for (uint32_t i = 0; i < 8; ++i) { if (phys_x[i] == mx) { c_idx = i; break; } }
    for (uint32_t i = 0; i < 8; ++i) { if (phys_y[i] == my) { r_idx = i; break; } }

    constexpr uint32_t base_p = TOTAL_PAIRS / 8;
    constexpr uint32_t rem_p = TOTAL_PAIRS % 8;
    const uint32_t my_pairs = base_p + (r_idx < rem_p ? 1u : 0u);
    const uint32_t pair_start = r_idx * base_p + (r_idx < rem_p ? r_idx : rem_p);
    const uint32_t m_start = pair_start * 2;
    const uint32_t q_start = c_idx * 12;
    const uint32_t g_start = c_idx * 4;
    constexpr uint32_t n_sub = 8u;
    const bool is_sender = (r_idx == 0);

    const auto wq_acc = TensorAccessor(wq_args, wq_addr);
    const auto wg_acc = TensorAccessor(wg_args, wg_addr);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr);
    const auto og_acc = TensorAccessor(og_args, og_addr);

    constexpr uint32_t cb_w   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    const uint32_t tb_w = get_tile_size(cb_w);
    const uint32_t tb_o = get_tile_size(cb_out);

    volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t w_valid_addr = get_semaphore(3);
    // WH/BH NOC_0 multicast: start <= end (ascending y).
    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0) : 0;
    const uint64_t sready_noc = is_sender
        ? 0 : get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2));
    if (is_sender) *w_valid = 1;

    const uint32_t sub_bytes = 48 * tb_w;
    for (uint32_t ns = 0; ns < n_sub; ++ns) {
        cb_reserve_back(cb_w, 48);
        if (is_sender) {
            const uint32_t ptr = get_write_ptr(cb_w);
            const bool is_g = (ns >= 6);
            const auto& acc = is_g ? wg_acc : wq_acc;
            const uint32_t nt = is_g ? NT_G : NT_Q;
            const uint32_t n0 = is_g ? (g_start + (ns - 6) * 2) : (q_start + ns * 2);
            uint32_t p = ptr;
            for (uint32_t k = 0; k < KT; ++k) {
                const uint32_t tid = k * nt + n0;
                noc_async_read_page(tid,     acc, p);
                noc_async_read_page(tid + 1, acc, p + tb_w);
                p += 2 * tb_w;
            }
            noc_async_read_barrier();
            noc_semaphore_wait(w_ready, 7);
            noc_semaphore_set(w_ready, 0);
            noc_async_write_multicast(ptr, mcast_base | ptr, sub_bytes, 7, true);
            noc_semaphore_set_multicast(w_valid_addr, mcast_base | w_valid_addr, 7, false);
        } else {
            noc_semaphore_set(w_valid, 0);
            noc_semaphore_inc(sready_noc, 1);
            noc_semaphore_wait(w_valid, 1);
        }
        cb_push_back(cb_w, 48);
    }

    for (uint32_t mc = 0; mc < my_pairs; ++mc) {
        const uint32_t row0 = m_start + mc * 2;
        const uint32_t row1 = row0 + 1;
        for (uint32_t ns = 0; ns < n_sub; ++ns) {
            cb_wait_front(cb_out, 4);
            const uint32_t op = get_read_ptr(cb_out);
            const bool is_g = (ns >= 6);
            const auto& acc = is_g ? og_acc : oq_acc;
            const uint32_t nt = is_g ? NT_G : NT_Q;
            const uint32_t n0 = is_g ? (g_start + (ns - 6) * 2) : (q_start + ns * 2);
            noc_async_write_page(row0 * nt + n0,     acc, op);
            noc_async_write_page(row0 * nt + n0 + 1, acc, op + tb_o);
            noc_async_write_page(row1 * nt + n0,     acc, op + 2 * tb_o);
            noc_async_write_page(row1 * nt + n0 + 1, acc, op + 3 * tb_o);
            noc_async_write_barrier();
            cb_pop_front(cb_out, 4);
        }
    }
    if (is_sender) {
        noc_async_write_barrier();
    }
    (void)KB; (void)NB; (void)RESIDENT_W;
}
