// SPDX-License-Identifier: Apache-2.0
// RISCV_0 (NOC_0): 1D 4-core hardware multicast for in1 weights (24 DRAM readers in parallel)
// + interleaved L1 output writer.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t PM_CHUNK = get_compile_time_arg_val(4);
    constexpr uint32_t IS_SENDER = get_compile_time_arg_val(5);
    constexpr auto w_args = TensorAccessorArgs<6>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t m_start = get_arg_val<uint32_t>(0);
    const uint32_t pm = get_arg_val<uint32_t>(1);
    const uint32_t n_col = get_arg_val<uint32_t>(2);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(3);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(4);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(5);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(6);
    const uint32_t num_dests = get_arg_val<uint32_t>(7);

    const auto out = TensorAccessor(o_args, o_addr);

    constexpr uint32_t cb_in1 = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;

    const uint32_t tb_w = get_tile_size(cb_in1);
    const uint32_t tb_o = get_tile_size(cb_out);
    const uint32_t blk_bytes = KB * tb_w;

    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t valid_sem_addr = get_semaphore(1);

    const uint64_t mcast_base = IS_SENDER
        ? (noc_index == 0 ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, 0)
                          : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, 0))
        : 0;
    const uint64_t sender_ready_addr = IS_SENDER ? 0 : get_noc_addr(mc_x0, mc_y0, get_semaphore(0));
    const auto w = TensorAccessor(w_args, w_addr);

    if constexpr (IS_SENDER) {
        *valid_sem = 1;
    }

    for (uint32_t mo = 0; mo < pm; mo += PM_CHUNK) {
        const uint32_t ch = (pm - mo) < PM_CHUNK ? (pm - mo) : PM_CHUNK;

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in1, KB);
            if constexpr (IS_SENDER) {
                const uint32_t dst = get_write_ptr(cb_in1);
                const uint32_t k0 = b * KB;
                for (uint32_t k = 0; k < KB; ++k) {
                    noc_async_read_page((k0 + k) * NT + n_col, w, dst + k * tb_w);
                }
                noc_async_read_barrier();
                if (num_dests > 0) {
                    noc_semaphore_wait(ready_sem, num_dests);
                    noc_semaphore_set(ready_sem, 0);
                    noc_async_write_multicast(dst, mcast_base | dst, blk_bytes, num_dests);
                    noc_semaphore_set_multicast(valid_sem_addr, mcast_base | valid_sem_addr, num_dests);
                    noc_async_writes_flushed();
                }
            } else {
                noc_semaphore_set(valid_sem, 0);
                noc_semaphore_inc(sender_ready_addr, 1);
                noc_semaphore_wait(valid_sem, 1);
            }
            cb_push_back(cb_in1, KB);
        }

        cb_wait_front(cb_out, ch);
        uint32_t ro = get_read_ptr(cb_out);
        for (uint32_t m = 0; m < ch; ++m, ro += tb_o) {
            noc_async_write_page((m_start + mo + m) * NT + n_col, out, ro);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, ch);
    }
}
