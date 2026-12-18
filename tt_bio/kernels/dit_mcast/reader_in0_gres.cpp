// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): 1D hardware multicast for in0 (10-12 readers total instead of 96!),
// plus per-core gate & resid reads for the fused gated-residual epilogue.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t G_STRIDE = get_compile_time_arg_val(4);
    constexpr uint32_t PM_CHUNK = get_compile_time_arg_val(5);
    constexpr uint32_t IS_IN0_SENDER = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t g_col_off = get_common_arg_val<uint32_t>(3);

    const uint32_t m_start = get_arg_val<uint32_t>(0);
    const uint32_t pm = get_arg_val<uint32_t>(1);
    const uint32_t n_col = get_arg_val<uint32_t>(2);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(3);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(4);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(5);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(6);
    const uint32_t num_dests = get_arg_val<uint32_t>(7);

    const auto x = TensorAccessor(x_args, x_addr);
    const auto g = TensorAccessor(g_args, g_addr);
    const auto r = TensorAccessor(r_args, r_addr);

    constexpr uint32_t cb_in0 = tt::CBIndex::c_0;
    constexpr uint32_t cb_gate = tt::CBIndex::c_2;
    constexpr uint32_t cb_resid = tt::CBIndex::c_3;

    const uint32_t tb_x = get_tile_size(cb_in0);
    const uint32_t tb_g = get_tile_size(cb_gate);
    const uint32_t tb_r = get_tile_size(cb_resid);

    // Semaphores 2 (in0 ready) & 3 (in0 valid) -- separate from in1 sems 0 & 1
    volatile tt_l1_ptr uint32_t* ready_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* valid_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    const uint32_t valid_sem_addr = get_semaphore(3);

    const uint64_t mcast_base = IS_IN0_SENDER
        ? (noc_index == 0 ? get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, 0)
                          : get_noc_multicast_addr(mc_x1, mc_y1, mc_x0, mc_y0, 0))
        : 0;
    const uint64_t sender_ready_addr = IS_IN0_SENDER ? 0 : get_noc_addr(mc_x0, mc_y0, get_semaphore(2));

    if constexpr (IS_IN0_SENDER) {
        *valid_sem = 1;
    }

    for (uint32_t mo = 0; mo < pm; mo += PM_CHUNK) {
        const uint32_t ch = (pm - mo) < PM_CHUNK ? (pm - mo) : PM_CHUNK;
        const uint32_t blk_tiles = ch * KB;
        const uint32_t blk_bytes = blk_tiles * tb_x;

        for (uint32_t b = 0; b < NB; ++b) {
            cb_reserve_back(cb_in0, blk_tiles);
            if constexpr (IS_IN0_SENDER) {
                const uint32_t base = get_write_ptr(cb_in0);
                const uint32_t k0 = b * KB;
                uint32_t dst = base;
                for (uint32_t m = 0; m < ch; ++m) {
                    const uint32_t row_base = (m_start + mo + m) * KT + k0;
                    for (uint32_t k = 0; k < KB; ++k, dst += tb_x) {
                        noc_async_read_page(row_base + k, x, dst);
                    }
                }
                noc_async_read_barrier();
                if (num_dests > 0) {
                    noc_semaphore_wait(ready_sem, num_dests);
                    noc_semaphore_set(ready_sem, 0);
                    noc_async_write_multicast(base, mcast_base | base, blk_bytes, num_dests);
                    noc_semaphore_set_multicast(valid_sem_addr, mcast_base | valid_sem_addr, num_dests);
                    noc_async_writes_flushed();
                }
            } else {
                noc_semaphore_set(valid_sem, 0);
                noc_semaphore_inc(sender_ready_addr, 1);
                noc_semaphore_wait(valid_sem, 1);
            }
            cb_push_back(cb_in0, blk_tiles);
        }

        // Read gate & resid (4 tiles each per core)
        cb_reserve_back(cb_gate, ch);
        uint32_t gw = get_write_ptr(cb_gate);
        for (uint32_t m = 0; m < ch; ++m, gw += tb_g) {
            noc_async_read_page((m_start + mo + m) * G_STRIDE + g_col_off + n_col, g, gw);
        }
        cb_reserve_back(cb_resid, ch);
        uint32_t rw = get_write_ptr(cb_resid);
        for (uint32_t m = 0; m < ch; ++m, rw += tb_r) {
            noc_async_read_page((m_start + mo + m) * NT + n_col, r, rw);
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, ch);
        cb_push_back(cb_resid, ch);
    }
    if constexpr (IS_IN0_SENDER) {
        noc_async_write_barrier();
    }
}
