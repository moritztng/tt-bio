// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x8 (64-core) Wormhole/Blackhole fused qkv+gate_proj
// in0 reader (pure rectangular 8x8 NOC_1 descending multicast) + qkv bias reader.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);      // 24
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1);  // 8
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2);  // 3
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3);    // 96
    constexpr uint32_t phys_x[8] = {
        get_compile_time_arg_val(4),  get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),  get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),  get_compile_time_arg_val(9),
        get_compile_time_arg_val(10), get_compile_time_arg_val(11),
    };
    constexpr uint32_t phys_y[8] = {
        get_compile_time_arg_val(12), get_compile_time_arg_val(13),
        get_compile_time_arg_val(14), get_compile_time_arg_val(15),
        get_compile_time_arg_val(16), get_compile_time_arg_val(17),
        get_compile_time_arg_val(18), get_compile_time_arg_val(19),
    };
    constexpr auto a_args = TensorAccessorArgs<20>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);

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
    const uint32_t row0_base = ly * 2;
    const uint32_t n_start = lx * N_STRIDE;
    const uint32_t n_q = (n_start < NT_Q) ? N_STRIDE : 0;

    const auto a_acc = TensorAccessor(a_args, a_addr);
    const auto b_acc = TensorAccessor(b_args, b_addr);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_ones = tt::CBIndex::c_5;
    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t tb_b = get_tile_size(cb_bias);

    const bool is_sender = (lx == 7);
    constexpr uint32_t ND = 7;
    const uint32_t ry = phys_y[ly];
    // WH/BH NOC_1 multicast: start >= end (descending x).
    const uint64_t mcast_base = is_sender
        ? get_noc_multicast_addr(phys_x[6], ry, phys_x[0], ry, 0)
        : 0;
    const uint64_t sready_noc = is_sender
        ? 0
        : get_noc_addr(phys_x[7], ry, get_semaphore(0));

    volatile tt_l1_ptr uint32_t* sem_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t valid_addr = get_semaphore(1);
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;

    constexpr uint32_t blk_tiles = 2 * KB_IN0;
    const uint32_t blk_bytes = blk_tiles * tb_a;

    if (n_q > 0) {
        cb_reserve_back(cb_bias, n_q);
        uint32_t bp = get_write_ptr(cb_bias);
        for (uint32_t j = 0; j < n_q; ++j) {
            noc_async_read_page(n_start + j, b_acc, bp);
            bp += tb_b;
        }
        cb_reserve_back(cb_ones, 2);
        volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 1024; ++i) op[i] = 0;
        for (uint32_t t = 0; t < 2; ++t) {
            uint32_t b32 = t * 512;
            for (uint32_t r = 0; r < 16; ++r) {
                op[b32 + r * 8] = 0x00003f80u;
                op[b32 + 256 + r * 8] = 0x00003f80u;
            }
        }
        cb_push_back(cb_ones, 2);
    }

    for (uint32_t mp = 0; mp < QKVG_M_PANELS; ++mp) {
        const uint32_t mc_base = mp * QKVG_M_BLK;
        for (uint32_t ml = 0; ml < QKVG_M_BLK; ++ml) {
            const uint32_t row0 = (mc_base + ml) * 16 + row0_base;
            const uint32_t row1 = row0 + 1;
            for (uint32_t b = 0; b < NB_IN0; ++b) {
                cb_reserve_back(cb_a, blk_tiles);
                if (is_sender) {
                    const uint32_t k0 = b * KB_IN0;
                    const uint32_t ptr = get_write_ptr(cb_a);
                    uint32_t p0 = ptr, p1 = ptr + KB_IN0 * tb_a;
                    uint32_t base0 = row0 * KT + k0, base1 = row1 * KT + k0;
                    for (uint32_t k = 0; k < KB_IN0; ++k) {
                        noc_async_read_page(base0 + k, a_acc, p0);
                        p0 += tb_a;
                        noc_async_read_page(base1 + k, a_acc, p1);
                        p1 += tb_a;
                    }
                    noc_async_read_barrier();
                    noc_semaphore_wait(sem_ready, ND);
                    noc_semaphore_set(sem_ready, 0);
                    noc_async_write_multicast(ptr, mcast_base | ptr, blk_bytes, ND, true);
                    noc_semaphore_set_multicast(const_one_addr, mcast_base | valid_addr, ND, false);
                } else {
                    noc_semaphore_set(sem_valid, 0);
                    noc_semaphore_inc(sready_noc, 1);
                    noc_semaphore_wait(sem_valid, 1);
                }
                cb_push_back(cb_a, blk_tiles);
            }
            if (mp == 0 && ml == 0 && n_q > 0) {
                noc_async_read_barrier();
                cb_push_back(cb_bias, n_q);
            }
        }
    }

    if (is_sender) {
        noc_async_write_barrier();
    }
}
