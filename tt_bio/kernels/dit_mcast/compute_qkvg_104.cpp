// TRISC: Zero-RTA fused qkv+gate_proj (kb_acc=24, dual-CB weights, bias via cb_ones@cb_bias_b8 in fp32 DST).
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/compute_kernel_api.h"
#ifdef QKVG_SIG_GATE
#ifdef QKVG_SIG_POLY
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#else
#include "../dit_ew_f32/dit_ew_sfpu.hpp"
#endif
#endif

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);     // 24
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1); // 8
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2); // 3
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3);   // 96
    constexpr uint32_t n_start = get_compile_time_arg_val(4);
    constexpr uint32_t n_sub = get_compile_time_arg_val(5);
    constexpr uint32_t n_q = get_compile_time_arg_val(6);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_bias = tt::CBIndex::c_2;
    constexpr uint32_t cb_w1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    constexpr uint32_t cb_ones = tt::CBIndex::c_5;

    mm_block_init(cb_a, cb_w0, cb_out, false, 2, 2, KB_IN0);
#ifdef QKVG_SIG_GATE
#ifdef QKVG_SIG_POLY
    sigmoid_poly_init<2>();
#else
    MATH((ckernel::sfpu::_dit_ew_sfpu_init_()));
#endif
#endif
    if constexpr (n_q > 0) {
        cb_wait_front(cb_ones, 2);
    }

#ifndef QKVG_M_CHUNKS
#define QKVG_M_CHUNKS 1
#endif
#ifndef QKVG_M_BLK
#define QKVG_M_BLK QKVG_M_CHUNKS
#endif
#define QKVG_M_PANELS (QKVG_M_CHUNKS / QKVG_M_BLK)
    for (uint32_t mp = 0; mp < QKVG_M_PANELS; ++mp) {
        for (uint32_t ns = 0; ns < n_sub; ++ns) {
            const uint32_t nt0 = n_start + ns * 2;
            const bool is_g = (nt0 >= NT_Q);

            for (uint32_t ml = 0; ml < QKVG_M_BLK; ++ml) {
                const uint32_t a_mc = ml * 48;
                tile_regs_acquire();
                if (ns == 0 && ml == 0) {
                    cb_wait_front(cb_a, 16);
                    cb_wait_front(cb_w0, 24);
                    for (uint32_t kl = 0; kl < 8; ++kl)
                        matmul_block(cb_a, cb_w0, kl, kl * 2, 0, false, 2, 2, KB_IN0);
                    cb_wait_front(cb_a, 32);
                    for (uint32_t kl = 0; kl < 4; ++kl)
                        matmul_block(cb_a, cb_w0, 16 + kl, (8 + kl) * 2, 0, false, 2, 2, KB_IN0);
                    cb_wait_front(cb_w1, 24);
                    for (uint32_t kl = 0; kl < 4; ++kl)
                        matmul_block(cb_a, cb_w1, 20 + kl, kl * 2, 0, false, 2, 2, KB_IN0);
                    cb_wait_front(cb_a, 48);
                    for (uint32_t kl = 0; kl < 8; ++kl)
                        matmul_block(cb_a, cb_w1, 32 + kl, (4 + kl) * 2, 0, false, 2, 2, KB_IN0);
                } else {
                    if (ns == 0) {
                        cb_wait_front(cb_a, (ml + 1) * 48);
                    } else if (ml == 0) {
                        cb_wait_front(cb_w0, 24);
                    }
                    for (uint32_t kg = 0; kg < 12; ++kg)
                        matmul_block(cb_a, cb_w0, a_mc + (kg / 8) * 16 + (kg % 8), kg * 2, 0, false, 2, 2, KB_IN0);
                    if (ns > 0 && ml == 0) {
                        cb_wait_front(cb_w1, 24);
                    }
                    for (uint32_t kg = 0; kg < 12; ++kg)
                        matmul_block(cb_a, cb_w1, a_mc + ((12 + kg) / 8) * 16 + ((12 + kg) % 8), kg * 2, 0, false, 2, 2, KB_IN0);
                }

                if (!is_g) {
                    if (mp == 0 && ns == 0 && ml == 0) cb_wait_front(cb_bias, n_q);
                    matmul_block(cb_ones, cb_bias, 0, ns * 2, 0, false, 2, 2, 1);
                }
#ifdef QKVG_SIG_GATE
                else {
#ifdef QKVG_SIG_POLY
                    sigmoid_poly_init<2>();
                    for (uint32_t d = 0; d < 4; ++d) sigmoid_poly_tile_noinit<2>(d);
#else
                    for (uint32_t d = 0; d < 4; ++d) dit_ew_f32_tile<0, 0, 2>(d);
#endif
                }
#endif

                tile_regs_commit();
                cb_reserve_back(cb_out, 4);
                tile_regs_wait();
                pack_tile_block(0, cb_out, 4);
                tile_regs_release();
                cb_push_back(cb_out, 4);
            }
            cb_pop_front(cb_w0, 24);
            cb_pop_front(cb_w1, 24);
        }
        cb_pop_front(cb_a, 48 * QKVG_M_BLK);
    }

    if constexpr (n_q > 0) {
        cb_pop_front(cb_ones, 2);
        cb_pop_front(cb_bias, n_q);
    }
    (void)KT; (void)NB_IN0;
}
