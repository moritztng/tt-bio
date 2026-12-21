// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_pre writer (RISCV_1 / NOC_1):
// Reduces 1 fp32 partial sum tile across cpb cores, broadcasts mean tile (all 32 rows cols 0..2),
// then writes compact RM xn/xnm (384 B/page) and TILE rl (2048 B/page directly).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_api_addrgen.h"

static inline void gather_xyz_f32(const uint32_t* src, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = a * 3;
        const uint32_t fi = a * 16;
        dst[o + 0] = src[fi + 0];
        dst[o + 1] = src[fi + 1];
        dst[o + 2] = src[fi + 2];
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = (a + 16) * 3;
        const uint32_t fi = 512 + a * 16;
        dst[o + 0] = src[fi + 0];
        dst[o + 1] = src[fi + 1];
        dst[o + 2] = src[fi + 2];
    }
}

void kernel_main() {
    const uint32_t b_idx    = get_arg_val<uint32_t>(0);
    const uint32_t bi       = get_arg_val<uint32_t>(1);
    const uint32_t tr_first = get_arg_val<uint32_t>(2);
    const uint32_t tr_count = get_arg_val<uint32_t>(3);
    const uint32_t red_x    = get_arg_val<uint32_t>(4);
    const uint32_t red_y    = get_arg_val<uint32_t>(5);
    const uint32_t cpb      = get_arg_val<uint32_t>(6);
    if (tr_count == 0) return;

    constexpr uint32_t NT_A    = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_CPB = get_compile_time_arg_val(1);
    constexpr auto mt_args  = TensorAccessorArgs<2>();
    constexpr auto xn_args  = TensorAccessorArgs<mt_args.next_compile_time_args_offset()>();
    constexpr auto xnm_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto rl_args  = TensorAccessorArgs<xnm_args.next_compile_time_args_offset()>();

    const auto s_mt  = TensorAccessor(mt_args,  get_common_arg_val<uint32_t>(0));
    const auto s_xn  = TensorAccessor(xn_args,  get_common_arg_val<uint32_t>(1));
    const auto s_xnm = TensorAccessor(xnm_args, get_common_arg_val<uint32_t>(2));
    const auto s_rl  = TensorAccessor(rl_args,  get_common_arg_val<uint32_t>(3));

    constexpr uint32_t cb_mean_p = tt::CBIndex::c_8;   // 1 * 4096 B fp32
    constexpr uint32_t cb_mean   = tt::CBIndex::c_9;   // 1 * 4096 B fp32
    constexpr uint32_t cb_xn     = tt::CBIndex::c_11;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_xnm    = tt::CBIndex::c_12;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_rl     = tt::CBIndex::c_13;  // MAX_TR * 2048 B bf16
    constexpr uint32_t cb_comm   = tt::CBIndex::c_14;  // (MAX_CPB + 1) * 32 + 128 + MAX_TR * 768 B

    const uint32_t comm_addr = get_write_ptr(cb_comm);
    const uint32_t mt_addr   = comm_addr + (MAX_CPB + 1) * 32;
    const uint32_t rm_base   = mt_addr + 128;

    if (bi == 0) {
        noc_async_read_page(b_idx, s_mt, mt_addr);
    }

    cb_wait_front(cb_mean_p, 1);
    const float* mp = reinterpret_cast<const float*>(get_read_ptr(cb_mean_p));
    const float sx = mp[0], sy = mp[1], sz = mp[2];
    cb_pop_front(cb_mean_p, 1);

    float mean0, mean1, mean2;
    if (cpb == 1) {
        noc_async_read_barrier();
        const float m_inv = reinterpret_cast<const volatile tt_l1_ptr float*>(mt_addr)[13];
        mean0 = sx * m_inv; mean1 = sy * m_inv; mean2 = sz * m_inv;
    } else {
        const uint32_t sem_red_addr   = get_semaphore(0);
        const uint32_t sem_bcast_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_red   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);
        volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
        float* my_slot = reinterpret_cast<float*>(comm_addr + bi * 32);
        my_slot[0] = sx; my_slot[1] = sy; my_slot[2] = sz;
        if (bi == 0) {
            noc_async_read_barrier();
            const float m_inv = reinterpret_cast<const volatile tt_l1_ptr float*>(mt_addr)[13];
            noc_semaphore_wait(sem_red, cpb - 1);
            noc_semaphore_set(sem_red, 0);
            float ts0 = sx, ts1 = sy, ts2 = sz;
            for (uint32_t k = 1; k < cpb; ++k) {
                const volatile tt_l1_ptr float* p = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + k * 32);
                ts0 += p[0]; ts1 += p[1]; ts2 += p[2];
            }
            mean0 = ts0 * m_inv; mean1 = ts1 * m_inv; mean2 = ts2 * m_inv;
            float* bc = reinterpret_cast<float*>(comm_addr + MAX_CPB * 32);
            bc[0] = mean0; bc[1] = mean1; bc[2] = mean2;
            for (uint32_t k = 1; k < cpb; ++k) {
                const uint32_t wx = get_arg_val<uint32_t>(7 + 2 * k);
                const uint32_t wy = get_arg_val<uint32_t>(7 + 2 * k + 1);
                noc_async_write(reinterpret_cast<uint32_t>(bc),
                                get_noc_addr(wx, wy, comm_addr + MAX_CPB * 32), 16);
            }
            noc_async_write_barrier();
            for (uint32_t k = 1; k < cpb; ++k) {
                const uint32_t wx = get_arg_val<uint32_t>(7 + 2 * k);
                const uint32_t wy = get_arg_val<uint32_t>(7 + 2 * k + 1);
                noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_addr), 1);
            }
        } else {
            noc_async_write(reinterpret_cast<uint32_t>(my_slot),
                            get_noc_addr(red_x, red_y, comm_addr + bi * 32), 16);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_red_addr), 1);
            noc_semaphore_wait(sem_bcast, 1);
            noc_semaphore_set(sem_bcast, 0);
            const volatile tt_l1_ptr float* bc = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + MAX_CPB * 32);
            mean0 = bc[0]; mean1 = bc[1]; mean2 = bc[2];
        }
    }

    cb_reserve_back(cb_mean, 1);
    uint32_t* mtile = reinterpret_cast<uint32_t*>(get_write_ptr(cb_mean));
    uint32_t m0u, m1u, m2u;
    __builtin_memcpy(&m0u, &mean0, 4);
    __builtin_memcpy(&m1u, &mean1, 4);
    __builtin_memcpy(&m2u, &mean2, 4);
    for (uint32_t z = 0; z < 1024; ++z) mtile[z] = 0;
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t f0 = a * 16;
        const uint32_t f2 = 512 + a * 16;
        mtile[f0 + 0] = m0u; mtile[f0 + 1] = m1u; mtile[f0 + 2] = m2u;
        mtile[f2 + 0] = m0u; mtile[f2 + 1] = m1u; mtile[f2 + 2] = m2u;
    }
    cb_push_back(cb_mean, 1);

    const uint32_t base_page = b_idx * NT_A + tr_first;
    for (uint32_t i = 0; i < tr_count; ++i) {
        cb_wait_front(cb_xn, 1);
        cb_wait_front(cb_xnm, 1);
        cb_wait_front(cb_rl, 1);
        const uint32_t pg = base_page + i;
        uint32_t* xn_rm  = reinterpret_cast<uint32_t*>(rm_base + i * 768);
        uint32_t* xnm_rm = reinterpret_cast<uint32_t*>(rm_base + i * 768 + 384);
        gather_xyz_f32(reinterpret_cast<const uint32_t*>(get_read_ptr(cb_xn)), xn_rm);
        gather_xyz_f32(reinterpret_cast<const uint32_t*>(get_read_ptr(cb_xnm)), xnm_rm);
        noc_async_write_page(pg, s_xn,  reinterpret_cast<uint32_t>(xn_rm));
        noc_async_write_page(pg, s_xnm, reinterpret_cast<uint32_t>(xnm_rm));
        noc_async_write_page(pg, s_rl,  get_read_ptr(cb_rl));
        noc_async_write_barrier();
        cb_pop_front(cb_xn, 1);
        cb_pop_front(cb_xnm, 1);
        cb_pop_front(cb_rl, 1);
    }
}
