// SPDX-License-Identifier: Apache-2.0
// Fused fp32 EDM post-step (RISCV_0 / BRISC):
//   x_den = c_skip * x_noisy + c_out * r_up
//   mu    = sum(w_u * x_noisy) * w_inv
//   mu_gt = sum(w_u * x_den)   * w_inv
//   xc    = x_noisy - mu
//   H     = (w_u * (x_den - mu_gt))^T @ xc   -> [B, 16] fp32 RM (H[0..8], mu_gt[9..11])
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

void kernel_main() {
    const uint32_t b_idx = get_arg_val<uint32_t>(0);
    const uint32_t bi = get_arg_val<uint32_t>(1);
    const uint32_t tr_first = get_arg_val<uint32_t>(2);
    const uint32_t tr_count = get_arg_val<uint32_t>(3);
    const uint32_t red_x = get_arg_val<uint32_t>(4);
    const uint32_t red_y = get_arg_val<uint32_t>(5);
    const uint32_t cpb = get_arg_val<uint32_t>(6);
    if (tr_count == 0) {
        return;
    }
    constexpr uint32_t NT_A = get_compile_time_arg_val(0);
    constexpr uint32_t MAX_CPB = get_compile_time_arg_val(1);
    constexpr auto rup_args = TensorAccessorArgs<2>();
    constexpr auto xn_args  = TensorAccessorArgs<rup_args.next_compile_time_args_offset()>();
    constexpr auto wu_args  = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto mt_args  = TensorAccessorArgs<wu_args.next_compile_time_args_offset()>();
    constexpr auto xd_args  = TensorAccessorArgs<mt_args.next_compile_time_args_offset()>();
    constexpr auto xc_args  = TensorAccessorArgs<xd_args.next_compile_time_args_offset()>();
    constexpr auto mu_args  = TensorAccessorArgs<xc_args.next_compile_time_args_offset()>();
    constexpr auto h_args   = TensorAccessorArgs<mu_args.next_compile_time_args_offset()>();

    const auto s_rup = TensorAccessor(rup_args, get_common_arg_val<uint32_t>(0));
    const auto s_xn  = TensorAccessor(xn_args,  get_common_arg_val<uint32_t>(1));
    const auto s_wu  = TensorAccessor(wu_args,  get_common_arg_val<uint32_t>(2));
    const auto s_mt  = TensorAccessor(mt_args,  get_common_arg_val<uint32_t>(3));
    const auto s_xd  = TensorAccessor(xd_args,  get_common_arg_val<uint32_t>(4));
    const auto s_xc  = TensorAccessor(xc_args,  get_common_arg_val<uint32_t>(5));
    const auto s_mu  = TensorAccessor(mu_args,  get_common_arg_val<uint32_t>(6));
    const auto s_h   = TensorAccessor(h_args,   get_common_arg_val<uint32_t>(7));

    constexpr uint32_t cb_xn_save = 0;  // MAX_TR * 384 B
    constexpr uint32_t cb_xd_save = 1;  // MAX_TR * 384 B
    constexpr uint32_t cb_wu_save = 2;  // MAX_TR * 128 B
    constexpr uint32_t cb_rup     = 3;  // MAX_TR * 2048 B
    constexpr uint32_t cb_meta    = 4;  // 128 B
    constexpr uint32_t cb_out_row = 5;  // MAX_TR * 384 B
    constexpr uint32_t cb_comm    = 6;  // MAX_CPB * 48 + 96 B

    const uint32_t xn_save_addr = get_write_ptr(cb_xn_save);
    const uint32_t xd_save_addr = get_write_ptr(cb_xd_save);
    const uint32_t wu_save_addr = get_write_ptr(cb_wu_save);
    const uint32_t rup_addr     = get_write_ptr(cb_rup);
    const uint32_t meta_addr    = get_write_ptr(cb_meta);
    const uint32_t out_row_addr = get_write_ptr(cb_out_row);
    const uint32_t comm_addr    = get_write_ptr(cb_comm);

    // Issue ALL pass-1 reads upfront!
    const uint32_t base_page = b_idx * NT_A + tr_first;
    noc_async_read_page(b_idx, s_mt, meta_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_rup, rup_addr + i * 2048);
        noc_async_read_page(pg, s_xn,  xn_save_addr + i * 384);
        noc_async_read_page(pg, s_wu,  wu_save_addr + i * 128);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr float* mt = reinterpret_cast<const volatile tt_l1_ptr float*>(meta_addr);
    const float c_skip = mt[24];
    const float c_out  = mt[25];
    const float w_inv  = mt[27];

    float* xn_save = reinterpret_cast<float*>(xn_save_addr);
    float* xd_save = reinterpret_cast<float*>(xd_save_addr);
    float* wu_save = reinterpret_cast<float*>(wu_save_addr);

    float sn0 = 0.0f, sn1 = 0.0f, sn2 = 0.0f;
    float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f;

    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        const float* xn = xn_save + i * 96;
        float* xd = xd_save + i * 96;
        const float* wu = wu_save + i * 32;
        const uint16_t* rup_h = reinterpret_cast<const uint16_t*>(rup_addr + i * 2048);
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const uint32_t fi = (a < 16) ? (a * 16) : (512 + (a - 16) * 16);
            const float n0 = xn[o], n1 = xn[o + 1], n2 = xn[o + 2];
            const float u0 = bf16_to_f32(rup_h[fi + 0]);
            const float u1 = bf16_to_f32(rup_h[fi + 1]);
            const float u2 = bf16_to_f32(rup_h[fi + 2]);
            const float d0 = c_skip * n0 + c_out * u0;
            const float d1 = c_skip * n1 + c_out * u1;
            const float d2 = c_skip * n2 + c_out * u2;
            xd[o] = d0; xd[o + 1] = d1; xd[o + 2] = d2;
            const float w = wu[a];
            sn0 += w * n0; sn1 += w * n1; sn2 += w * n2;
            sd0 += w * d0; sd1 += w * d1; sd2 += w * d2;
        }
        noc_async_write_page(pg, s_xd, reinterpret_cast<uint32_t>(xd));
    }

    // Reduce (mu, mu_gt) across cpb cores (overlaps with xd DRAM writes!)
    float mn0, mn1, mn2, mg0, mg1, mg2;
    const uint32_t sem_red1_addr  = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    const uint32_t sem_red2_addr  = get_semaphore(2);
    volatile tt_l1_ptr uint32_t* sem_red1  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red1_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
    volatile tt_l1_ptr uint32_t* sem_red2  = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red2_addr);
    if (cpb == 1) {
        mn0 = sn0 * w_inv; mn1 = sn1 * w_inv; mn2 = sn2 * w_inv;
        mg0 = sd0 * w_inv; mg1 = sd1 * w_inv; mg2 = sd2 * w_inv;
    } else {
        float* my_slot = reinterpret_cast<float*>(comm_addr + bi * 48);
        my_slot[0] = sn0; my_slot[1] = sn1; my_slot[2] = sn2;
        my_slot[3] = sd0; my_slot[4] = sd1; my_slot[5] = sd2;
        if (bi == 0) {
            noc_semaphore_wait(sem_red1, cpb - 1);
            noc_semaphore_set(sem_red1, 0);
            float an0 = 0.0f, an1 = 0.0f, an2 = 0.0f, ad0 = 0.0f, ad1 = 0.0f, ad2 = 0.0f;
            for (uint32_t k = 0; k < cpb; ++k) {
                const volatile tt_l1_ptr float* p = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + k * 48);
                an0 += p[0]; an1 += p[1]; an2 += p[2];
                ad0 += p[3]; ad1 += p[4]; ad2 += p[5];
            }
            mn0 = an0 * w_inv; mn1 = an1 * w_inv; mn2 = an2 * w_inv;
            mg0 = ad0 * w_inv; mg1 = ad1 * w_inv; mg2 = ad2 * w_inv;
            float* bc = reinterpret_cast<float*>(comm_addr + MAX_CPB * 48);
            bc[0] = mn0; bc[1] = mn1; bc[2] = mn2; bc[3] = mg0; bc[4] = mg1; bc[5] = mg2;
            for (uint32_t k = 1; k < cpb; ++k) {
                const uint32_t wx = get_arg_val<uint32_t>(7 + 2 * k);
                const uint32_t wy = get_arg_val<uint32_t>(7 + 2 * k + 1);
                noc_async_write(reinterpret_cast<uint32_t>(bc),
                                get_noc_addr(wx, wy, comm_addr + MAX_CPB * 48), 32);
                noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_addr), 1);
            }
            noc_async_write_barrier();
        } else {
            noc_async_write(reinterpret_cast<uint32_t>(my_slot),
                            get_noc_addr(red_x, red_y, comm_addr + bi * 48), 32);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_red1_addr), 1);
            noc_semaphore_wait(sem_bcast, 1);
            noc_semaphore_set(sem_bcast, 0);
            const volatile tt_l1_ptr float* bc = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + MAX_CPB * 48);
            mn0 = bc[0]; mn1 = bc[1]; mn2 = bc[2]; mg0 = bc[3]; mg1 = bc[4]; mg2 = bc[5];
        }
    }

    // Pass 2: xc = x_noisy - mu; H = (w_u * (x_den - mu_gt))^T @ xc (batched writes!)
    float H[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    float* xc_all = reinterpret_cast<float*>(out_row_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        const float* xn = xn_save + i * 96;
        const float* xd = xd_save + i * 96;
        const float* wu = wu_save + i * 32;
        float* xc_row = xc_all + i * 96;
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const float c0 = xn[o] - mn0;
            const float c1 = xn[o + 1] - mn1;
            const float c2 = xn[o + 2] - mn2;
            xc_row[o] = c0; xc_row[o + 1] = c1; xc_row[o + 2] = c2;
            const float w = wu[a];
            const float p0 = w * (xd[o] - mg0);
            const float p1 = w * (xd[o + 1] - mg1);
            const float p2 = w * (xd[o + 2] - mg2);
            H[0] += p0 * c0; H[1] += p0 * c1; H[2] += p0 * c2;
            H[3] += p1 * c0; H[4] += p1 * c1; H[5] += p1 * c2;
            H[6] += p2 * c0; H[7] += p2 * c1; H[8] += p2 * c2;
        }
        noc_async_write_page(pg, s_xc, reinterpret_cast<uint32_t>(xc_row));
    }

    // Reduce H across cpb cores; core bi==0 writes mu_gt[b] and H_out[b]
    float* my_slot = reinterpret_cast<float*>(comm_addr + bi * 48);
    if (bi == 0) {
        if (cpb > 1) {
            for (uint32_t j = 0; j < 9; ++j) my_slot[j] = H[j];
            noc_semaphore_wait(sem_red2, cpb - 1);
            noc_semaphore_set(sem_red2, 0);
            for (uint32_t k = 1; k < cpb; ++k) {
                const volatile tt_l1_ptr float* p = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + k * 48);
                for (uint32_t j = 0; j < 9; ++j) H[j] += p[j];
            }
        }
        float* hout = reinterpret_cast<float*>(comm_addr + MAX_CPB * 48);
        for (uint32_t j = 0; j < 9; ++j) hout[j] = H[j];
        hout[9] = mg0; hout[10] = mg1; hout[11] = mg2;
        hout[12] = 0.0f; hout[13] = 0.0f; hout[14] = 0.0f; hout[15] = 0.0f;
        float* mu_out_buf = hout + 16;
        mu_out_buf[0] = mg0; mu_out_buf[1] = mg1; mu_out_buf[2] = mg2; mu_out_buf[3] = 0.0f;
        noc_async_write_page(b_idx, s_h, reinterpret_cast<uint32_t>(hout));
        noc_async_write_page(b_idx, s_mu, reinterpret_cast<uint32_t>(mu_out_buf));
        noc_async_write_barrier();
    } else {
        for (uint32_t j = 0; j < 9; ++j) my_slot[j] = H[j];
        noc_async_write(reinterpret_cast<uint32_t>(my_slot),
                        get_noc_addr(red_x, red_y, comm_addr + bi * 48), 48);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x, red_y, sem_red2_addr), 1);
    }
}
