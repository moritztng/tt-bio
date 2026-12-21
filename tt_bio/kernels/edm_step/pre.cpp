// SPDX-License-Identifier: Apache-2.0
// Fused fp32 EDM pre-step (RISCV_0 / BRISC):
//   if finalize_only: x = (xc @ RT + mu_gt) + alpha_prev * ((xc @ RT + mu_gt) - xd); write x_noisy_out; return
//   else:
//     x = do_align ? (x_al + alpha_prev * (x_al - xd)) : xd
//     mean = sum(x * mask) * m_inv   (reduced across cpb cores per batch item)
//     x_noisy = (x - mean) @ r_raw + t_tr + eps * noise
//     write x_noisy_out (fp32 RM [B, NT_A, 96])
//     write r_in_tile (bf16 TILE [B, Na, 6], padded [B, Na, 32], cols 0..2 = x_noisy * inv_denom, 3..31 = 0)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

static inline uint16_t f32_to_bf16_rne(float v) {
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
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
    constexpr auto xc_args = TensorAccessorArgs<2>();
    constexpr auto xd_args = TensorAccessorArgs<xc_args.next_compile_time_args_offset()>();
    constexpr auto mu_args = TensorAccessorArgs<xd_args.next_compile_time_args_offset()>();
    constexpr auto mk_args = TensorAccessorArgs<mu_args.next_compile_time_args_offset()>();
    constexpr auto nz_args = TensorAccessorArgs<mk_args.next_compile_time_args_offset()>();
    constexpr auto mt_args = TensorAccessorArgs<nz_args.next_compile_time_args_offset()>();
    constexpr auto xn_args = TensorAccessorArgs<mt_args.next_compile_time_args_offset()>();
    constexpr auto ri_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();

    const auto s_xc = TensorAccessor(xc_args, get_common_arg_val<uint32_t>(0));
    const auto s_xd = TensorAccessor(xd_args, get_common_arg_val<uint32_t>(1));
    const auto s_mu = TensorAccessor(mu_args, get_common_arg_val<uint32_t>(2));
    const auto s_mk = TensorAccessor(mk_args, get_common_arg_val<uint32_t>(3));
    const auto s_nz = TensorAccessor(nz_args, get_common_arg_val<uint32_t>(4));
    const auto s_mt = TensorAccessor(mt_args, get_common_arg_val<uint32_t>(5));
    const auto s_xn = TensorAccessor(xn_args, get_common_arg_val<uint32_t>(6));
    const auto s_ri = TensorAccessor(ri_args, get_common_arg_val<uint32_t>(7));

    constexpr uint32_t cb_x_save = 0;  // MAX_TR * 384 B
    constexpr uint32_t cb_tmp_a  = 1;  // MAX_TR * 384 B (xc, then noise)
    constexpr uint32_t cb_tmp_b  = 2;  // MAX_TR * 384 B (xd, then x_noisy out)
    constexpr uint32_t cb_mk     = 3;  // MAX_TR * 128 B (mask rows)
    constexpr uint32_t cb_mu     = 4;  // 16 B
    constexpr uint32_t cb_meta   = 5;  // 128 B
    constexpr uint32_t cb_rin    = 6;  // MAX_TR * 2048 B (bf16 tiles)
    constexpr uint32_t cb_comm   = 7;  // (MAX_CPB + 1) * 32 B

    const uint32_t x_save_addr = get_write_ptr(cb_x_save);
    const uint32_t tmp_a_addr  = get_write_ptr(cb_tmp_a);
    const uint32_t tmp_b_addr  = get_write_ptr(cb_tmp_b);
    const uint32_t mk_addr     = get_write_ptr(cb_mk);
    const uint32_t mu_addr     = get_write_ptr(cb_mu);
    const uint32_t meta_addr   = get_write_ptr(cb_meta);
    const uint32_t rin_addr    = get_write_ptr(cb_rin);
    const uint32_t comm_addr   = get_write_ptr(cb_comm);

    // Issue ALL pass-1 reads in one batch!
    const uint32_t base_page = b_idx * NT_A + tr_first;
    noc_async_read_page(b_idx, s_mt, meta_addr);
    noc_async_read_page(b_idx, s_mu, mu_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_xd, tmp_b_addr + i * 384);
        noc_async_read_page(pg, s_xc, tmp_a_addr + i * 384);
        noc_async_read_page(pg, s_mk, mk_addr + i * 128);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr float* mt = reinterpret_cast<const volatile tt_l1_ptr float*>(meta_addr);
    const float r00 = mt[0],  r01 = mt[1],  r02 = mt[2];
    const float r10 = mt[3],  r11 = mt[4],  r12 = mt[5];
    const float r20 = mt[6],  r21 = mt[7],  r22 = mt[8];
    const float tx  = mt[9],  ty  = mt[10], tz  = mt[11];
    const float R00 = mt[12], R01 = mt[13], R02 = mt[14];
    const float R10 = mt[15], R11 = mt[16], R12 = mt[17];
    const float R20 = mt[18], R21 = mt[19], R22 = mt[20];
    const float alpha_prev = mt[21];
    const float eps        = mt[22];
    const float inv_denom  = mt[23];
    const float m_inv      = mt[26];
    const bool do_align      = (mt[28] > 0.5f);
    const bool finalize_only = (mt[29] > 0.5f);

    const volatile tt_l1_ptr float* mug = reinterpret_cast<const volatile tt_l1_ptr float*>(mu_addr);
    const float mx0 = mug[0], mx1 = mug[1], mx2 = mug[2];

    // Prefetch noise IMMEDIATELY (reuses tmp_a after pass 1? No, overlap noise read with pass 1 if !finalize_only & !do_align, else after pass 1)
    float* x_save = reinterpret_cast<float*>(x_save_addr);
    const float* xc_all = reinterpret_cast<const float*>(tmp_a_addr);
    const float* xd_all = reinterpret_cast<const float*>(tmp_b_addr);
    const float* mk_all = reinterpret_cast<const float*>(mk_addr);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (uint32_t i = 0; i < tr_count; ++i) {
        const float* xc_p = xc_all + i * 96;
        const float* xd_p = xd_all + i * 96;
        const float* mk_p = mk_all + i * 32;
        float* xs = x_save + i * 96;
        if (do_align) {
            for (uint32_t a = 0; a < 32; ++a) {
                const uint32_t o = a * 3;
                const float c0 = xc_p[o], c1 = xc_p[o + 1], c2 = xc_p[o + 2];
                const float d0 = xd_p[o], d1 = xd_p[o + 1], d2 = xd_p[o + 2];
                const float al0 = c0 * R00 + c1 * R10 + c2 * R20 + mx0;
                const float al1 = c0 * R01 + c1 * R11 + c2 * R21 + mx1;
                const float al2 = c0 * R02 + c1 * R12 + c2 * R22 + mx2;
                const float v0 = al0 + alpha_prev * (al0 - d0);
                const float v1 = al1 + alpha_prev * (al1 - d1);
                const float v2 = al2 + alpha_prev * (al2 - d2);
                xs[o] = v0; xs[o + 1] = v1; xs[o + 2] = v2;
                if (!finalize_only) {
                    const float m = mk_p[a];
                    sx += v0 * m; sy += v1 * m; sz += v2 * m;
                }
            }
        } else {
            for (uint32_t a = 0; a < 32; ++a) {
                const uint32_t o = a * 3;
                const float v0 = xd_p[o], v1 = xd_p[o + 1], v2 = xd_p[o + 2];
                xs[o] = v0; xs[o + 1] = v1; xs[o + 2] = v2;
                if (!finalize_only) {
                    const float m = mk_p[a];
                    sx += v0 * m; sy += v1 * m; sz += v2 * m;
                }
            }
        }
        if (finalize_only) {
            noc_async_write_page(base_page + i, s_xn, reinterpret_cast<uint32_t>(xs));
        }
    }
    if (finalize_only) {
        noc_async_write_barrier();
        return;
    }

    // Issue noise reads while doing the mean reduction across cores!
    for (uint32_t i = 0; i < tr_count; ++i) {
        noc_async_read_page(base_page + i, s_nz, tmp_a_addr + i * 384);
    }

    // Reduce mean across cpb cores for batch b
    float mean0 = 0.0f, mean1 = 0.0f, mean2 = 0.0f;
    if (cpb == 1) {
        mean0 = sx * m_inv; mean1 = sy * m_inv; mean2 = sz * m_inv;
    } else {
        const uint32_t sem_red_addr = get_semaphore(0);
        const uint32_t sem_bcast_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_red = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);
        volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
        float* my_slot = reinterpret_cast<float*>(comm_addr + bi * 32);
        if (bi == 0) {
            my_slot[0] = sx; my_slot[1] = sy; my_slot[2] = sz;
            noc_semaphore_wait(sem_red, cpb - 1);
            noc_semaphore_set(sem_red, 0);
            float ts0 = 0.0f, ts1 = 0.0f, ts2 = 0.0f;
            for (uint32_t k = 0; k < cpb; ++k) {
                const volatile tt_l1_ptr float* p = reinterpret_cast<const volatile tt_l1_ptr float*>(comm_addr + k * 32);
                ts0 += p[0]; ts1 += p[1]; ts2 += p[2];
            }
            mean0 = ts0 * m_inv;
            mean1 = ts1 * m_inv;
            mean2 = ts2 * m_inv;
            float* bc = reinterpret_cast<float*>(comm_addr + MAX_CPB * 32);
            bc[0] = mean0; bc[1] = mean1; bc[2] = mean2;
            for (uint32_t k = 1; k < cpb; ++k) {
                const uint32_t wx = get_arg_val<uint32_t>(7 + 2 * k);
                const uint32_t wy = get_arg_val<uint32_t>(7 + 2 * k + 1);
                noc_async_write(reinterpret_cast<uint32_t>(bc),
                                get_noc_addr(wx, wy, comm_addr + MAX_CPB * 32), 16);
                noc_semaphore_inc(get_noc_addr(wx, wy, sem_bcast_addr), 1);
            }
            noc_async_write_barrier();
        } else {
            my_slot[0] = sx; my_slot[1] = sy; my_slot[2] = sz;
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

    // Zero all rin tiles while waiting? Better: wait for noise, zero tiles once (only 2048B/tile)
    noc_async_read_barrier();
    const float* nz_all = reinterpret_cast<const float*>(tmp_a_addr);
    float* xn_all = reinterpret_cast<float*>(tmp_b_addr);

    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        const float* xs = x_save + i * 96;
        const float* nz = nz_all + i * 96;
        float* xn = xn_all + i * 96;
        uint32_t* rz = reinterpret_cast<uint32_t*>(rin_addr + i * 2048);
        for (uint32_t j = 0; j < 512; ++j) rz[j] = 0;
        uint16_t* rh = reinterpret_cast<uint16_t*>(rz);
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const float c0 = xs[o] - mean0;
            const float c1 = xs[o + 1] - mean1;
            const float c2 = xs[o + 2] - mean2;
            const float n0 = c0 * r00 + c1 * r10 + c2 * r20 + tx + eps * nz[o];
            const float n1 = c0 * r01 + c1 * r11 + c2 * r21 + ty + eps * nz[o + 1];
            const float n2 = c0 * r02 + c1 * r12 + c2 * r22 + tz + eps * nz[o + 2];
            xn[o] = n0; xn[o + 1] = n1; xn[o + 2] = n2;
            const uint32_t fi = (a < 16) ? (a * 16) : (512 + (a - 16) * 16);
            rh[fi + 0] = f32_to_bf16_rne(n0 * inv_denom);
            rh[fi + 1] = f32_to_bf16_rne(n1 * inv_denom);
            rh[fi + 2] = f32_to_bf16_rne(n2 * inv_denom);
        }
        noc_async_write_page(pg, s_xn, reinterpret_cast<uint32_t>(xn));
        noc_async_write_page(pg, s_ri, reinterpret_cast<uint32_t>(rh));
    }
    noc_async_write_barrier();
}
