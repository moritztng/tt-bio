// SPDX-License-Identifier: Apache-2.0
// Fused fp32 OpenFold3 EDM pre-step (RISCV_0 / BRISC, 120 cores, zero Kabsch):
//   mean = sum(x * m) / sum(m)            (reduced across cpb cores per batch item)
//   x_noisy = ((x - mean) @ rt + tr) * m + nz
//   x_nm = x_noisy * m
//   rl_a = bf16(x_nm * inv_s)
// Inputs:
//   x      [B, NT_A, 96] fp32 RM (384 B/page)
//   m      [B, NT_A, 32] fp32 RM (128 B/page)
//   nz     [B, NT_A, 96] fp32 RM (384 B/page)  (or bf16 RM if NZ_BF16=1 -> 192 B/page)
//   meta   [B, 20]       fp32 RM (80 B/page):
//          [0..8]=rt (3x3 row-major), [9..11]=tr, [12]=inv_s, [13]=m_inv,
//          [14]=c_skip, [15]=c_out, [16]=inv_t, [17]=h, [18]=alpha, [19]=beta
// Outputs:
//   xn_out [B, NT_A, 96] fp32 RM (384 B/page)
//   xnm_out[B, NT_A, 96] fp32 RM (384 B/page)
//   rl_out [B, Na, 32]   bf16 TILE (2048 B/page, cols 0..2 = rl, 3..31 = 0)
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
    constexpr uint32_t NZ_BF16 = get_compile_time_arg_val(2);
    constexpr auto x_args   = TensorAccessorArgs<3>();
    constexpr auto m_args   = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto nz_args  = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto mt_args  = TensorAccessorArgs<nz_args.next_compile_time_args_offset()>();
    constexpr auto xn_args  = TensorAccessorArgs<mt_args.next_compile_time_args_offset()>();
    constexpr auto xnm_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto rl_args  = TensorAccessorArgs<xnm_args.next_compile_time_args_offset()>();
#ifdef BULK_MODE
    constexpr auto si_args    = TensorAccessorArgs<rl_args.next_compile_time_args_offset()>();
    constexpr auto stmt_args  = TensorAccessorArgs<si_args.next_compile_time_args_offset()>();
    constexpr auto npb_args   = TensorAccessorArgs<stmt_args.next_compile_time_args_offset()>();
    constexpr auto np_args    = TensorAccessorArgs<npb_args.next_compile_time_args_offset()>();
    constexpr uint32_t B_CT   = get_compile_time_arg_val(np_args.next_compile_time_args_offset());
    constexpr uint32_t NP_T   = get_compile_time_arg_val(np_args.next_compile_time_args_offset() + 1);
#endif

    const auto s_x   = TensorAccessor(x_args,   get_common_arg_val<uint32_t>(0));
    const auto s_m   = TensorAccessor(m_args,   get_common_arg_val<uint32_t>(1));
    const auto s_nz  = TensorAccessor(nz_args,  get_common_arg_val<uint32_t>(2));
    const auto s_mt  = TensorAccessor(mt_args,  get_common_arg_val<uint32_t>(3));
    const auto s_xn  = TensorAccessor(xn_args,  get_common_arg_val<uint32_t>(4));
    const auto s_xnm = TensorAccessor(xnm_args, get_common_arg_val<uint32_t>(5));
    const auto s_rl  = TensorAccessor(rl_args,  get_common_arg_val<uint32_t>(6));
#ifdef BULK_MODE
    const auto s_si    = TensorAccessor(si_args,   get_common_arg_val<uint32_t>(7));
    const auto s_st_mt = TensorAccessor(stmt_args, get_common_arg_val<uint32_t>(8));
    const auto s_npb   = TensorAccessor(npb_args,  get_common_arg_val<uint32_t>(9));
    const auto s_np    = TensorAccessor(np_args,   get_common_arg_val<uint32_t>(10));
#endif

    constexpr uint32_t cb_x    = 0;  // MAX_TR * 384 B
    constexpr uint32_t cb_m    = 1;  // MAX_TR * 128 B
    constexpr uint32_t cb_nz   = 2;  // MAX_TR * 384 B (or 192 B for bf16)
    constexpr uint32_t cb_meta = 3;  // 80 B
    constexpr uint32_t cb_xn   = 4;  // MAX_TR * 384 B
    constexpr uint32_t cb_xnm  = 5;  // MAX_TR * 384 B
    constexpr uint32_t cb_rl   = 6;  // MAX_TR * 2048 B
    constexpr uint32_t cb_comm = 7;  // (MAX_CPB + 1) * 32 B
#ifdef BULK_MODE
    constexpr uint32_t cb_si   = 8;  // 128 B
    constexpr uint32_t cb_np   = 9;  // 2048 B
#endif

    const uint32_t x_addr    = get_write_ptr(cb_x);
    const uint32_t m_addr    = get_write_ptr(cb_m);
    const uint32_t nz_addr   = get_write_ptr(cb_nz);
    const uint32_t meta_addr = get_write_ptr(cb_meta);
    const uint32_t xn_addr   = get_write_ptr(cb_xn);
    const uint32_t xnm_addr  = get_write_ptr(cb_xnm);
    const uint32_t rl_addr   = get_write_ptr(cb_rl);
    const uint32_t comm_addr = get_write_ptr(cb_comm);

    constexpr uint32_t nz_stride = NZ_BF16 ? 192 : 384;
    const uint32_t base_page = b_idx * NT_A + tr_first;
#ifdef BULK_MODE
    const uint32_t si_addr = get_write_ptr(cb_si);
    noc_async_read_page(0, s_si, si_addr);
    // x and m do not depend on tau — overlap their DRAM reads with step_idx!
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_x, x_addr + i * 384);
        noc_async_read_page(pg, s_m, m_addr + i * 128);
    }
    noc_async_read_barrier();
    const uint32_t tau = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(si_addr)[0];
    const uint32_t eff_b = tau * B_CT + b_idx;
    const uint32_t nz_base = eff_b * NT_A + tr_first;
    noc_async_read_page(eff_b, s_mt, meta_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        noc_async_read_page(nz_base + i, s_nz, nz_addr + i * nz_stride);
    }
    if (b_idx == 0) {
        const uint32_t np_addr = get_write_ptr(cb_np);
        for (uint32_t c = bi; c < NP_T; c += cpb) {
            noc_async_read_page(tau * NP_T + c, s_npb, np_addr);
            noc_async_read_barrier();
            noc_async_write_page(c, s_np, np_addr);
            noc_async_write_barrier();
        }
    }
    noc_async_read_barrier();
    if (bi == 0) {
        noc_async_write_page(b_idx, s_st_mt, meta_addr);
        noc_async_write_barrier();
    }
#else
    // Issue ALL reads upfront (overlap nz with mean reduction!)
    noc_async_read_page(b_idx, s_mt, meta_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_x, x_addr + i * 384);
        noc_async_read_page(pg, s_m, m_addr + i * 128);
        noc_async_read_page(pg, s_nz, nz_addr + i * nz_stride);
    }
    noc_async_read_barrier();
#endif

    const volatile tt_l1_ptr float* mt = reinterpret_cast<const volatile tt_l1_ptr float*>(meta_addr);
    const float r00 = mt[0], r01 = mt[1], r02 = mt[2];
    const float r10 = mt[3], r11 = mt[4], r12 = mt[5];
    const float r20 = mt[6], r21 = mt[7], r22 = mt[8];
    const float tx  = mt[9], ty  = mt[10], tz = mt[11];
    const float inv_s = mt[12];
    const float m_inv = mt[13];

    const float* x_all = reinterpret_cast<const float*>(x_addr);
    const float* m_all = reinterpret_cast<const float*>(m_addr);

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    for (uint32_t i = 0; i < tr_count; ++i) {
        const float* xp = x_all + i * 96;
        const float* mp = m_all + i * 32;
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const float mk = mp[a];
            sx += xp[o + 0] * mk;
            sy += xp[o + 1] * mk;
            sz += xp[o + 2] * mk;
        }
    }

    float mean0, mean1, mean2;
    if (cpb == 1) {
        mean0 = sx * m_inv;
        mean1 = sy * m_inv;
        mean2 = sz * m_inv;
    } else {
        const uint32_t sem_red_addr   = get_semaphore(0);
        const uint32_t sem_bcast_addr = get_semaphore(1);
        volatile tt_l1_ptr uint32_t* sem_red   = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);
        volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);
        float* my_slot = reinterpret_cast<float*>(comm_addr + bi * 32);
        my_slot[0] = sx; my_slot[1] = sy; my_slot[2] = sz;
        if (bi == 0) {
            noc_semaphore_wait(sem_red, cpb - 1);
            noc_semaphore_set(sem_red, 0);
            float ts0 = sx, ts1 = sy, ts2 = sz;
            for (uint32_t k = 1; k < cpb; ++k) {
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

    float* xn_all  = reinterpret_cast<float*>(xn_addr);
    float* xnm_all = reinterpret_cast<float*>(xnm_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        const float* xp = x_all + i * 96;
        const float* mp = m_all + i * 32;
        float* xnp  = xn_all + i * 96;
        float* xnmp = xnm_all + i * 96;
        uint32_t* rl_u32 = reinterpret_cast<uint32_t*>(rl_addr + i * 2048);
        for (uint32_t z = 0; z < 512; ++z) rl_u32[z] = 0;
        uint16_t* rl_h = reinterpret_cast<uint16_t*>(rl_u32);
        const float* nz_f32 = reinterpret_cast<const float*>(nz_addr + i * 384);
        const uint16_t* nz_bf16 = reinterpret_cast<const uint16_t*>(nz_addr + i * 192);
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const float c0 = xp[o + 0] - mean0;
            const float c1 = xp[o + 1] - mean1;
            const float c2 = xp[o + 2] - mean2;
            const float mk = mp[a];
            const float z0 = NZ_BF16 ? bf16_to_f32(nz_bf16[o + 0]) : nz_f32[o + 0];
            const float z1 = NZ_BF16 ? bf16_to_f32(nz_bf16[o + 1]) : nz_f32[o + 1];
            const float z2 = NZ_BF16 ? bf16_to_f32(nz_bf16[o + 2]) : nz_f32[o + 2];
            const float n0 = (c0 * r00 + c1 * r10 + c2 * r20 + tx) * mk + z0;
            const float n1 = (c0 * r01 + c1 * r11 + c2 * r21 + ty) * mk + z1;
            const float n2 = (c0 * r02 + c1 * r12 + c2 * r22 + tz) * mk + z2;
            const float m0 = n0 * mk;
            const float m1 = n1 * mk;
            const float m2 = n2 * mk;
            xnp[o + 0]  = n0; xnp[o + 1]  = n1; xnp[o + 2]  = n2;
            xnmp[o + 0] = m0; xnmp[o + 1] = m1; xnmp[o + 2] = m2;
            const uint32_t fi = (a < 16) ? (a * 16) : (512 + (a - 16) * 16);
            rl_h[fi + 0] = f32_to_bf16_rne(m0 * inv_s);
            rl_h[fi + 1] = f32_to_bf16_rne(m1 * inv_s);
            rl_h[fi + 2] = f32_to_bf16_rne(m2 * inv_s);
        }
        noc_async_write_page(pg, s_xn,  reinterpret_cast<uint32_t>(xnp));
        noc_async_write_page(pg, s_xnm, reinterpret_cast<uint32_t>(xnmp));
        noc_async_write_page(pg, s_rl,  reinterpret_cast<uint32_t>(rl_u32));
    }
    noc_async_write_barrier();
}
