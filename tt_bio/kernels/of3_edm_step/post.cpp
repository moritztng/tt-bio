// SPDX-License-Identifier: Apache-2.0
// Fused fp32 OpenFold3 EDM post-step (RISCV_0 / BRISC, 120 cores, purely chunk-local):
//   ALG_UPD == 1: x_out = alpha * xnm + beta * (ru * m)
//   ALG_UPD == 0: xd = (c_skip * xnm + c_out * ru) * m; x_out = xn + h * inv_t * (xn - xd)
// Writes directly into xl_buf IN-PLACE (zero typecast, zero ttnn.copy, zero cross-core sync!).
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
    const uint32_t tr_first = get_arg_val<uint32_t>(1);
    const uint32_t tr_count = get_arg_val<uint32_t>(2);
    if (tr_count == 0) {
        return;
    }
    constexpr uint32_t NT_A = get_compile_time_arg_val(0);
    constexpr uint32_t ALG_UPD = get_compile_time_arg_val(1);
    constexpr auto ru_args  = TensorAccessorArgs<2>();
    constexpr auto xn_args  = TensorAccessorArgs<ru_args.next_compile_time_args_offset()>();
    constexpr auto xnm_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto m_args   = TensorAccessorArgs<xnm_args.next_compile_time_args_offset()>();
    constexpr auto mt_args  = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto xo_args  = TensorAccessorArgs<mt_args.next_compile_time_args_offset()>();
#ifdef BULK_MODE
    constexpr auto si_args  = TensorAccessorArgs<xo_args.next_compile_time_args_offset()>();
#endif

    const auto s_ru  = TensorAccessor(ru_args,  get_common_arg_val<uint32_t>(0));
    const auto s_xn  = TensorAccessor(xn_args,  get_common_arg_val<uint32_t>(1));
    const auto s_xnm = TensorAccessor(xnm_args, get_common_arg_val<uint32_t>(2));
    const auto s_m   = TensorAccessor(m_args,   get_common_arg_val<uint32_t>(3));
    const auto s_mt  = TensorAccessor(mt_args,  get_common_arg_val<uint32_t>(4));
    const auto s_xo  = TensorAccessor(xo_args,  get_common_arg_val<uint32_t>(5));
#ifdef BULK_MODE
    const auto s_si  = TensorAccessor(si_args,  get_common_arg_val<uint32_t>(6));
#endif

    constexpr uint32_t cb_ru   = 0;  // MAX_TR * 2048 B
    constexpr uint32_t cb_xn   = 1;  // MAX_TR * 384 B
    constexpr uint32_t cb_xnm  = 2;  // MAX_TR * 384 B
    constexpr uint32_t cb_m    = 3;  // MAX_TR * 128 B
    constexpr uint32_t cb_meta = 4;  // 80 B
    constexpr uint32_t cb_xo   = 5;  // MAX_TR * 384 B
#ifdef BULK_MODE
    constexpr uint32_t cb_si   = 6;  // 128 B
#endif

    const uint32_t ru_addr   = get_write_ptr(cb_ru);
    const uint32_t xn_addr   = get_write_ptr(cb_xn);
    const uint32_t xnm_addr  = get_write_ptr(cb_xnm);
    const uint32_t m_addr    = get_write_ptr(cb_m);
    const uint32_t meta_addr = get_write_ptr(cb_meta);
    const uint32_t xo_addr   = get_write_ptr(cb_xo);

    const uint32_t base_page = b_idx * NT_A + tr_first;
    noc_async_read_page(b_idx, s_mt, meta_addr);
#ifdef BULK_MODE
    const uint32_t si_addr = get_write_ptr(cb_si);
    if (b_idx == 0 && tr_first == 0) {
        noc_async_read_page(0, s_si, si_addr);
    }
#endif
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_ru,  ru_addr + i * 2048);
        noc_async_read_page(pg, s_xnm, xnm_addr + i * 384);
        noc_async_read_page(pg, s_m,   m_addr + i * 128);
        if constexpr (ALG_UPD == 0) {
            noc_async_read_page(pg, s_xn, xn_addr + i * 384);
        }
    }
    noc_async_read_barrier();
#ifdef BULK_MODE
    if (b_idx == 0 && tr_first == 0) {
        volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(si_addr);
        sp[0] = sp[0] + 1;
        noc_async_write_page(0, s_si, si_addr);
        noc_async_write_barrier();
    }
#endif

    const volatile tt_l1_ptr float* mt = reinterpret_cast<const volatile tt_l1_ptr float*>(meta_addr);
    const float c_skip = mt[14];
    const float c_out  = mt[15];
    const float inv_t  = mt[16];
    const float h      = mt[17];
    const float alpha  = mt[18];
    const float beta   = mt[19];

    const float* xn_all  = reinterpret_cast<const float*>(xn_addr);
    const float* xnm_all = reinterpret_cast<const float*>(xnm_addr);
    const float* m_all   = reinterpret_cast<const float*>(m_addr);
    float* xo_all        = reinterpret_cast<float*>(xo_addr);

    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        const uint16_t* ru_h = reinterpret_cast<const uint16_t*>(ru_addr + i * 2048);
        const float* xnp  = xn_all + i * 96;
        const float* xnmp = xnm_all + i * 96;
        const float* mp   = m_all + i * 32;
        float* xop        = xo_all + i * 96;
        for (uint32_t a = 0; a < 32; ++a) {
            const uint32_t o = a * 3;
            const uint32_t fi = (a < 16) ? (a * 16) : (512 + (a - 16) * 16);
            const float u0 = bf16_to_f32(ru_h[fi + 0]);
            const float u1 = bf16_to_f32(ru_h[fi + 1]);
            const float u2 = bf16_to_f32(ru_h[fi + 2]);
            const float mk = mp[a];
            if constexpr (ALG_UPD == 1) {
                xop[o + 0] = xnmp[o + 0] * alpha + (u0 * mk) * beta;
                xop[o + 1] = xnmp[o + 1] * alpha + (u1 * mk) * beta;
                xop[o + 2] = xnmp[o + 2] * alpha + (u2 * mk) * beta;
            } else {
                const float n0 = xnp[o + 0], n1 = xnp[o + 1], n2 = xnp[o + 2];
                const float d0 = (xnmp[o + 0] * c_skip + u0 * c_out) * mk;
                const float d1 = (xnmp[o + 1] * c_skip + u1 * c_out) * mk;
                const float d2 = (xnmp[o + 2] * c_skip + u2 * c_out) * mk;
                xop[o + 0] = n0 + ((n0 - d0) * inv_t) * h;
                xop[o + 1] = n1 + ((n1 - d1) * inv_t) * h;
                xop[o + 2] = n2 + ((n2 - d2) * inv_t) * h;
            }
        }
        noc_async_write_page(pg, s_xo, reinterpret_cast<uint32_t>(xop));
    }
    noc_async_write_barrier();
}
