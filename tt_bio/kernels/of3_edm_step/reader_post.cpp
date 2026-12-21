// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_post reader (RISCV_0 / NOC_0):
// Reads ru (bf16 TILE), compact RM xnm/m/xn/meta, scatters cols 0..2 into fp32 TILE CBs.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_api_addrgen.h"

static inline void scatter_xyz_f32(const uint32_t* src, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = a * 3;
        const uint32_t fi = a * 16;
        dst[fi + 0] = src[o + 0]; dst[fi + 1] = src[o + 1]; dst[fi + 2] = src[o + 2];
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = (a + 16) * 3;
        const uint32_t fi = 512 + a * 16;
        dst[fi + 0] = src[o + 0]; dst[fi + 1] = src[o + 1]; dst[fi + 2] = src[o + 2];
    }
}

static inline void scatter_m_f32(const uint32_t* src, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t v = src[a];
        const uint32_t fi = a * 16;
        dst[fi + 0] = v; dst[fi + 1] = v; dst[fi + 2] = v;
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t v = src[a + 16];
        const uint32_t fi = 512 + a * 16;
        dst[fi + 0] = v; dst[fi + 1] = v; dst[fi + 2] = v;
    }
}

static inline void fill_scalar_xyz(uint32_t v, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t f0 = a * 16;
        const uint32_t f2 = 512 + a * 16;
        dst[f0 + 0] = v; dst[f0 + 1] = v; dst[f0 + 2] = v;
        dst[f2 + 0] = v; dst[f2 + 1] = v; dst[f2 + 2] = v;
    }
}

void kernel_main() {
    const uint32_t b_idx    = get_arg_val<uint32_t>(0);
    const uint32_t tr_first = get_arg_val<uint32_t>(1);
    const uint32_t tr_count = get_arg_val<uint32_t>(2);
    if (tr_count == 0) return;

    constexpr uint32_t NT_A    = get_compile_time_arg_val(0);
    constexpr uint32_t ALG_UPD = get_compile_time_arg_val(1);
    constexpr auto ru_args  = TensorAccessorArgs<2>();
    constexpr auto xn_args  = TensorAccessorArgs<ru_args.next_compile_time_args_offset()>();
    constexpr auto xnm_args = TensorAccessorArgs<xn_args.next_compile_time_args_offset()>();
    constexpr auto m_args   = TensorAccessorArgs<xnm_args.next_compile_time_args_offset()>();
    constexpr auto mt_args  = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();

    const auto s_ru  = TensorAccessor(ru_args,  get_common_arg_val<uint32_t>(0));
    const auto s_xn  = TensorAccessor(xn_args,  get_common_arg_val<uint32_t>(1));
    const auto s_xnm = TensorAccessor(xnm_args, get_common_arg_val<uint32_t>(2));
    const auto s_m   = TensorAccessor(m_args,   get_common_arg_val<uint32_t>(3));
    const auto s_mt  = TensorAccessor(mt_args,  get_common_arg_val<uint32_t>(4));

    constexpr uint32_t cb_ru    = tt::CBIndex::c_0;  // MAX_TR * 2048 B bf16
    constexpr uint32_t cb_xnm   = tt::CBIndex::c_1;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_m     = tt::CBIndex::c_2;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_xn    = tt::CBIndex::c_3;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_c0    = tt::CBIndex::c_4;  // alpha or c_skip
    constexpr uint32_t cb_c1    = tt::CBIndex::c_5;  // beta  or c_out
    constexpr uint32_t cb_c2    = tt::CBIndex::c_6;  // h * inv_t (euler)
    constexpr uint32_t cb_stage = tt::CBIndex::c_7;  // RM staging

    const uint32_t st_base = get_write_ptr(cb_stage);
    const uint32_t mt_addr = st_base;
    const uint32_t xnm_rm  = st_base + 128;
    const uint32_t m_rm    = xnm_rm + tr_count * 384;
    const uint32_t xn_rm   = m_rm + tr_count * 128;

    const uint32_t base_page = b_idx * NT_A + tr_first;
    cb_reserve_back(cb_ru, tr_count);
    const uint32_t ru_w = get_write_ptr(cb_ru);
    noc_async_read_page(b_idx, s_mt, mt_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_ru,  ru_w + i * 2048);
        noc_async_read_page(pg, s_xnm, xnm_rm + i * 384);
        noc_async_read_page(pg, s_m,   m_rm + i * 128);
        if constexpr (ALG_UPD == 0) {
            noc_async_read_page(pg, s_xn, xn_rm + i * 384);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_ru, tr_count);

    const volatile tt_l1_ptr float* mt = reinterpret_cast<const volatile tt_l1_ptr float*>(mt_addr);
    cb_reserve_back(cb_c0, 1);
    cb_reserve_back(cb_c1, 1);
    if constexpr (ALG_UPD == 1) {
        uint32_t al_u, be_u;
        const float al = mt[18], be = mt[19];
        __builtin_memcpy(&al_u, &al, 4);
        __builtin_memcpy(&be_u, &be, 4);
        fill_scalar_xyz(al_u, reinterpret_cast<uint32_t*>(get_write_ptr(cb_c0)));
        fill_scalar_xyz(be_u, reinterpret_cast<uint32_t*>(get_write_ptr(cb_c1)));
    } else {
        cb_reserve_back(cb_c2, 1);
        const float cs = mt[14], co = mt[15], hi = mt[16] * mt[17];
        uint32_t cs_u, co_u, hi_u;
        __builtin_memcpy(&cs_u, &cs, 4);
        __builtin_memcpy(&co_u, &co, 4);
        __builtin_memcpy(&hi_u, &hi, 4);
        fill_scalar_xyz(cs_u, reinterpret_cast<uint32_t*>(get_write_ptr(cb_c0)));
        fill_scalar_xyz(co_u, reinterpret_cast<uint32_t*>(get_write_ptr(cb_c1)));
        fill_scalar_xyz(hi_u, reinterpret_cast<uint32_t*>(get_write_ptr(cb_c2)));
        cb_push_back(cb_c2, 1);
    }
    cb_push_back(cb_c0, 1);
    cb_push_back(cb_c1, 1);

    cb_reserve_back(cb_xnm, tr_count);
    cb_reserve_back(cb_m, tr_count);
    if constexpr (ALG_UPD == 0) cb_reserve_back(cb_xn, tr_count);
    const uint32_t xnm_w = get_write_ptr(cb_xnm);
    const uint32_t m_w   = get_write_ptr(cb_m);
    const uint32_t xn_w  = ALG_UPD == 0 ? get_write_ptr(cb_xn) : 0;
    for (uint32_t i = 0; i < tr_count; ++i) {
        scatter_xyz_f32(reinterpret_cast<const uint32_t*>(xnm_rm + i * 384),
                        reinterpret_cast<uint32_t*>(xnm_w + i * 4096));
        scatter_m_f32(reinterpret_cast<const uint32_t*>(m_rm + i * 128),
                      reinterpret_cast<uint32_t*>(m_w + i * 4096));
        if constexpr (ALG_UPD == 0) {
            scatter_xyz_f32(reinterpret_cast<const uint32_t*>(xn_rm + i * 384),
                            reinterpret_cast<uint32_t*>(xn_w + i * 4096));
        }
    }
    cb_push_back(cb_xnm, tr_count);
    cb_push_back(cb_m, tr_count);
    if constexpr (ALG_UPD == 0) cb_push_back(cb_xn, tr_count);
}
