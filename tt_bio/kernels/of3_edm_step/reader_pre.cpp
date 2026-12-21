// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_pre reader (RISCV_0 / NOC_0):
// Reads compact RM pages (x:384B, m:128B, nz:384B/192B, meta:80B), scatters cols 0..2 into fp32 TILE CBs.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_api_addrgen.h"

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static inline void scatter_xyz_f32(const uint32_t* src, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = a * 3;
        const uint32_t fi = a * 16;
        dst[fi + 0] = src[o + 0];
        dst[fi + 1] = src[o + 1];
        dst[fi + 2] = src[o + 2];
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = (a + 16) * 3;
        const uint32_t fi = 512 + a * 16;
        dst[fi + 0] = src[o + 0];
        dst[fi + 1] = src[o + 1];
        dst[fi + 2] = src[o + 2];
    }
}

static inline void scatter_xyz_bf16(const uint16_t* src, float* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = a * 3;
        const uint32_t fi = a * 16;
        dst[fi + 0] = bf16_to_f32(src[o + 0]);
        dst[fi + 1] = bf16_to_f32(src[o + 1]);
        dst[fi + 2] = bf16_to_f32(src[o + 2]);
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = (a + 16) * 3;
        const uint32_t fi = 512 + a * 16;
        dst[fi + 0] = bf16_to_f32(src[o + 0]);
        dst[fi + 1] = bf16_to_f32(src[o + 1]);
        dst[fi + 2] = bf16_to_f32(src[o + 2]);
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

static inline void fill_xyz_f32(uint32_t v0, uint32_t v1, uint32_t v2, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t fi = a * 16;
        dst[fi + 0] = v0; dst[fi + 1] = v1; dst[fi + 2] = v2;
        const uint32_t f2 = 512 + a * 16;
        dst[f2 + 0] = v0; dst[f2 + 1] = v1; dst[f2 + 2] = v2;
    }
}

void kernel_main() {
    const uint32_t b_idx    = get_arg_val<uint32_t>(0);
    const uint32_t tr_first = get_arg_val<uint32_t>(1);
    const uint32_t tr_count = get_arg_val<uint32_t>(2);
    if (tr_count == 0) return;

    constexpr uint32_t NT_A    = get_compile_time_arg_val(0);
    constexpr uint32_t NZ_BF16 = get_compile_time_arg_val(1);
    constexpr auto x_args  = TensorAccessorArgs<2>();
    constexpr auto m_args  = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto nz_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto mt_args = TensorAccessorArgs<nz_args.next_compile_time_args_offset()>();

    const auto s_x  = TensorAccessor(x_args,  get_common_arg_val<uint32_t>(0));
    const auto s_m  = TensorAccessor(m_args,  get_common_arg_val<uint32_t>(1));
    const auto s_nz = TensorAccessor(nz_args, get_common_arg_val<uint32_t>(2));
    const auto s_mt = TensorAccessor(mt_args, get_common_arg_val<uint32_t>(3));

    constexpr uint32_t cb_x      = tt::CBIndex::c_0;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_m      = tt::CBIndex::c_1;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_nz     = tt::CBIndex::c_2;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_rt     = tt::CBIndex::c_3;  // 1 * 4096 B fp32
    constexpr uint32_t cb_tr     = tt::CBIndex::c_4;  // 1 * 4096 B fp32
    constexpr uint32_t cb_invs   = tt::CBIndex::c_5;  // 1 * 4096 B fp32
    constexpr uint32_t cb_scaler = tt::CBIndex::c_6;  // 1 * 2048 B bf16 (1.0)
    constexpr uint32_t cb_stage  = tt::CBIndex::c_7;  // staging for RM reads

    // Generate bf16 1.0 scaler tile for REDUCE_COL
    cb_reserve_back(cb_scaler, 1);
    {
        uint32_t* sp = reinterpret_cast<uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) sp[i] = 0x3f803f80u;
    }
    cb_push_back(cb_scaler, 1);

    constexpr uint32_t nz_stride = NZ_BF16 ? 192 : 384;
    const uint32_t st_base = get_write_ptr(cb_stage);
    const uint32_t mt_addr = st_base;
    const uint32_t x_rm_base  = st_base + 128;
    const uint32_t m_rm_base  = x_rm_base + tr_count * 384;
    const uint32_t nz_rm_base = m_rm_base + tr_count * 128;

    const uint32_t base_page = b_idx * NT_A + tr_first;
    noc_async_read_page(b_idx, s_mt, mt_addr);
    for (uint32_t i = 0; i < tr_count; ++i) {
        const uint32_t pg = base_page + i;
        noc_async_read_page(pg, s_x,  x_rm_base  + i * 384);
        noc_async_read_page(pg, s_m,  m_rm_base  + i * 128);
        noc_async_read_page(pg, s_nz, nz_rm_base + i * nz_stride);
    }

    // Reserve all tile CBs while DRAM reads are in flight
    cb_reserve_back(cb_x, tr_count);
    cb_reserve_back(cb_m, tr_count);
    cb_reserve_back(cb_nz, tr_count);
    cb_reserve_back(cb_rt, 1);
    cb_reserve_back(cb_tr, 1);
    cb_reserve_back(cb_invs, 1);

    // Zero all tile buffers while DRAM reads complete
    const uint32_t xp_w = get_write_ptr(cb_x);
    const uint32_t mp_w = get_write_ptr(cb_m);
    const uint32_t np_w = get_write_ptr(cb_nz);
    const uint32_t rp_w = get_write_ptr(cb_rt);
    const uint32_t tp_w = get_write_ptr(cb_tr);
    const uint32_t ip_w = get_write_ptr(cb_invs);
    for (uint32_t z = 0; z < 1024; ++z) {
        reinterpret_cast<uint32_t*>(rp_w)[z] = 0;
        reinterpret_cast<uint32_t*>(tp_w)[z] = 0;
        reinterpret_cast<uint32_t*>(ip_w)[z] = 0;
    }
    for (uint32_t i = 0; i < tr_count; ++i) {
        uint32_t* xd = reinterpret_cast<uint32_t*>(xp_w + i * 4096);
        uint32_t* md = reinterpret_cast<uint32_t*>(mp_w + i * 4096);
        uint32_t* nd = reinterpret_cast<uint32_t*>(np_w + i * 4096);
        for (uint32_t z = 0; z < 1024; ++z) { xd[z] = 0; md[z] = 0; nd[z] = 0; }
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* mt = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(mt_addr);
    uint32_t* rt_t = reinterpret_cast<uint32_t*>(rp_w);
    rt_t[0]  = mt[0]; rt_t[1]  = mt[1]; rt_t[2]  = mt[2];
    rt_t[16] = mt[3]; rt_t[17] = mt[4]; rt_t[18] = mt[5];
    rt_t[32] = mt[6]; rt_t[33] = mt[7]; rt_t[34] = mt[8];
    fill_xyz_f32(mt[9], mt[10], mt[11], reinterpret_cast<uint32_t*>(tp_w));
    fill_xyz_f32(mt[12], mt[12], mt[12], reinterpret_cast<uint32_t*>(ip_w));
    cb_push_back(cb_rt, 1);
    cb_push_back(cb_tr, 1);
    cb_push_back(cb_invs, 1);

    for (uint32_t i = 0; i < tr_count; ++i) {
        scatter_xyz_f32(reinterpret_cast<const uint32_t*>(x_rm_base + i * 384),
                        reinterpret_cast<uint32_t*>(xp_w + i * 4096));
        scatter_m_f32(reinterpret_cast<const uint32_t*>(m_rm_base + i * 128),
                      reinterpret_cast<uint32_t*>(mp_w + i * 4096));
        if constexpr (NZ_BF16) {
            scatter_xyz_bf16(reinterpret_cast<const uint16_t*>(nz_rm_base + i * 192),
                             reinterpret_cast<float*>(np_w + i * 4096));
        } else {
            scatter_xyz_f32(reinterpret_cast<const uint32_t*>(nz_rm_base + i * 384),
                            reinterpret_cast<uint32_t*>(np_w + i * 4096));
        }
    }
    cb_push_back(cb_x, tr_count);
    cb_push_back(cb_m, tr_count);
    cb_push_back(cb_nz, tr_count);
}
