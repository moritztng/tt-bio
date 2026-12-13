// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard backward reader (single-pass all-to-all L1 reduction):
// Each core owns one (b, ib, c_chunk) unit:
//   - Loads pi[b, 0..NT-1, ct_start..ct_end-1] (SUB_TILES = NT * KT_SUB tiles) ONCE into cb_pi_in.
//   - Loads pj[b, ib, ct_start..ct_end-1] (KT_SUB tiles) ONCE into cb_pjt.
//   - If MASKED: loads mask[b, 0..NT-1, 0] (NT tiles) ONCE into cb_m.
//   - Initializes cb_ones (1 bf16 tile of 1.0f).
//   - For il = 0..31 (i = ib * 32 + il):
//       * Copies row il of pj (masked by mask[b, i]) into row 0 of cb_pj[0..KT_SUB-1].
//       * Streams g[b, i, 0..NT-1, ct_start..ct_end-1] in KT_SUB-tile chunks into cb_g.
// Common args:
//   PACKED=1: [g_addr, xij_addr, (m_addr if MASKED)]
//   PACKED=0: [g_addr, pi_addr, pj_addr, (m_addr if MASKED)]
// Per-core args: [b, ib, ct_start].
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint16_t mul_bf16_f32_rne(uint16_t a16, float m_f32) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = static_cast<uint32_t>(a16) << 16;
    c.f *= m_f32;
    uint32_t u = c.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t N = get_compile_time_arg_val(2);
    constexpr uint32_t KT_SUB = get_compile_time_arg_val(3);

    constexpr auto g_args = TensorAccessorArgs<4>();
    const auto sg = TensorAccessor(g_args, get_common_arg_val<uint32_t>(0));
#if PACKED
    constexpr auto xij_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    const auto sxij = TensorAccessor(xij_args, get_common_arg_val<uint32_t>(1));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<xij_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(2));
#endif
#else
    constexpr auto pi_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto pj_args = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();
    const auto spi = TensorAccessor(pi_args, get_common_arg_val<uint32_t>(1));
    const auto spj = TensorAccessor(pj_args, get_common_arg_val<uint32_t>(2));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<pj_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
#endif
#endif

    const uint32_t b = get_arg_val<uint32_t>(0);
    const uint32_t ib = get_arg_val<uint32_t>(1);
    const uint32_t ct_start = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_g = 0;
    constexpr uint32_t cb_pi_in = 1;
    constexpr uint32_t cb_pj = 2;
    constexpr uint32_t cb_pjt = 3;
    constexpr uint32_t cb_m = 4;
    constexpr uint32_t cb_ones = 5;

    constexpr uint32_t SUB_TILES = NT * KT_SUB;
    constexpr uint32_t ROW_TILES = NT * KT;
    constexpr uint32_t FACE = 512;  // 16 x 16 bf16
    constexpr uint32_t PROW = 32;   // 16 bf16 = 32 bytes

    const uint32_t gs = get_tile_size(cb_g);
    const uint32_t bs = get_tile_size(cb_pi_in);

    // 1. Initialize cb_ones (1 bf16 tile of 1.0f).
    {
        cb_reserve_back(cb_ones, 1);
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
        cb_push_back(cb_ones, 1);
    }

    // 2. Load pi[b, 0..NT-1, ct_start..ct_start+KT_SUB-1], pj[b, ib, ct_start..], and mask[b, 0..NT-1].
    cb_reserve_back(cb_pi_in, SUB_TILES);
    uint32_t wi = get_write_ptr(cb_pi_in);
    for (uint32_t jt = 0; jt < NT; ++jt) {
#if PACKED
        const uint32_t row_base = (b * NT + jt) * (2 * KT) + ct_start;
        for (uint32_t ck = 0; ck < KT_SUB; ++ck, wi += bs) {
            noc_async_read_page(row_base + ck, sxij, wi);
        }
#else
        const uint32_t row_base = (b * NT + jt) * KT + ct_start;
        for (uint32_t ck = 0; ck < KT_SUB; ++ck, wi += bs) {
            noc_async_read_page(row_base + ck, spi, wi);
        }
#endif
    }

    cb_reserve_back(cb_pjt, KT_SUB);
    const uint32_t pt = get_write_ptr(cb_pjt);
    {
        uint32_t wp = pt;
#if PACKED
        const uint32_t pj_base = (b * NT + ib) * (2 * KT) + KT + ct_start;
        for (uint32_t ck = 0; ck < KT_SUB; ++ck, wp += bs) {
            noc_async_read_page(pj_base + ck, sxij, wp);
        }
#else
        const uint32_t pj_base = (b * NT + ib) * KT + ct_start;
        for (uint32_t ck = 0; ck < KT_SUB; ++ck, wp += bs) {
            noc_async_read_page(pj_base + ck, spj, wp);
        }
#endif
    }

#if MASKED
    cb_reserve_back(cb_m, NT);
    const uint32_t mt_base = get_write_ptr(cb_m);
    {
        uint32_t wm = mt_base;
        const uint32_t m_base = b * NT;
        for (uint32_t jt = 0; jt < NT; ++jt, wm += bs) {
            noc_async_read_page(m_base + jt, sm, wm);
        }
    }
#endif

    noc_async_read_barrier();
    invalidate_l1_cache();
#if MASKED
    cb_push_back(cb_m, NT);
#endif
    cb_push_back(cb_pi_in, SUB_TILES);

    // 3. Stream all 32 rows il = 0..31 of g[b, ib*32+il, 0..NT-1, ct_start..ct_start+KT_SUB-1].
    const uint32_t i0 = ib * 32;
    for (uint32_t il = 0; il < 32; ++il) {
        const uint32_t row_off = (il >> 4) * 2 * FACE + (il & 15) * PROW;
#if MASKED
        const uint32_t m_addr = mt_base + ib * bs + row_off;
        const uint16_t m16 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_addr);
        union {
            uint32_t u;
            float f;
        } mc;
        mc.u = static_cast<uint32_t>(m16) << 16;
        const float m_f32 = mc.f;
#endif
        cb_reserve_back(cb_pj, KT_SUB);
        uint32_t wj = get_write_ptr(cb_pj);
        for (uint32_t ck = 0; ck < KT_SUB; ++ck, wj += bs) {
            const uint32_t src = pt + ck * bs + row_off;
            volatile tt_l1_ptr uint32_t* s0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
            volatile tt_l1_ptr uint32_t* d0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wj);
#if MASKED
            if (m16 == 0x3f80u) {
                for (uint32_t q = 0; q < PROW / 4; ++q) {
                    d0[q] = s0[q];
                    d0[FACE / 4 + q] = s0[FACE / 4 + q];
                }
            } else if ((m16 & 0x7fffu) == 0u) {
                for (uint32_t q = 0; q < PROW / 4; ++q) {
                    d0[q] = 0u;
                    d0[FACE / 4 + q] = 0u;
                }
            } else {
                volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
                volatile tt_l1_ptr uint16_t* d16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(wj);
                for (uint32_t q = 0; q < 16; ++q) {
                    d16[q] = mul_bf16_f32_rne(s16[q], m_f32);
                    d16[FACE / 2 + q] = mul_bf16_f32_rne(s16[FACE / 2 + q], m_f32);
                }
            }
#else
            for (uint32_t q = 0; q < PROW / 4; ++q) {
                d0[q] = s0[q];
                d0[FACE / 4 + q] = s0[FACE / 4 + q];
            }
#endif
        }
        cb_push_back(cb_pj, KT_SUB);

        const uint32_t bi = b * N + i0 + il;
        const uint32_t g_row_base = bi * ROW_TILES + ct_start;
        for (uint32_t jt = 0; jt < NT; ++jt) {
            cb_reserve_back(cb_g, KT_SUB);
            uint32_t wg = get_write_ptr(cb_g);
            const uint32_t p0 = g_row_base + jt * KT;
            for (uint32_t ck = 0; ck < KT_SUB; ++ck, wg += gs) {
                noc_async_read_page(p0 + ck, sg, wg);
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, KT_SUB);
        }
    }
}
