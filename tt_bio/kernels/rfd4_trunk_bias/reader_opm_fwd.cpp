// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pair_outer_hadamard forward reader:
//   out[b, i, j, c] = (pi[b, j, c] * mask[b, j]) * (pj[b, i, c] * mask[b, i])
// Supports arbitrary C (e.g. 384 -> KT=12, NT=8 -> 96 tiles/batch), PACKED xij [B, N, 2*C]
// or separate pi, pj [B, N, C], and optional mask [B, N, 1].
// Common args:
//   PACKED=1: [xij_addr, (m_addr if MASKED)]
//   PACKED=0: [pi_addr, pj_addr, (m_addr if MASKED)]
// Per-core args: [row0, nrows] where bi = b * N + i (rows stay within one batch b or reload on b change).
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

#if PACKED
    constexpr auto xij_args = TensorAccessorArgs<3>();
    const auto sxij = TensorAccessor(xij_args, get_common_arg_val<uint32_t>(0));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<xij_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(1));
#endif
#else
    constexpr auto pi_args = TensorAccessorArgs<3>();
    constexpr auto pj_args = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();
    const auto spi = TensorAccessor(pi_args, get_common_arg_val<uint32_t>(0));
    const auto spj = TensorAccessor(pj_args, get_common_arg_val<uint32_t>(1));
#if MASKED
    constexpr auto m_args = TensorAccessorArgs<pj_args.next_compile_time_args_offset()>();
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(2));
#endif
#endif

    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t nrows = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_pi_in = 0;  // NT * KT tiles (raw if MASKED, else ready)
    constexpr uint32_t cb_pj = 1;     // KT tiles (row 0 = pj[b, i, :] * mask[b, i])
    constexpr uint32_t cb_pjt = 2;    // KT tiles scratch for 32-row block of pj
    constexpr uint32_t cb_m = 3;      // NT tiles of mask[b, 0..NT-1, 0]

    constexpr uint32_t ROW_TILES = NT * KT;
    constexpr uint32_t FACE = 512;  // 16 x 16 bf16
    constexpr uint32_t PROW = 32;   // 16 bf16 = 32 bytes

    const uint32_t bs = get_tile_size(cb_pi_in);

    cb_reserve_back(cb_pjt, KT);
    const uint32_t pt = get_write_ptr(cb_pjt);
#if MASKED
    uint32_t mt_base = 0;
#endif

    uint32_t pblk = 0xFFFFFFFFu;
    uint32_t cur_b = 0xFFFFFFFFu;

    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t bi = row0 + r;
        const uint32_t b = bi / N;
        if (b != cur_b) {
            cb_reserve_back(cb_pi_in, ROW_TILES);
            uint32_t wi = get_write_ptr(cb_pi_in);
#if PACKED
            const uint32_t xij_b_base = b * NT * (2 * KT);
            for (uint32_t jt = 0; jt < NT; ++jt) {
                const uint32_t row_base = xij_b_base + jt * (2 * KT);
                for (uint32_t ct = 0; ct < KT; ++ct, wi += bs) {
                    noc_async_read_page(row_base + ct, sxij, wi);
                }
            }
#else
            const uint32_t pi_base = b * ROW_TILES;
            for (uint32_t t = 0; t < ROW_TILES; ++t, wi += bs) {
                noc_async_read_page(pi_base + t, spi, wi);
            }
#endif
#if MASKED
            cb_reserve_back(cb_m, NT);
            mt_base = get_write_ptr(cb_m);
            uint32_t wm = mt_base;
            const uint32_t m_base = b * NT;
            for (uint32_t jt = 0; jt < NT; ++jt, wm += bs) {
                noc_async_read_page(m_base + jt, sm, wm);
            }
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
#if MASKED
            cb_push_back(cb_m, NT);
#endif
            cb_push_back(cb_pi_in, ROW_TILES);
            cur_b = b;
        }

        const uint32_t blk = bi / 32;
        if (blk != pblk) {
            uint32_t wp = pt;
#if PACKED
            const uint32_t pj_base = blk * (2 * KT) + KT;
            for (uint32_t ct = 0; ct < KT; ++ct, wp += bs) {
                noc_async_read_page(pj_base + ct, sxij, wp);
            }
#else
            const uint32_t pj_base = blk * KT;
            for (uint32_t ct = 0; ct < KT; ++ct, wp += bs) {
                noc_async_read_page(pj_base + ct, spj, wp);
            }
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
            pblk = blk;
        }

        const uint32_t r_in_tile = bi % 32;
        const uint32_t row_off = (r_in_tile >> 4) * 2 * FACE + (r_in_tile & 15) * PROW;

#if MASKED
        const uint32_t ib = (bi % N) / 32;
        const uint32_t m_addr = mt_base + ib * bs + row_off;
        const uint16_t m16 = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(m_addr);
        union {
            uint32_t u;
            float f;
        } mc;
        mc.u = static_cast<uint32_t>(m16) << 16;
        const float m_f32 = mc.f;
#endif

        cb_reserve_back(cb_pj, KT);
        uint32_t wj = get_write_ptr(cb_pj);
        for (uint32_t ct = 0; ct < KT; ++ct, wj += bs) {
            const uint32_t src = pt + ct * bs + row_off;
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
        cb_push_back(cb_pj, KT);
    }
}
