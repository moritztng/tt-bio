// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_bw single-pass reader (v2):
// Units are sub-blocks (b, ib, jb, sr) where sr in [0, SPLIT_R) owns R_PER = 32 / SPLIT_R rows of ib.
//   - 8/8 GDDR6 bank-staggered K-tile rotation (c_shift = cid % KT, matched on W, Z, dZ, and dW send).
//   - Pre-zeros padding rows h = H_TOT..31 across all 4 cb_ghj slots ONCE at startup.
//   - Incremental (b, ib, jb, sr) counters (zero RISC-V div/mod in the unit loop).
// Common args: [z_addr, w_addr, g0_addr, (g1_addr if N_OUT=2)].
// Per-core args: [u0, nunits, cid].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t HV = get_compile_time_arg_val(2);
    constexpr uint32_t H_TOT = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_R = get_compile_time_arg_val(4);
    constexpr uint32_t R_PER = 32 / SPLIT_R;

    constexpr auto z_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto g0_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto sg0 = TensorAccessor(g0_args, get_common_arg_val<uint32_t>(2));
#if N_OUT == 2
    constexpr auto g1_args = TensorAccessorArgs<g0_args.next_compile_time_args_offset()>();
    const auto sg1 = TensorAccessor(g1_args, get_common_arg_val<uint32_t>(3));
#endif

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t cid = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_w = 0;
    constexpr uint32_t cb_z = 1;
    constexpr uint32_t cb_one = 2;
    constexpr uint32_t cb_ghj = 3;   // 4 bf16 tiles
    constexpr uint32_t cb_gbuf = 4;  // reader-only L1 scratch (H_TOT bf16 tiles)

    constexpr uint32_t FACE = 512;   // 16 x 16 bf16 bytes
    constexpr uint32_t PROW = 32;    // 16 bf16 = 32 bytes = 8 uint32 words

    const uint32_t bs = get_tile_size(cb_w);
    const uint32_t zs = get_tile_size(cb_z);
    const uint32_t c_shift = cid % KT;

    // 1. Load W [C, H_tot] (KT tiles) ONCE, rotated by c_shift + fill cb_one.
    cb_reserve_back(cb_w, KT);
    uint32_t ww = get_write_ptr(cb_w);
    {
        uint32_t cr = c_shift;
        for (uint32_t c = 0; c < KT; ++c, ww += bs) {
            noc_async_read_page(cr, sw, ww);
            if (++cr == KT) cr = 0;
        }
    }
    cb_reserve_back(cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }

    // Pre-zero padding head rows [H_TOT, 32) across all 4 slots of cb_ghj ONCE while W loads.
    if constexpr (H_TOT < 32) {
        const uint32_t ghj_base = get_write_ptr(cb_ghj);
        for (uint32_t slot = 0; slot < 4; ++slot) {
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ghj_base + slot * bs);
            for (uint32_t h = H_TOT; h < 32; ++h) {
                const uint32_t dst_off = ((h >> 4) * 2 * FACE + (h & 15) * PROW) / 4;
                for (uint32_t q = 0; q < 8; ++q) {
                    d[dst_off + q] = 0u;
                    d[dst_off + 128 + q] = 0u;
                }
            }
        }
    }

    noc_async_read_barrier();
    cb_push_back(cb_w, KT);
    cb_push_back(cb_one, 1);

    cb_reserve_back(cb_gbuf, H_TOT);
    const uint32_t gbuf_base = get_write_ptr(cb_gbuf);

    const uint32_t N = NT * 32;
    const uint32_t ROW_TILES = NT * KT;
    const uint32_t UNITS_PER_B = NT * NT * SPLIT_R;

    // Initial (b, ib, jb, sr) via one division; incremental thereafter.
    uint32_t b = u0 / UNITS_PER_B;
    uint32_t rem = u0 - b * UNITS_PER_B;
    uint32_t ib = rem / (NT * SPLIT_R);
    rem -= ib * (NT * SPLIT_R);
    uint32_t jb = rem / SPLIT_R;
    uint32_t sr = rem - jb * SPLIT_R;

    uint32_t cached_bij = 0xFFFFFFFFu;

    for (uint32_t ui = 0; ui < nunits; ++ui) {
        const uint32_t bij = (b * NT + ib) * NT + jb;
        if (bij != cached_bij) {
            uint32_t wg = gbuf_base;
            for (uint32_t h = 0; h < HV; ++h, wg += bs) {
                noc_async_read_page(((b * HV + h) * NT + ib) * NT + jb, sg0, wg);
            }
#if N_OUT == 2
            for (uint32_t h = 0; h < HV; ++h, wg += bs) {
                noc_async_read_page(((b * HV + h) * NT + ib) * NT + jb, sg1, wg);
            }
#endif
            noc_async_read_barrier();
            invalidate_l1_cache();
            cached_bij = bij;
        }

        const uint32_t il_start = sr * R_PER;
        const uint32_t i0 = b * N + ib * 32;

        for (uint32_t r = 0; r < R_PER; ++r) {
            const uint32_t il = il_start + r;
            const uint32_t row_off = (il >> 4) * 2 * FACE + (il & 15) * PROW;

            // Issue bank-staggered z read first so NoC overlaps with G_hj assembly on RISC-V.
            cb_reserve_back(cb_z, KT);
            uint32_t wz = get_write_ptr(cb_z);
            const uint32_t z_base = (i0 + il) * ROW_TILES + jb * KT;
            uint32_t cr = c_shift;
            for (uint32_t c = 0; c < KT; ++c, wz += zs) {
                noc_async_read_page(z_base + cr, sz, wz);
                if (++cr == KT) cr = 0;
            }

            // Assemble G_hj [32, 32] in exact bf16 TILE layout (h >= H_TOT already zeroed!).
            cb_reserve_back(cb_ghj, 1);
            volatile tt_l1_ptr uint32_t* d =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ghj));
            for (uint32_t h = 0; h < H_TOT; ++h) {
                const uint32_t dst_off = ((h >> 4) * 2 * FACE + (h & 15) * PROW) / 4;
                volatile tt_l1_ptr uint32_t* s =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gbuf_base + h * bs + row_off);
                for (uint32_t q = 0; q < 8; ++q) {
                    d[dst_off + q] = s[q];
                    d[dst_off + 128 + q] = s[128 + q];
                }
            }
            cb_push_back(cb_ghj, 1);

            noc_async_read_barrier();
            cb_push_back(cb_z, KT);
        }

        if (++sr == SPLIT_R) {
            sr = 0;
            if (++jb == NT) {
                jb = 0;
                if (++ib == NT) {
                    ib = 0;
                    ++b;
                }
            }
        }
    }
}
