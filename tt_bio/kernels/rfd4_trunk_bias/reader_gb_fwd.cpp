// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_fwd reader (v2 symmetric all-to-all):
//   out_k[b, h, i, j] = (z[b, i, j, :] @ W[:, k*HV + h]) * rsqrt(mean(z^2) + eps) + mask_scaled[b, 0, i, j]
// Cooperative SPLIT_R groups with 8/8 GDDR6 bank-staggered K-tile rotation (matched on W and z)
// and incremental (b, ib, jb) indexing. Every core reads its R_PER = 32 / SPLIT_R rows (and cb_ms if MASKED).
// Common args: [z_addr, w_addr, (ms_addr if MASKED)].
// Per-core args: [u0, nunits, sr_idx, cid].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SPLIT_R = get_compile_time_arg_val(2);
    constexpr uint32_t ROWS = 2;
    constexpr uint32_t R_PER = 32 / SPLIT_R;
    constexpr uint32_t N_G = R_PER / ROWS;

    constexpr auto z_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto sz = TensorAccessor(z_args, get_common_arg_val<uint32_t>(0));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
#if MASKED
    constexpr auto ms_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto sms = TensorAccessor(ms_args, get_common_arg_val<uint32_t>(2));
#endif

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
    const uint32_t sr_idx = get_arg_val<uint32_t>(2);
    const uint32_t cid = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_w_raw = 0;
    constexpr uint32_t cb_z = 1;
    constexpr uint32_t cb_one = 2;
    constexpr uint32_t cb_ms = 5;

    const uint32_t ws = get_tile_size(cb_w_raw);
    const uint32_t zs = get_tile_size(cb_z);
    const uint32_t c_shift = cid % KT;

    // 1. Load W [C, H_tot] (KT tiles) ONCE, rotated by c_shift to match z bank stagger.
    cb_reserve_back(cb_w_raw, KT);
    uint32_t ww = get_write_ptr(cb_w_raw);
    {
        uint32_t cr = c_shift;
        for (uint32_t c = 0; c < KT; ++c, ww += ws) {
            noc_async_read_page(cr, sw, ww);
            if (++cr == KT) cr = 0;
        }
    }

    // 2. Fill cb_one (1 bf16 tile of 1.0f).
    cb_reserve_back(cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* p =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3f803f80u;
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_w_raw, KT);
    cb_push_back(cb_one, 1);

    // 3. Stream R_PER rows per (b, ib, jb) unit using incremental counters.
    const uint32_t N = NT * 32;
    const uint32_t ROW_TILES = NT * KT;
    const uint32_t r_off = sr_idx * R_PER;

    uint32_t b = u0 / (NT * NT);
    uint32_t rem = u0 - b * (NT * NT);
    uint32_t ib = rem / NT;
    uint32_t jb = rem - ib * NT;

    for (uint32_t ui = 0; ui < nunits; ++ui) {
#if MASKED
        cb_reserve_back(cb_ms, 1);
        noc_async_read_page((b * NT + ib) * NT + jb, sms, get_write_ptr(cb_ms));
#endif
        const uint32_t i0 = b * N + ib * 32 + r_off;
        for (uint32_t g = 0; g < N_G; ++g) {
            cb_reserve_back(cb_z, ROWS * KT);
            uint32_t wz = get_write_ptr(cb_z);
            for (uint32_t t = 0; t < ROWS; ++t) {
                const uint32_t base = (i0 + g * ROWS + t) * ROW_TILES + jb * KT;
                uint32_t cr = c_shift;
                for (uint32_t c = 0; c < KT; ++c, wz += zs) {
                    noc_async_read_page(base + cr, sz, wz);
                    if (++cr == KT) cr = 0;
                }
            }
            noc_async_read_barrier();
#if MASKED
            if (g == 0) {
                cb_push_back(cb_ms, 1);
            }
#endif
            cb_push_back(cb_z, ROWS * KT);
        }

        if (++jb == NT) {
            jb = 0;
            if (++ib == NT) {
                ib = 0;
                ++b;
            }
        }
    }
}
