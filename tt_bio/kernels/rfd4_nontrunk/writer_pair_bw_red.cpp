// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 per-core partial reducer writer (tt_bio/rfd4/nontrunk_fused.py):
//   Packs row 0 of each reduced group g in [0, num_groups) (num_groups <= 32) into row g
//   of a single Wt-tile fp32 TILE_LAYOUT output tensor ([B, C] for dBl/dGl, [C] for d_lnw),
//   zeroing unused rows [num_groups..31]. Eliminates all post-reduction reshapes!
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_bl_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_gl_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_lnw_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t which = get_arg_val<uint32_t>(0);       // 0=bl, 1=gl, 2=lnw
    const uint32_t num_groups = get_arg_val<uint32_t>(1);  // B (<= 32) or 1
    const uint32_t group_sz = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    if (num_groups == 0 || group_sz == 0) {
        return;
    }

    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr uint32_t cb_pack = tt::CBIndex::c_17;  // Wt fp32 tiles scratch in L1
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t addr = (which == 0) ? out_bl_addr : ((which == 1) ? out_gl_addr : out_lnw_addr);
    const auto so = TensorAccessor(o_args, addr);
    const uint32_t tb = get_tile_size(cb_out);

    if (num_groups == 1) {
        // Row 0 is already at row 0; zero rows 1..31 for clean TILE hygiene and write directly.
        cb_wait_front(cb_out, Wt);
        const uint32_t rd_base = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < Wt; ++j) {
            volatile tt_l1_ptr uint32_t* t =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd_base + j * tb);
            // Face 0 rows 1..15 (16..255), Face 1 rows 1..15 (272..511), Face 2 & 3 (512..1023)
            for (uint32_t k = 16; k < 256; ++k) t[k] = 0;
            for (uint32_t k = 272; k < 1024; ++k) t[k] = 0;
            noc_async_write_page(j, so, rd_base + j * tb);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, Wt);
        return;
    }

    // Pack row 0 of each group g into row g of cb_pack[0..Wt-1]
    cb_reserve_back(cb_pack, Wt);
    const uint32_t pack_base = get_write_ptr(cb_pack);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pack_base);
        const uint32_t n_words = Wt * 1024;
        for (uint32_t i = 0; i < n_words; ++i) {
            p[i] = 0;
        }
    }

    for (uint32_t g = 0; g < num_groups; ++g) {
        cb_wait_front(cb_out, Wt);
        const uint32_t rd_base = get_read_ptr(cb_out);
        const uint32_t face_row_off = ((g & 16) << 5) | ((g & 15) << 4);  // face0/2 row offset
        for (uint32_t j = 0; j < Wt; ++j) {
            const volatile tt_l1_ptr uint32_t* src =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rd_base + j * tb);
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pack_base + j * tb);
            // Cols 0..15 (face 0 -> face 0 or 2), Cols 16..31 (face 1 -> face 1 or 3)
            for (uint32_t c = 0; c < 16; ++c) {
                dst[face_row_off + c] = src[c];
                dst[face_row_off + 256 + c] = src[256 + c];
            }
        }
        cb_pop_front(cb_out, Wt);
    }

    for (uint32_t j = 0; j < Wt; ++j) {
        noc_async_write_page(j, so, pack_base + j * tb);
    }
    noc_async_write_barrier();
    cb_push_back(cb_pack, Wt);
    cb_pop_front(cb_pack, Wt);
}
