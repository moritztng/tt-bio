// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_attn row-streamed forward writer (v2, tt_bio/rfd4/attn_fused.py):
// Writes O_r (Dt tiles) directly into [B, N, H*D] (or [B, H, N, D]) as each query tile-row finishes.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t Qt = get_compile_time_arg_val(3);
    constexpr uint32_t layout_bnhd = get_compile_time_arg_val(4);

    constexpr auto out_args = TensorAccessorArgs<5>();
    const auto out_acc = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));

    const uint32_t u_start = get_arg_val<uint32_t>(0);
    const uint32_t u_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_o = tt::CBIndex::c_16;
    const uint32_t tb_o = get_tile_size(cb_o);

    constexpr uint32_t nq_chunks = (Nt + Qt - 1) / Qt;
    constexpr uint32_t hd_tiles = H * Dt;
    constexpr uint32_t col_tiles = Nt * Dt;

    for (uint32_t u = u_start; u < u_start + u_count; ++u) {
        const uint32_t qc = u % nq_chunks;
        const uint32_t bh = u / nq_chunks;
        const uint32_t h = bh % H;
        const uint32_t b = bh / H;
        const uint32_t r0 = qc * Qt;
        const uint32_t q_len = (r0 + Qt <= Nt) ? Qt : (Nt - r0);
        const uint32_t b_row_base = b * Nt;
        const uint32_t h_col = h * Dt;
        const uint32_t bh_base = bh * col_tiles;

        for (uint32_t r = 0; r < q_len; ++r) {
            cb_wait_front(cb_o, Dt);
            uint32_t ro = get_read_ptr(cb_o);
            const uint32_t rr = r0 + r;
            if constexpr (layout_bnhd) {
                const uint32_t row_off = (b_row_base + rr) * hd_tiles + h_col;
                for (uint32_t d = 0; d < Dt; ++d, ro += tb_o) {
                    noc_async_write_page(row_off + d, out_acc, ro);
                }
            } else {
                const uint32_t row_off = bh_base + rr * Dt;
                for (uint32_t d = 0; d < Dt; ++d, ro += tb_o) {
                    noc_async_write_page(row_off + d, out_acc, ro);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_o, Dt);
        }
    }
    noc_async_write_barrier();
}
