// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res whole-channel batched writer (tt_bio/bmm_res.py): drains K_WR whole channels (K_WR * MT * NT
// tiles) per noc_async_writes_flushed(). Supports BRES_ROT identically to writer.cpp.
//
// Common runtime args: out address. Per-core runtime args: first channel, channel count, core index.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t K_WR = get_compile_time_arg_val(2);
    constexpr uint32_t CH = MT * NT;
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<3>();
    const auto so = TensorAccessor(o_args, out_addr);
    const uint32_t to = get_tile_size(cb_out);

    for (uint32_t off = 0; off < count; off += K_WR) {
        const uint32_t kw = (count - off < K_WR) ? (count - off) : K_WR;
        const uint32_t n_tiles = kw * CH;
        cb_wait_front(cb_out, n_tiles);
        uint32_t rd = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
        for (uint32_t bi = 0; bi < kw; ++bi) {
            const uint32_t c = first + off + bi;
            const uint32_t base = c * CH;
#ifdef BRES_ROT
            const uint32_t rot = c % CH;
            for (uint32_t q = 0; q < CH; ++q, rd += to) {
                const uint32_t qr = q + rot;
                noc_async_write_page(base + (qr < CH ? qr : qr - CH), so, rd);
            }
#else
            for (uint32_t q = 0; q < CH; ++q, rd += to) {
                noc_async_write_page(base + q, so, rd);
            }
#endif
        }
#endif
        noc_async_writes_flushed();
        cb_pop_front(cb_out, n_tiles);
    }
    noc_async_write_barrier();
}
