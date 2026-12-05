// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight-resident 2D-multicast pair GEMM writer: scatters sub-block tiles from cb_out to DRAM.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Nt = get_compile_time_arg_val(0);
    constexpr uint32_t pn = get_compile_time_arg_val(1);
    constexpr uint32_t M_blk = get_compile_time_arg_val(2);
    constexpr uint32_t sub_h = get_compile_time_arg_val(3);
    constexpr uint32_t sub_w = get_compile_time_arg_val(4);
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t push_per_sub = get_compile_time_arg_val(6);
    constexpr auto y_args = TensorAccessorArgs<7>();

    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);

    const uint32_t n_start = get_arg_val<uint32_t>(0);
    const uint32_t m_blk_start = get_arg_val<uint32_t>(1);
    const uint32_t num_m_blks = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_out = 16;
    constexpr uint32_t out_tiles = M_blk * pn;
    constexpr uint32_t sub_tiles = sub_h * sub_w;

    const auto y_acc = TensorAccessor(y_args, y_addr, out_tile_bytes);

    uint32_t m_base = m_blk_start * M_blk;
    for (uint32_t mb = 0; mb < num_m_blks; ++mb) {
        if constexpr (push_per_sub == 0) {
            cb_wait_front(cb_out, out_tiles);
            uint32_t src = get_read_ptr(cb_out);
            for (uint32_t sm = 0; sm < M_blk; sm += sub_h) {
                for (uint32_t sn = 0; sn < pn; sn += sub_w) {
                    for (uint32_t sh = 0; sh < sub_h; ++sh) {
                        uint32_t row_base = (m_base + sm + sh) * Nt + n_start + sn;
                        for (uint32_t sw = 0; sw < sub_w; ++sw) {
                            noc_async_write_tile(row_base + sw, y_acc, src);
                            src += out_tile_bytes;
                        }
                    }
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, out_tiles);
        } else {
            for (uint32_t sm = 0; sm < M_blk; sm += sub_h) {
                for (uint32_t sn = 0; sn < pn; sn += sub_w) {
                    cb_wait_front(cb_out, sub_tiles);
                    uint32_t src = get_read_ptr(cb_out);
                    for (uint32_t sh = 0; sh < sub_h; ++sh) {
                        uint32_t row_base = (m_base + sm + sh) * Nt + n_start + sn;
                        for (uint32_t sw = 0; sw < sub_w; ++sw) {
                            noc_async_write_tile(row_base + sw, y_acc, src);
                            src += out_tile_bytes;
                        }
                    }
                    noc_async_writes_flushed();
                    cb_pop_front(cb_out, sub_tiles);
                }
            }
        }
        m_base += M_blk;
    }
    noc_async_write_barrier();
}
