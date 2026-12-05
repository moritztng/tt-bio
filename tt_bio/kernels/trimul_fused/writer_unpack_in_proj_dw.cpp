// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Unpack db [K, 4H + Cz] (fp32/bf16) -> (dp_in [K, 2H], dg_in [K, 2H], dg_out [K, Cz]) writer.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dp_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t do_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t Ht = get_arg_val<uint32_t>(2);
    const uint32_t Czt = get_arg_val<uint32_t>(3);
    const uint32_t bank_split = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_id = 0;
    constexpr uint32_t GRAN = 4;
    constexpr auto dp_args = TensorAccessorArgs<0>();
    constexpr auto dg_args = TensorAccessorArgs<dp_args.next_compile_time_args_offset()>();
    constexpr auto do_args = TensorAccessorArgs<dg_args.next_compile_time_args_offset()>();

    const auto sdp = TensorAccessor(dp_args, dp_addr);
    const auto sdg = TensorAccessor(dg_args, dg_addr);
    const auto sdo = TensorAccessor(do_args, do_addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);

    const uint32_t two_Ht = 2 * Ht;
    const uint32_t four_Ht = 4 * Ht;
    const uint32_t W_cat = four_Ht + Czt;

    uint32_t t = first_tile;
    uint32_t r = t / W_cat;
    uint32_t c = t - r * W_cat;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_id, n);
        uint32_t src = get_read_ptr(cb_id);
        for (uint32_t k = 0; k < n; ++k) {
            if (c >= four_Ht) {
                noc_async_write_page(r * Czt + (c - four_Ht), sdo, src);
            } else if (bank_split) {
                const uint32_t q = c / Ht;
                const uint32_t cl = c - q * Ht;
                if (q == 0) {
                    noc_async_write_page(r * two_Ht + cl, sdp, src);
                } else if (q == 1) {
                    noc_async_write_page(r * two_Ht + cl, sdg, src);
                } else if (q == 2) {
                    noc_async_write_page(r * two_Ht + Ht + cl, sdp, src);
                } else {
                    noc_async_write_page(r * two_Ht + Ht + cl, sdg, src);
                }
            } else {
                if (c < two_Ht) {
                    noc_async_write_page(r * two_Ht + c, sdg, src);
                } else {
                    noc_async_write_page(r * two_Ht + (c - two_Ht), sdp, src);
                }
            }
            src += tile_bytes;
            if (++c == W_cat) {
                c = 0;
                ++r;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_id, n);
    }
    noc_async_write_barrier();
}
