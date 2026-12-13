// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pack (p_in [K, 2H], g_in [K, 2H], g_out [K, Cz]) -> w_cat [K, 4H + Cz] in gp_roles() order.
// Reader fetches tiles from p_in / g_in / g_out into c_0; writer streams contiguously to w_cat.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t p_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    const uint32_t Ht = get_arg_val<uint32_t>(2);
    const uint32_t Czt = get_arg_val<uint32_t>(3);
    const uint32_t bank_split = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_id = 0;
    constexpr uint32_t GRAN = 4;
    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    const auto sp = TensorAccessor(p_args, p_addr);
    const auto sg = TensorAccessor(g_args, g_addr);
    const auto so = TensorAccessor(o_args, o_addr);
    const uint32_t tile_bytes = get_tile_size(cb_id);

    const uint32_t two_Ht = 2 * Ht;
    const uint32_t four_Ht = 4 * Ht;
    const uint32_t W_cat = four_Ht + Czt;

    uint32_t t = first_tile;
    uint32_t r = t / W_cat;
    uint32_t c = t - r * W_cat;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_reserve_back(cb_id, n);
        uint32_t dst = get_write_ptr(cb_id);
        for (uint32_t k = 0; k < n; ++k) {
            if (c >= four_Ht) {
                noc_async_read_page(r * Czt + (c - four_Ht), so, dst);
            } else if (bank_split) {
                const uint32_t q = c / Ht;
                const uint32_t cl = c - q * Ht;
                if (q == 0) {
                    noc_async_read_page(r * two_Ht + cl, sp, dst);
                } else if (q == 1) {
                    noc_async_read_page(r * two_Ht + cl, sg, dst);
                } else if (q == 2) {
                    noc_async_read_page(r * two_Ht + Ht + cl, sp, dst);
                } else {
                    noc_async_read_page(r * two_Ht + Ht + cl, sg, dst);
                }
            } else {
                if (c < two_Ht) {
                    noc_async_read_page(r * two_Ht + c, sg, dst);
                } else {
                    noc_async_read_page(r * two_Ht + (c - two_Ht), sp, dst);
                }
            }
            dst += tile_bytes;
            if (++c == W_cat) {
                c = 0;
                ++r;
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_id, n);
    }
}
