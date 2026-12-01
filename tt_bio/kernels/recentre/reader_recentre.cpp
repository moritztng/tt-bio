// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// recentre reader. The work unit is (row tile r, head h): the head's PT o tiles into c_0 and its PT v tiles, a column
// window of the fused qkv projection, into c_2. The PT selector tiles go into c_1 once and stay.
// o tile (r, h, t) is page r * OW + h * PT + t; v tile is page r * ZW + v_off + h * PT + t. With GATE the gate's
// PT tiles go into c_3: page r * GW + g_off + h * PT + t (GW = OW, g_off 0 for a separate gate; the qkv row
// width and the gate's column offset when the gate is read in place from the fused projection, apb_qkvg).
//
// IMPORTANT: use the api/-prefixed include path (bare dataflow_api.h is a known device-wedge cause in this codebase).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t v_off = get_common_arg_val<uint32_t>(2);
    const uint32_t s_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t g_off = get_common_arg_val<uint32_t>(5);
    const uint32_t first_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);

    constexpr uint32_t PT = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t ZW = get_compile_time_arg_val(2);
    constexpr bool GATE = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t GW = get_compile_time_arg_val(4);
    constexpr uint32_t OW = H * PT;
    constexpr auto o_args = TensorAccessorArgs<5>();
    constexpr auto z_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    const auto so = TensorAccessor(o_args, o_addr);
    const auto sz = TensorAccessor(z_args, z_addr);
    const auto ss = TensorAccessor(s_args, s_addr);
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const auto sg = TensorAccessor(g_args, g_addr);

    constexpr uint32_t cb_o = 0, cb_s = 1, cb_v = 2, cb_g = 3;
    const uint32_t tile_o = get_tile_size(cb_o), tile_v = get_tile_size(cb_v), tile_s = get_tile_size(cb_s);
    const uint32_t tile_g = GATE ? get_tile_size(cb_g) : 0;

    cb_reserve_back(cb_s, PT);
    uint32_t ws = get_write_ptr(cb_s);
    for (uint32_t t = 0; t < PT; ++t, ws += tile_s) noc_async_read_page(t, ss, ws);
    noc_async_read_barrier();
    cb_push_back(cb_s, PT);

    for (uint32_t u = first_unit; u < first_unit + num_units; ++u) {
        const uint32_t r = u / H, h = u % H;
        cb_reserve_back(cb_o, PT);
        cb_reserve_back(cb_v, PT);
        uint32_t wo = get_write_ptr(cb_o), wv = get_write_ptr(cb_v), wg = 0;
        if constexpr (GATE) {
            cb_reserve_back(cb_g, PT);
            wg = get_write_ptr(cb_g);
        }
        for (uint32_t t = 0; t < PT; ++t) {
            noc_async_read_page(r * OW + h * PT + t, so, wo);
            noc_async_read_page(r * ZW + v_off + h * PT + t, sz, wv);
            if constexpr (GATE) {
                noc_async_read_page(r * GW + g_off + h * PT + t, sg, wg);
                wg += tile_g;
            }
            wo += tile_o;
            wv += tile_v;
        }
        noc_async_read_barrier();
        cb_push_back(cb_o, PT);
        cb_push_back(cb_v, PT);
        if constexpr (GATE) cb_push_back(cb_g, PT);
    }
}
