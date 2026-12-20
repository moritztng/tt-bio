// Fused 120-core Atom SWA gated output + residual reader.
// Loads w_g[4,4] and w_o[4,4] once per core into L1, then streams row-tiles
// of (x, attn_in, ga, valid, ctx[h=0..3]) merging heads directly in NoC reads.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto x_args = TensorAccessorArgs<1>();
    constexpr auto ai_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto ga_args = TensorAccessorArgs<ai_args.next_compile_time_args_offset()>();
    constexpr auto val_args = TensorAccessorArgs<ga_args.next_compile_time_args_offset()>();
    constexpr auto ctx_args = TensorAccessorArgs<val_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<ctx_args.next_compile_time_args_offset()>();
    constexpr auto wo_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sai = TensorAccessor(ai_args, get_common_arg_val<uint32_t>(1));
    const auto sga = TensorAccessor(ga_args, get_common_arg_val<uint32_t>(2));
    const auto sval = TensorAccessor(val_args, get_common_arg_val<uint32_t>(3));
    const auto sctx = TensorAccessor(ctx_args, get_common_arg_val<uint32_t>(4));
    const auto swg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(5));
    const auto swo = TensorAccessor(wo_args, get_common_arg_val<uint32_t>(6));

    constexpr uint32_t DT = 4, WT = DT * DT;
    constexpr uint32_t cb_wg = 0, cb_wo = 1;
    constexpr uint32_t cb_x = 2, cb_ai = 3, cb_ga = 4, cb_val = 5, cb_ctx = 6;

    const uint32_t ts_wg = get_tile_size(cb_wg);
    const uint32_t ts_wo = get_tile_size(cb_wo);
    const uint32_t ts_x = get_tile_size(cb_x);
    const uint32_t ts_val = get_tile_size(cb_val);
    const uint32_t ts_ctx = get_tile_size(cb_ctx);

    // Load w_g[4,4] and w_o[4,4] once per core.
    cb_reserve_back(cb_wg, WT);
    cb_reserve_back(cb_wo, WT);
    uint32_t pg = get_write_ptr(cb_wg);
    uint32_t po = get_write_ptr(cb_wo);
    for (uint32_t t = 0; t < WT; ++t, pg += ts_wg, po += ts_wo) {
        noc_async_read_page(t, swg, pg);
        noc_async_read_page(t, swo, po);
    }
    noc_async_read_barrier();
    cb_push_back(cb_wg, WT);
    cb_push_back(cb_wo, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t g = r_first + i;
        const uint32_t base = g * DT;
        const uint32_t b = g / NT;
        const uint32_t n = g % NT;
        cb_reserve_back(cb_x, DT);
        cb_reserve_back(cb_ai, DT);
        cb_reserve_back(cb_ga, DT);
        cb_reserve_back(cb_val, 1);
        cb_reserve_back(cb_ctx, DT);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wai = get_write_ptr(cb_ai);
        uint32_t wga = get_write_ptr(cb_ga);
        uint32_t wctx = get_write_ptr(cb_ctx);
        for (uint32_t t = 0; t < DT; ++t, wx += ts_x, wai += ts_x, wga += ts_x, wctx += ts_ctx) {
            noc_async_read_page(base + t, sx, wx);
            noc_async_read_page(base + t, sai, wai);
            noc_async_read_page(base + t, sga, wga);
            // Head-merge directly from ctx[B, 4, NP, 32] (1 tile wide per head).
            noc_async_read_page((b * DT + t) * NT + n, sctx, wctx);
        }
        noc_async_read_page(g, sval, get_write_ptr(cb_val));
        noc_async_read_barrier();
        cb_push_back(cb_x, DT);
        cb_push_back(cb_ai, DT);
        cb_push_back(cb_ga, DT);
        cb_push_back(cb_val, 1);
        cb_push_back(cb_ctx, DT);
    }
}
