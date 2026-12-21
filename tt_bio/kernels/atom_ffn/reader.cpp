// Fused 120-core Atom SWA FFN + RMS-AdaLN + gated residual reader.
// Loads w1[4,8], w2[4,8], w_down[8,4] once per core into L1, then streams row-tiles (x, cf, sf, gf).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t SCALER = get_compile_time_arg_val(0);
    constexpr uint32_t EPS = get_compile_time_arg_val(1);
    constexpr auto x_args = TensorAccessorArgs<2>();
    constexpr auto cf_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sf_args = TensorAccessorArgs<cf_args.next_compile_time_args_offset()>();
    constexpr auto gf_args = TensorAccessorArgs<sf_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<gf_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();
    constexpr auto wd_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto scf = TensorAccessor(cf_args, get_common_arg_val<uint32_t>(1));
    const auto ssf = TensorAccessor(sf_args, get_common_arg_val<uint32_t>(2));
    const auto sgf = TensorAccessor(gf_args, get_common_arg_val<uint32_t>(3));
    const auto sw1 = TensorAccessor(w1_args, get_common_arg_val<uint32_t>(4));
    const auto sw2 = TensorAccessor(w2_args, get_common_arg_val<uint32_t>(5));
    const auto swd = TensorAccessor(wd_args, get_common_arg_val<uint32_t>(6));

    constexpr uint32_t DT = 4, HT = 8, WT = DT * HT;
    constexpr uint32_t cb_w1 = 0, cb_w2 = 1, cb_wd = 2;
    constexpr uint32_t cb_x = 3, cb_cf = 4, cb_sf = 5, cb_gf = 6;
    constexpr uint32_t cb_scaler = 7, cb_eps = 8;

    const uint32_t ts_w1 = get_tile_size(cb_w1);
    const uint32_t ts_w2 = get_tile_size(cb_w2);
    const uint32_t ts_wd = get_tile_size(cb_wd);
    const uint32_t ts_x = get_tile_size(cb_x);

    // Push scaler + eps first so compute can start preparing constants.
    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) {
        ep[i] = EPS;
    }
    cb_push_back(cb_eps, 1);

    // Load all 3 weight matrices once into L1 in a single barrier.
    cb_reserve_back(cb_w1, WT);
    cb_reserve_back(cb_w2, WT);
    cb_reserve_back(cb_wd, WT);
    uint32_t p1 = get_write_ptr(cb_w1);
    uint32_t p2 = get_write_ptr(cb_w2);
    uint32_t pd = get_write_ptr(cb_wd);
    for (uint32_t t = 0; t < WT; ++t, p1 += ts_w1, p2 += ts_w2, pd += ts_wd) {
        noc_async_read_page(t, sw1, p1);
        noc_async_read_page(t, sw2, p2);
        noc_async_read_page(t, swd, pd);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w1, WT);
    cb_push_back(cb_w2, WT);
    cb_push_back(cb_wd, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t base = (r_first + i) * DT;
        cb_reserve_back(cb_x, DT);
        cb_reserve_back(cb_cf, DT);
        cb_reserve_back(cb_sf, DT);
        cb_reserve_back(cb_gf, DT);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wcf = get_write_ptr(cb_cf);
        uint32_t wsf = get_write_ptr(cb_sf);
        uint32_t wgf = get_write_ptr(cb_gf);
        for (uint32_t t = 0; t < DT; ++t, wx += ts_x, wcf += ts_x, wsf += ts_x, wgf += ts_x) {
            noc_async_read_page(base + t, sx, wx);
            noc_async_read_page(base + t, scf, wcf);
            noc_async_read_page(base + t, ssf, wsf);
            noc_async_read_page(base + t, sgf, wgf);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, DT);
        cb_push_back(cb_cf, DT);
        cb_push_back(cb_sf, DT);
        cb_push_back(cb_gf, DT);
    }
}
