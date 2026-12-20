// Fused Atom SWA QK-RMSNorm + 3D RoPE + head-split reader v2 (pipelined row-block reads, zero per-tile barriers).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

static inline void make_rot_half_bf16(uint32_t src_addr, uint32_t dst_addr) {
    const volatile tt_l1_ptr uint32_t* s = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(src_addr);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    for (uint32_t i = 0; i < 128; ++i) {
        d[i]       = s[128 + i] ^ 0x80008000u;
        d[128 + i] = s[i];
        d[256 + i] = s[384 + i] ^ 0x80008000u;
        d[384 + i] = s[256 + i];
    }
}

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER = get_compile_time_arg_val(1);
    constexpr uint32_t EPS = get_compile_time_arg_val(2);
    constexpr uint32_t RS = 3 * H;
    constexpr uint32_t QK = 2 * H;
    constexpr uint32_t cb_x = 0, cb_rot = 1, cb_cos = 2, cb_sin = 3, cb_v = 4, cb_scaler = 5, cb_eps = 6;
    constexpr auto qkv_args = TensorAccessorArgs<3>();
    constexpr auto cos_args = TensorAccessorArgs<qkv_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const auto s_qkv = TensorAccessor(qkv_args, get_common_arg_val<uint32_t>(0));
    const auto s_cos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1));
    const auto s_sin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2));
    if (r_count == 0) {
        return;
    }
    const uint32_t ts = get_tile_size(cb_x);
    generate_reduce_scaler(cb_scaler, SCALER);
    cb_reserve_back(cb_eps, 1);
    volatile tt_l1_ptr uint32_t* ep = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps));
    for (uint32_t i = 0; i < 1024; ++i) {
        ep[i] = EPS;
    }
    cb_push_back(cb_eps, 1);

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t r = r_first + i;
        const uint32_t base = r * RS;
        cb_reserve_back(cb_cos, 1);
        cb_reserve_back(cb_sin, 1);
        cb_reserve_back(cb_x, QK);
        cb_reserve_back(cb_v, H);
        const uint32_t wx0 = get_write_ptr(cb_x);
        noc_async_read_page(r, s_cos, get_write_ptr(cb_cos));
        noc_async_read_page(r, s_sin, get_write_ptr(cb_sin));
        uint32_t wx = wx0;
        for (uint32_t t = 0; t < QK; ++t, wx += ts) {
            noc_async_read_page(base + t, s_qkv, wx);
        }
        uint32_t wv = get_write_ptr(cb_v);
        for (uint32_t h = 0; h < H; ++h, wv += ts) {
            noc_async_read_page(base + QK + h, s_qkv, wv);
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, 1);
        cb_push_back(cb_sin, 1);
        cb_push_back(cb_v, H);
        cb_reserve_back(cb_rot, QK);
        const uint32_t wr0 = get_write_ptr(cb_rot);
        for (uint32_t t = 0; t < QK; ++t) {
            make_rot_half_bf16(wx0 + t * ts, wr0 + t * ts);
        }
        cb_push_back(cb_rot, QK);
        cb_push_back(cb_x, QK);
    }
}
