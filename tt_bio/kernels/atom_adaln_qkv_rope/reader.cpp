// SPDX-License-Identifier: Apache-2.0
// Fused 120-core Atom RMS-AdaLN + QKV matmul + QK-RMSNorm + 3D RoPE reader (RISCV_1 / NOC_1).
// Preloads resident w_qkv [4, 12] once per core, streams (x, ca, sa, cos, sin), and builds
// rot_half(q, k) in L1 from cb_qk_raw produced by compute (zero DRAM round-trip for qkv).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

static inline void make_rot_half_bf16(uint32_t src_addr, uint32_t dst_addr) {
    const tt_l1_ptr uint32_t* __restrict s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_addr);
    tt_l1_ptr uint32_t* __restrict d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst_addr);
    asm volatile("" ::: "memory");
    constexpr uint32_t SGN = 0x80008000u;
    for (uint32_t i = 0; i < 128; i += 4) {
        uint32_t a0 = s[i + 0], b0 = s[128 + i + 0], c0 = s[256 + i + 0], e0 = s[384 + i + 0];
        uint32_t a1 = s[i + 1], b1 = s[128 + i + 1], c1 = s[256 + i + 1], e1 = s[384 + i + 1];
        uint32_t a2 = s[i + 2], b2 = s[128 + i + 2], c2 = s[256 + i + 2], e2 = s[384 + i + 2];
        uint32_t a3 = s[i + 3], b3 = s[128 + i + 3], c3 = s[256 + i + 3], e3 = s[384 + i + 3];
        d[i + 0] = b0 ^ SGN; d[128 + i + 0] = a0; d[256 + i + 0] = e0 ^ SGN; d[384 + i + 0] = c0;
        d[i + 1] = b1 ^ SGN; d[128 + i + 1] = a1; d[256 + i + 1] = e1 ^ SGN; d[384 + i + 1] = c1;
        d[i + 2] = b2 ^ SGN; d[128 + i + 2] = a2; d[256 + i + 2] = e2 ^ SGN; d[384 + i + 2] = c2;
        d[i + 3] = b3 ^ SGN; d[128 + i + 3] = a3; d[256 + i + 3] = e3 ^ SGN; d[384 + i + 3] = c3;
    }
    asm volatile("" ::: "memory");
}

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t SCALER_A = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_A = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER_Q = get_compile_time_arg_val(3);
    constexpr uint32_t EPS_Q = get_compile_time_arg_val(4);
    constexpr uint32_t DT = H;          // 4
    constexpr uint32_t QK = 2 * H;      // 8
    constexpr uint32_t RS = 3 * H;      // 12
    constexpr uint32_t WT = DT * RS;    // 48

    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto ca_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sa_args = TensorAccessorArgs<ca_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<sa_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto sca = TensorAccessor(ca_args, get_common_arg_val<uint32_t>(1));
    const auto ssa = TensorAccessor(sa_args, get_common_arg_val<uint32_t>(2));
    const auto sw = TensorAccessor(w_args, get_common_arg_val<uint32_t>(3));
    const auto scos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(4));
    const auto ssin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(5));

    constexpr uint32_t cb_w = 0;
    constexpr uint32_t cb_x = 1, cb_ca = 2, cb_sa = 3;
    constexpr uint32_t cb_cos = 4, cb_sin = 5;
    constexpr uint32_t cb_scaler_a = 6, cb_eps_a = 7;
    constexpr uint32_t cb_scaler_q = 8, cb_eps_q = 9;
    constexpr uint32_t cb_qk_raw = 19, cb_rot = 20;

    const uint32_t ts_w = get_tile_size(cb_w);
    const uint32_t ts_x = get_tile_size(cb_x);

    // Constants first so compute can start as soon as activations arrive.
    generate_reduce_scaler(cb_scaler_a, SCALER_A);
    generate_reduce_scaler(cb_scaler_q, SCALER_Q);
    cb_reserve_back(cb_eps_a, 1);
    cb_reserve_back(cb_eps_q, 1);
    volatile tt_l1_ptr uint32_t* epa = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps_a));
    volatile tt_l1_ptr uint32_t* epq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_eps_q));
    for (uint32_t i = 0; i < 1024; ++i) {
        epa[i] = EPS_A;
        epq[i] = EPS_Q;
    }
    cb_push_back(cb_eps_a, 1);
    cb_push_back(cb_eps_q, 1);

    // Load resident w_qkv [4, 12] once into L1.
    cb_reserve_back(cb_w, WT);
    uint32_t pw = get_write_ptr(cb_w);
    for (uint32_t t = 0; t < WT; ++t, pw += ts_w) {
        noc_async_read_page(t, sw, pw);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t r = r_first + i;
        const uint32_t base = r * DT;
        cb_reserve_back(cb_x, DT);
        cb_reserve_back(cb_ca, DT);
        cb_reserve_back(cb_sa, DT);
        cb_reserve_back(cb_cos, 1);
        cb_reserve_back(cb_sin, 1);
        uint32_t wx = get_write_ptr(cb_x);
        uint32_t wca = get_write_ptr(cb_ca);
        uint32_t wsa = get_write_ptr(cb_sa);
        noc_async_read_page(r, scos, get_write_ptr(cb_cos));
        noc_async_read_page(r, ssin, get_write_ptr(cb_sin));
        for (uint32_t t = 0; t < DT; ++t, wx += ts_x, wca += ts_x, wsa += ts_x) {
            noc_async_read_page(base + t, sx, wx);
            noc_async_read_page(base + t, sca, wca);
            noc_async_read_page(base + t, ssa, wsa);
        }
        noc_async_read_barrier();
        cb_push_back(cb_cos, 1);
        cb_push_back(cb_sin, 1);
        cb_push_back(cb_x, DT);
        cb_push_back(cb_ca, DT);
        cb_push_back(cb_sa, DT);

        // Build rot_half(q, k) in L1 as soon as compute pushes cb_qk_raw.
        cb_wait_front(cb_qk_raw, QK);
        cb_reserve_back(cb_rot, QK);
        const uint32_t rq = get_read_ptr(cb_qk_raw);
        const uint32_t wr = get_write_ptr(cb_rot);
        for (uint32_t t = 0; t < QK; ++t) {
            make_rot_half_bf16(rq + t * ts_x, wr + t * ts_x);
        }
        cb_push_back(cb_rot, QK);
        cb_pop_front(cb_qk_raw, QK);
    }
}
