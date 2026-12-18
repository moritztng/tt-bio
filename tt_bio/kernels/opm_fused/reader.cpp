// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_fused reader (tt_bio/opm_fused.py):
//   1. Core (0,0) reads W_o [32*KT] and bias_rep [KT] once from DRAM and 2D-multicasts to the whole grid.
//   2. Each core reads its assigned j-group of b: njt * 32 * ST tiles into cb_b (resident in L1).
//   3. Streams a[i] and z_in[i, jt] 1 unit ahead, and shares the in-L1 opm_relayout (c = 16..31 on NOC 0)
//      in parallel with Writer (c = 0..15 on NOC 1).
#include "api/dataflow/dataflow_api.h"
#include "../common/weight_mcast.hpp"

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr uint32_t JT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr bool HAS_RESID = get_compile_time_arg_val(3);
    constexpr uint32_t R_PACE = get_compile_time_arg_val(4);
    constexpr bool MCAST = get_compile_time_arg_val(5);

    constexpr auto a_args = TensorAccessorArgs<6>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t jt0 = get_arg_val<uint32_t>(0);
    const uint32_t njt = get_arg_val<uint32_t>(1);
    const uint32_t u0 = get_arg_val<uint32_t>(2);
    const uint32_t nu = get_arg_val<uint32_t>(3);
    const uint32_t rot = get_arg_val<uint32_t>(4);
    const uint32_t is_sender = get_arg_val<uint32_t>(5);

    constexpr uint32_t cb_w = tt::CBIndex::c_0;
    constexpr uint32_t cb_bias = tt::CBIndex::c_1;
    constexpr uint32_t cb_b = tt::CBIndex::c_2;
    constexpr uint32_t cb_a = tt::CBIndex::c_3;
    constexpr uint32_t cb_z = tt::CBIndex::c_4;
    constexpr uint32_t cb_sync = tt::CBIndex::c_26;
    constexpr uint32_t cb_done = tt::CBIndex::c_27;
    constexpr uint32_t TB = 2048;
    constexpr uint32_t FACE_BYTES = 512;
    constexpr uint32_t ROW_BYTES = 32;
    constexpr uint32_t FACE_H = 16;
    constexpr uint32_t TILES = 32;
    constexpr uint32_t W_TILES = 32 * KT;

    const auto aa = TensorAccessor(a_args, a_addr);
    const auto ab = TensorAccessor(b_args, b_addr);
    const auto aw = TensorAccessor(w_args, w_addr);
    const auto abias = TensorAccessor(bias_args, bias_addr);
    const auto az = TensorAccessor(z_args, z_addr);

    cb_reserve_back(cb_w, W_TILES);
    cb_reserve_back(cb_bias, KT);
    const uint32_t w_ptr = get_write_ptr(cb_w);
    const uint32_t bias_ptr = get_write_ptr(cb_bias);

    if constexpr (MCAST) {
        if (is_sender) {
            for (uint32_t t = 0; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * TB);
            for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, abias, bias_ptr + t * TB);
            noc_async_read_barrier();
            const uint32_t addrs[2] = {w_ptr, bias_ptr};
            const uint32_t bytes[2] = {W_TILES * TB, KT * TB};
            weight_mcast::send<5>(addrs, bytes, 2);
        } else {
            weight_mcast::receive<5>();
        }
    } else {
        for (uint32_t t = 0; t < W_TILES; ++t) noc_async_read_page(t, aw, w_ptr + t * TB);
        for (uint32_t t = 0; t < KT; ++t) noc_async_read_page(t, abias, bias_ptr + t * TB);
        noc_async_read_barrier();
    }
    cb_push_back(cb_w, W_TILES);
    cb_push_back(cb_bias, KT);

    if (nu == 0 || njt == 0) {
        return;
    }

    const uint32_t b_tiles = njt * 32 * ST;
    const uint32_t b_base_page = jt0 * 32 * ST;
    cb_reserve_back(cb_b, b_tiles);
    uint32_t b_dst = get_write_ptr(cb_b);
    uint32_t inflight = 0;
    for (uint32_t t = 0; t < b_tiles; ++t, b_dst += TB) {
        noc_async_read_page(b_base_page + t, ab, b_dst);
        if constexpr (R_PACE > 0) {
            if (++inflight == R_PACE) {
                noc_async_read_barrier();
                inflight = 0;
            }
        }
    }
    if (inflight > 0 || R_PACE == 0) noc_async_read_barrier();
    cb_push_back(cb_b, b_tiles);

    uint32_t prev_i = 0xFFFFFFFFu;
    auto push_unit = [&](uint32_t k) {
        const uint32_t kr = k + rot;
        const uint32_t u = u0 + (kr >= nu ? kr - nu : kr);
        const uint32_t i = u / njt;
        const uint32_t jt = jt0 + (u % njt);
        if (i != prev_i) {
            prev_i = i;
            cb_reserve_back(cb_a, ST);
            uint32_t dst = get_write_ptr(cb_a);
            const uint32_t a_base = i * ST;
            for (uint32_t st = 0; st < ST; ++st, dst += TB) noc_async_read_page(a_base + st, aa, dst);
            noc_async_read_barrier();
            cb_push_back(cb_a, ST);
        }
        if constexpr (HAS_RESID) {
            cb_reserve_back(cb_z, KT);
            uint32_t dst = get_write_ptr(cb_z);
            const uint32_t z_base = (i * JT + jt) * KT;
            for (uint32_t kt = 0; kt < KT; ++kt, dst += TB) noc_async_read_page(z_base + kt, az, dst);
            noc_async_read_barrier();
            cb_push_back(cb_z, KT);
        }
    };

    // Prefetch unit 0 and unit 1 so Compute Stage 1(k+1) never waits on Reader's relayout half.
    push_unit(0);
    if (nu > 1) push_unit(1);

    for (uint32_t k = 0; k < nu; ++k) {
        cb_wait_front(cb_sync, 1);
        volatile tt_l1_ptr uint32_t* msg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_sync));
        const uint32_t base = msg[0];
        const uint32_t out = msg[1];
        cb_pop_front(cb_sync, 1);

        // Copy second half of relayout (c = 16..31) on NOC 0 in parallel with Writer (c = 0..15 on NOC 1).
        noc_async_read_one_packet_set_state(get_noc_addr(base), ROW_BYTES);
        for (uint32_t c = 16; c < TILES; ++c) {
            uint32_t s0 = base + 2 * FACE_BYTES + (c - 16) * ROW_BYTES;
            uint32_t s1 = s0 + FACE_BYTES;
            const uint32_t t = out + c * TB;
            uint32_t d0 = t;
            uint32_t d1 = t + FACE_BYTES;
            for (uint32_t jl = 0; jl < FACE_H; ++jl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TB; s1 += TB; d0 += ROW_BYTES; d1 += ROW_BYTES;
            }
            d0 = t + 2 * FACE_BYTES;
            d1 = t + 3 * FACE_BYTES;
            for (uint32_t jl = FACE_H; jl < TILES; ++jl) {
                noc_async_read_one_packet_with_state(s0, d0);
                noc_async_read_one_packet_with_state(s1, d1);
                s0 += TB; s1 += TB; d0 += ROW_BYTES; d1 += ROW_BYTES;
            }
        }
        noc_async_read_barrier();
        cb_reserve_back(cb_done, 1);
        cb_push_back(cb_done, 1);

        if (k + 2 < nu) {
            push_unit(k + 2);
        }
    }
}
