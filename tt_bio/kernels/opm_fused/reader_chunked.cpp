// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// opm_fused_chunked reader (tt_bio/opm_fused.py):
//   Chunked-S + Chunked-K Blackhole OPM kernel with 1D vertical column multicast of b and W_o.
//   Each column cx (GY cores, cy = 0..GY-1) runs an independent contiguous range of work items
//   [item0, item0 + n_items), where item = jt * N_IGROUPS + ig.
//   - Core cy == 0 reads bias_rep (once), W_o (once if W_RESIDENT else per-KB chunk per item),
//     and b[jt, 0..31, s0..s0+cs-1] (per-SB chunk per item), multicasting vertically to cy = 1..GY-1.
//   - Each core reads its own IB tokens of a[i_start..i_start+ib_cnt-1, s0..s0+cs-1] and z_in.
//   - Shares in-L1 opm_relayout (c = 16..31 on NOC 0) in parallel with Writer (c = 0..15 on NOC 1).
#include "api/dataflow/dataflow_api.h"

namespace {

inline void col_mcast_send(uint32_t addr, uint32_t bytes, uint32_t px, uint32_t y0, uint32_t y1,
                           uint32_t gy, uint32_t seq) {
    if (gy <= 1) return;
    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(px, y0, px, y1, 0)
                                      : get_noc_multicast_addr(px, y1, px, y0, 0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, gy - 1);
    noc_semaphore_set(ready, 0);
    noc_async_write_multicast(addr, m | addr, bytes, gy - 1, true);
    *valid = seq;
    noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), gy - 1);
    noc_async_write_barrier();
}

inline void col_mcast_recv(uint32_t px, uint32_t y0, uint32_t gy, uint32_t seq) {
    if (gy <= 1) return;
    noc_semaphore_inc(get_noc_addr(px, y0, get_semaphore(0)), 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), seq);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t ST = get_compile_time_arg_val(0);
    constexpr uint32_t JT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr bool HAS_RESID = get_compile_time_arg_val(3);
    constexpr uint32_t SB = get_compile_time_arg_val(4);
    constexpr uint32_t KB = get_compile_time_arg_val(5);
    constexpr uint32_t IB = get_compile_time_arg_val(6);
    constexpr uint32_t I_TOK = get_compile_time_arg_val(7);
    constexpr uint32_t GY = get_compile_time_arg_val(8);
    constexpr uint32_t N_IGROUPS = get_compile_time_arg_val(9);
    constexpr uint32_t R_PACE = get_compile_time_arg_val(10);
    constexpr bool W_RESIDENT = (KT <= KB);

    constexpr auto a_args = TensorAccessorArgs<11>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();

    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t z_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t y0 = get_common_arg_val<uint32_t>(5);
    const uint32_t y1 = get_common_arg_val<uint32_t>(6);

    const uint32_t item0 = get_arg_val<uint32_t>(0);
    const uint32_t n_items = get_arg_val<uint32_t>(1);
    const uint32_t cy = get_arg_val<uint32_t>(2);
    const uint32_t px = get_arg_val<uint32_t>(3);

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

    const auto aa = TensorAccessor(a_args, a_addr);
    const auto ab = TensorAccessor(b_args, b_addr);
    const auto aw = TensorAccessor(w_args, w_addr);
    const auto abias = TensorAccessor(bias_args, bias_addr);
    const auto az = TensorAccessor(z_args, z_addr);

    if (n_items == 0) {
        return;
    }

    uint32_t seq = 0;

    // 1. Read & multicast bias_rep (resident for the entire kernel).
    cb_reserve_back(cb_bias, KT);
    const uint32_t bias_ptr = get_write_ptr(cb_bias);
    if (cy == 0) {
        for (uint32_t t = 0; t < KT; ++t) {
            noc_async_read_page(t, abias, bias_ptr + t * TB);
        }
        noc_async_read_barrier();
        col_mcast_send(bias_ptr, KT * TB, px, y0, y1, GY, ++seq);
    } else {
        col_mcast_recv(px, y0, GY, ++seq);
    }
    cb_push_back(cb_bias, KT);

    // 2. If W_RESIDENT (KT <= KB), read & multicast all of W_o once (resident).
    if constexpr (W_RESIDENT) {
        constexpr uint32_t W_TILES = 32 * KT;
        cb_reserve_back(cb_w, W_TILES);
        const uint32_t w_ptr = get_write_ptr(cb_w);
        if (cy == 0) {
            uint32_t inflight = 0;
            for (uint32_t t = 0; t < W_TILES; ++t) {
                noc_async_read_page(t, aw, w_ptr + t * TB);
                if constexpr (R_PACE > 0) {
                    if (++inflight == R_PACE) {
                        noc_async_read_barrier();
                        inflight = 0;
                    }
                }
            }
            if (inflight > 0 || R_PACE == 0) noc_async_read_barrier();
            col_mcast_send(w_ptr, W_TILES * TB, px, y0, y1, GY, ++seq);
        } else {
            col_mcast_recv(px, y0, GY, ++seq);
        }
        cb_push_back(cb_w, W_TILES);
    }

    auto do_relayout_half = [&]() {
        cb_wait_front(cb_sync, 1);
        volatile tt_l1_ptr uint32_t* msg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_sync));
        const uint32_t base = msg[0];
        const uint32_t out = msg[1];
        cb_pop_front(cb_sync, 1);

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
    };

    for (uint32_t it = 0; it < n_items; ++it) {
        const uint32_t item = item0 + it;
        const uint32_t jt = item / N_IGROUPS;
        const uint32_t ig = item % N_IGROUPS;
        const uint32_t i_start = ig * (GY * IB) + cy * IB;
        const uint32_t ib_cnt = (i_start < I_TOK) ? ((I_TOK - i_start < IB) ? (I_TOK - i_start) : IB) : 0;

        // Stage 1: stream b (multicast vertically per column) and a (per core) in SB-tile chunks.
        // Fixed-stride CB reservations (32*SB, IB*SB) guarantee contiguous aligned double-buffer halves.
        // Issue each core's `a` DRAM reads before the column `b` multicast handshake so `a` fetches
        // overlap with `cy == 0`'s `b` DRAM reads.
        constexpr uint32_t B_SLOT = 32 * SB;
        constexpr uint32_t A_SLOT = IB * SB;
        const uint32_t b_jt_base = jt * 32 * ST;
        for (uint32_t s0 = 0; s0 < ST; s0 += SB) {
            const uint32_t cs = (s0 + SB <= ST) ? SB : (ST - s0);
            const uint32_t b_tiles = 32 * cs;
            if (ib_cnt > 0) {
                cb_reserve_back(cb_a, A_SLOT);
                uint32_t a_dst = get_write_ptr(cb_a);
                for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                    const uint32_t a_base = (i_start + ib) * ST + s0;
                    for (uint32_t ds = 0; ds < cs; ++ds, a_dst += TB) {
                        noc_async_read_page(a_base + ds, aa, a_dst);
                    }
                }
            }
            cb_reserve_back(cb_b, B_SLOT);
            const uint32_t b_ptr = get_write_ptr(cb_b);
            if (cy == 0) {
                uint32_t dst = b_ptr;
                uint32_t inflight = 0;
                for (uint32_t jl = 0; jl < 32; ++jl) {
                    const uint32_t page0 = b_jt_base + jl * ST + s0;
                    for (uint32_t ds = 0; ds < cs; ++ds, dst += TB) {
                        noc_async_read_page(page0 + ds, ab, dst);
                        if constexpr (R_PACE > 0) {
                            if (++inflight == R_PACE) {
                                noc_async_read_barrier();
                                inflight = 0;
                            }
                        }
                    }
                }
                if (inflight > 0 || R_PACE == 0 || ib_cnt > 0) noc_async_read_barrier();
                if (ib_cnt > 0) cb_push_back(cb_a, A_SLOT);
                col_mcast_send(b_ptr, b_tiles * TB, px, y0, y1, GY, ++seq);
            } else {
                col_mcast_recv(px, y0, GY, ++seq);
                if (ib_cnt > 0) {
                    noc_async_read_barrier();
                    cb_push_back(cb_a, A_SLOT);
                }
            }
            cb_push_back(cb_b, B_SLOT);
        }

        // Stage 2 & Stage 3
        if constexpr (W_RESIDENT) {
            for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                do_relayout_half();
                if constexpr (HAS_RESID) {
                    cb_reserve_back(cb_z, KT);
                    uint32_t z_dst = get_write_ptr(cb_z);
                    const uint32_t z_base = ((i_start + ib) * JT + jt) * KT;
                    for (uint32_t kt = 0; kt < KT; ++kt, z_dst += TB) {
                        noc_async_read_page(z_base + kt, az, z_dst);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_z, KT);
                }
            }
        } else {
            // Relayout all ib_cnt tokens into cb_Y first, then stream W_o in KB-tile chunks.
            for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                do_relayout_half();
            }
            constexpr uint32_t W_SLOT = 32 * KB;
            for (uint32_t k0 = 0; k0 < KT; k0 += KB) {
                const uint32_t ck = (k0 + KB <= KT) ? KB : (KT - k0);
                const uint32_t w_tiles = 32 * ck;
                cb_reserve_back(cb_w, W_SLOT);
                const uint32_t w_ptr = get_write_ptr(cb_w);
                if (cy == 0) {
                    uint32_t dst = w_ptr;
                    uint32_t inflight = 0;
                    for (uint32_t m = 0; m < 32; ++m) {
                        const uint32_t page0 = m * KT + k0;
                        for (uint32_t c = 0; c < ck; ++c, dst += TB) {
                            noc_async_read_page(page0 + c, aw, dst);
                            if constexpr (R_PACE > 0) {
                                if (++inflight == R_PACE) {
                                    noc_async_read_barrier();
                                    inflight = 0;
                                }
                            }
                        }
                    }
                    if (inflight > 0 || R_PACE == 0) noc_async_read_barrier();
                    col_mcast_send(w_ptr, w_tiles * TB, px, y0, y1, GY, ++seq);
                } else {
                    col_mcast_recv(px, y0, GY, ++seq);
                }
                cb_push_back(cb_w, W_SLOT);

                if constexpr (HAS_RESID) {
                    for (uint32_t ib = 0; ib < ib_cnt; ++ib) {
                        cb_reserve_back(cb_z, ck);
                        uint32_t z_dst = get_write_ptr(cb_z);
                        const uint32_t z_base = ((i_start + ib) * JT + jt) * KT + k0;
                        for (uint32_t c = 0; c < ck; ++c, z_dst += TB) {
                            noc_async_read_page(z_base + c, az, z_dst);
                        }
                        noc_async_read_barrier();
                        cb_push_back(cb_z, ck);
                    }
                }
            }
        }
    }
}
