// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul tail T2 reader, weights resident. Once: Wp into c_1, gamma / beta (Kt tiles each, row 0
// carries the [K] vector) into c_8 / c_9, the 1/K reduce scaler into c_10 and a full fp32 eps tile
// into c_11. Then per block of Mb row tiles, in the order compute consumes them: x_out rows (c_0),
// g_out rows (c_5), z rows (c_7). z of block b is read before the writer writes block b: the
// writer only gets block b after compute popped this read, and other blocks are other rows.
// T2_ZW (trimul_tail.T2_ZW): the writer reads z instead (writer.cpp), so x / g and z stream on two RISCs.
// GATE 1: the g accessor is xb (the trimul's input norm, Kt tiles per row tile) and goes to c_6; Wg
// follows Wp in c_1 (compute_ln.cpp computes g itself).
#include "api/dataflow/dataflow_api.h"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"
#include "../common/weight_mcast.hpp"
#ifndef T2MCAST
#define T2MCAST 0
#endif
#ifndef T2STATS
#define T2STATS 0
#endif
#ifndef T2_ROVL
#define T2_ROVL 0
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Mb = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);   // packed bf16 pair
    constexpr uint32_t EPS = get_compile_time_arg_val(4);      // fp32 bits
    constexpr uint32_t GATE = get_compile_time_arg_val(5);
    // T2_ABL bit 256 (bench only): the per-block reads are skipped and the CBs pushed as they are. It was bit 16 and
    // then 64, which compute_ln.cpp reads as "no sigmoid" and "p GEMM twice", so one mask moved two stages at once.
    constexpr bool NOREAD = get_compile_time_arg_val(6) & 256;
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto z_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto wp = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1));
    const auto g = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2));
    const auto z = TensorAccessor(z_args, get_common_arg_val<uint32_t>(3));
    const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(4));
    const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(5));
    const auto wg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(6));
    const uint32_t m0 = get_arg_val<uint32_t>(0);
    const uint32_t nblocks = get_arg_val<uint32_t>(1);

    constexpr uint32_t in0_cb = tt::CBIndex::c_0;
    constexpr uint32_t in1_cb = tt::CBIndex::c_1;
    constexpr uint32_t g_cb = GATE ? tt::CBIndex::c_6 : tt::CBIndex::c_5;
    constexpr uint32_t gt = GATE ? Kt : Nt;                     // g / xb tiles per row tile
    constexpr uint32_t z_cb = tt::CBIndex::c_7;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_8;
    constexpr uint32_t beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    const uint32_t tb = get_tile_size(in0_cb);                  // bf16 x, or bfp8 x (RFD4's pair_x8t)
    const uint32_t tw = get_tile_size(in1_cb);                  // the weights' own pages, whatever x is
    const uint32_t tv = get_tile_size(gamma_cb);
    const uint32_t tg = get_tile_size(g_cb);                    // bf16, or bfp8 g_out (trimul_b8in)
    const uint32_t tz = get_tile_size(z_cb);                    // bf16 z, or float32 under T2_RES32

    generate_reduce_scaler(scaler_cb, SCALER);
#if T2STATS
    // T2STATS (compute_ln.cpp): the stats' own reduce scaler, 1/C over the output channels, into c_23.
    generate_reduce_scaler(tt::CBIndex::c_23, get_compile_time_arg_val(wg_args.next_compile_time_args_offset()));
#endif
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
    cb_reserve_back(in1_cb, (1 + GATE) * Kt * Nt);
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
    // T2MCAST (trimul_tail.T2_MCAST, not GATE): core 0 reads Wp, gamma, beta and multicasts them
    // (common/weight_mcast.hpp, common args 7..; per-core arg 2 marks the sender).
    static_assert(!T2MCAST || !GATE, "T2MCAST multicasts Wp alone");
    const bool sender = !T2MCAST || get_arg_val<uint32_t>(2);
    uint32_t w = get_write_ptr(in1_cb);
    if (sender) {
        for (uint32_t t = 0; t < Kt * Nt; ++t, w += tw) noc_async_read_page(t, wp, w);
        if constexpr (GATE) {
            for (uint32_t t = 0; t < Kt * Nt; ++t, w += tw) noc_async_read_page(t, wg, w);
        }
        w = get_write_ptr(gamma_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, gm, w);
        w = get_write_ptr(beta_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, bt, w);
        noc_async_read_barrier();
#if defined(T2_LN_FUSED) && (T2_LN_FUSED & 2)
        // Replicate row 0 of each bf16 gamma / beta tile across all 32 rows once so compute's
        // fused in-DEST Phase 4 applies * gamma + beta with BroadcastType::NONE (DEST_TO_SRCB).
        auto bcast_row0_bf16 = [](uint32_t base_addr, uint32_t ntiles) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_addr);
            for (uint32_t t = 0; t < ntiles; ++t, p += 512) {
                for (uint32_t c = 0; c < 8; ++c) {
                    const uint32_t v0 = p[c];
                    const uint32_t v1 = p[128 + c];
                    for (uint32_t r = 1; r < 16; ++r) {
                        p[r * 8 + c] = v0;
                        p[128 + r * 8 + c] = v1;
                    }
                    for (uint32_t r = 0; r < 16; ++r) {
                        p[256 + r * 8 + c] = v0;
                        p[384 + r * 8 + c] = v1;
                    }
                }
            }
        };
        bcast_row0_bf16(get_write_ptr(gamma_cb), Kt);
        bcast_row0_bf16(get_write_ptr(beta_cb), Kt);
#endif
    }
    if constexpr (T2MCAST) {
        if (sender) {
            const uint32_t addr[] = {get_write_ptr(in1_cb), get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * Nt * tw, Kt * tv, Kt * tv};
            weight_mcast::send<7>(addr, bytes, 3);
        } else {
            weight_mcast::receive<7>();
        }
    }
    cb_push_back(in1_cb, (1 + GATE) * Kt * Nt);
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);

#ifdef T2_RETILE
    // T2_RETILE (= St, compute_ln.cpp): x is the einsum's channel-major [B, Kt * 32, N, N] and m0 the first unit
    // (b, it, jt). At a unit's first block its Kt * 32 channel tiles x[b, c, it, jt], whole pages, go to c_15 a
    // channel block (32 tiles) at a time; compute re-tiles them into c_0. The unit's rows it * 32 + i sit St apart.
    constexpr uint32_t St = T2_RETILE, RS = St, BPU = 32 / Mb;
    constexpr uint32_t xin_cb = tt::CBIndex::c_15;
    const uint32_t txi = get_tile_size(xin_cb);
    (void)tb;
    auto first_row = [&](uint32_t b) {
        const uint32_t u = m0 + b / BPU;
        return ((u / St) * 32 + (b % BPU) * Mb) * St + u % St;   // u / St = bb * St + it
    };
    auto read_x_ct = [&](uint32_t u, uint32_t ct) {
        const uint32_t bb = u / (St * St), blk = u % (St * St);
        uint32_t page = (bb * Kt * 32 + ct * 32) * St * St + blk;
        if constexpr ((T2_ROVL & 4) != 0) {
            constexpr uint32_t CH = 8;
            for (uint32_t c0 = 0; c0 < 32; c0 += CH) {
                cb_reserve_back(xin_cb, CH);
                uint32_t wx = get_write_ptr(xin_cb);
                for (uint32_t c = 0; c < (NOREAD ? 0 : CH); ++c, wx += txi, page += St * St)
                    noc_async_read_page(page, x, wx);
                noc_async_read_barrier();
                cb_push_back(xin_cb, CH);
            }
        } else {
            cb_reserve_back(xin_cb, 32);
            uint32_t wx = get_write_ptr(xin_cb);
            for (uint32_t c = 0; c < (NOREAD ? 0 : 32); ++c, wx += txi, page += St * St)
                noc_async_read_page(page, x, wx);
            noc_async_read_barrier();
            cb_push_back(xin_cb, 32);
        }
    };
    auto read_x_unit = [&](uint32_t u) {
        for (uint32_t ct = 0; ct < Kt; ++ct) read_x_ct(u, ct);
    };
#else
    constexpr uint32_t RS = 1;
#endif
    const uint32_t rot = ((T2_ROVL & 1) != 0) ? (m0 % Nt) : 0;
    auto issue_g = [&](uint32_t m) {
        cb_reserve_back(g_cb, Mb * gt);
        uint32_t wg_ptr = get_write_ptr(g_cb);
        if constexpr ((T2_ROVL & 1) != 0 && !GATE) {
            if constexpr (!NOREAD) {
                for (uint32_t i = 0; i < Mb; ++i) {
                    const uint32_t row_base = (m + i * RS) * Nt;
                    const uint32_t dst_row = wg_ptr + i * Nt * tg;
                    for (uint32_t cc = 0; cc < Nt; ++cc) {
                        uint32_t c = cc + rot;
                        if (c >= Nt) c -= Nt;
                        noc_async_read_page(row_base + c, g, dst_row + c * tg);
#if defined(T2_GPACE) && T2_GPACE > 0
                        const uint32_t idx = i * Nt + cc + 1;
                        if ((idx % T2_GPACE) == 0 && idx < Mb * Nt) noc_async_read_barrier();
#endif
                    }
                }
            }
        } else {
            constexpr uint32_t MG = Mb * gt;
            for (uint32_t t = 0; t < (NOREAD ? 0 : MG); ++t, wg_ptr += tg) {
                noc_async_read_page((m + t / gt * RS) * gt + t % gt, g, wg_ptr);
#if defined(T2_GPACE) && T2_GPACE > 0
                if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MG) noc_async_read_barrier();
#endif
            }
        }
    };
#ifndef T2_ZW
    auto issue_z = [&](uint32_t m) {
        cb_reserve_back(z_cb, Mb * Nt);
        uint32_t wz = get_write_ptr(z_cb);
        if constexpr ((T2_ROVL & 1) != 0) {
            if constexpr (!NOREAD) {
                for (uint32_t i = 0; i < Mb; ++i) {
                    const uint32_t row_base = (m + i * RS) * Nt;
                    const uint32_t dst_row = wz + i * Nt * tz;
                    for (uint32_t cc = 0; cc < Nt; ++cc) {
                        uint32_t c = cc + rot;
                        if (c >= Nt) c -= Nt;
                        noc_async_read_page(row_base + c, z, dst_row + c * tz);
#if defined(T2_GPACE) && T2_GPACE > 0
                        const uint32_t idx = i * Nt + cc + 1;
                        if ((idx % T2_GPACE) == 0 && idx < Mb * Nt) noc_async_read_barrier();
#endif
                    }
                }
            }
        } else {
            constexpr uint32_t MN = Mb * Nt;
            for (uint32_t t = 0; t < (NOREAD ? 0 : MN); ++t, wz += tz) {
                noc_async_read_page((m + t / Nt * RS) * Nt + t % Nt, z, wz);
#if defined(T2_GPACE) && T2_GPACE > 0
                if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
            }
        }
    };
#endif

#if defined(T2_RETILE) && !defined(T2_ZW) && ((T2_ROVL & 10) != 0)
    // T2_ROVL bit 2: decoupled g/z pipeline (g stays 1 block ahead of z, still 1 barrier/block).
    // T2_ROVL bit 8: interleaved x(u+1) prefetch across unit u's blocks (requires T2PK_IN >= Kt).
    constexpr bool SPLIT_GZ = (T2_ROVL & 2) != 0;
    constexpr bool X_PREF = (T2_ROVL & 8) != 0;
    constexpr uint32_t PREF_STEP = BPU / Kt;
    static_assert(!X_PREF || (BPU >= Kt && BPU % Kt == 0), "ROVL_X_PREFETCH requires BPU divisible by Kt");
    const uint32_t nunits = nblocks / BPU;
    if (nblocks) {
        read_x_unit(m0);
        if constexpr (SPLIT_GZ) {
            issue_g(first_row(0));
            noc_async_read_barrier();
            cb_push_back(g_cb, Mb * gt);
        }
    }
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = first_row(b);
        if constexpr (SPLIT_GZ) {
            issue_z(m);
            const bool has_next = (b + 1 < nblocks);
            if (has_next) {
#if defined(T2_GPACE) && T2_GPACE > 0
                if constexpr (!NOREAD) noc_async_read_barrier();
#endif
                issue_g(first_row(b + 1));
            }
            noc_async_read_barrier();
            cb_push_back(z_cb, Mb * Nt);
            if (has_next) cb_push_back(g_cb, Mb * gt);
        } else {
            issue_g(m);
#if defined(T2_GPACE) && T2_GPACE > 0
            if constexpr (!NOREAD) noc_async_read_barrier();
#endif
            issue_z(m);
            noc_async_read_barrier();
            cb_push_back(g_cb, Mb * gt);
            cb_push_back(z_cb, Mb * Nt);
        }
        if constexpr (X_PREF) {
            const uint32_t ui = b / BPU;
            const uint32_t b_in_u = b % BPU;
            if (ui + 1 < nunits && (b_in_u % PREF_STEP) == (PREF_STEP - 1)) {
                read_x_ct(m0 + ui + 1, b_in_u / PREF_STEP);
            }
        } else if (b + 1 < nblocks && ((b + 1) % BPU) == 0) {
            read_x_unit(m0 + (b + 1) / BPU);
        }
    }
#else
    for (uint32_t b = 0; b < nblocks; ++b) {
#ifdef T2_RETILE
        const uint32_t u = m0 + b / BPU;   // u / St = bb * St + it
        const uint32_t m = ((u / St) * 32 + (b % BPU) * Mb) * St + u % St;
        if (b % BPU == 0) read_x_unit(u);
#else
        const uint32_t m = m0 + b * Mb;
        cb_reserve_back(in0_cb, Mb * Kt);
        w = get_write_ptr(in0_cb);
        constexpr uint32_t MK = Mb * Kt;
        for (uint32_t t = 0; t < (NOREAD ? 0 : MK); ++t, w += tb) {
            noc_async_read_page(m * Kt + t, x, w);
#if defined(T2_XPACE) && T2_XPACE > 0
            if (((t + 1) % T2_XPACE) == 0 && (t + 1) < MK) noc_async_read_barrier();
#endif
        }
        noc_async_read_barrier();
        cb_push_back(in0_cb, Mb * Kt);
#endif
        issue_g(m);
#ifndef T2_ZW
#if defined(T2_GPACE) && T2_GPACE > 0
        if constexpr (!NOREAD) noc_async_read_barrier();
#endif
        issue_z(m);
#endif
        noc_async_read_barrier();
        cb_push_back(g_cb, Mb * gt);
#ifndef T2_ZW
        cb_push_back(z_cb, Mb * Nt);
#endif
    }
#endif
}
