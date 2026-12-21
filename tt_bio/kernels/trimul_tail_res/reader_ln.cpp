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
#ifndef T2_LN_NO_GB
#define T2_LN_NO_GB 0
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Mb = get_compile_time_arg_val(2);
    constexpr uint32_t SCALER = get_compile_time_arg_val(3);   // packed bf16 pair
    constexpr uint32_t EPS = get_compile_time_arg_val(4);      // fp32 bits
    constexpr uint32_t GATE = get_compile_time_arg_val(5);
    // T2_ABL bench bits: 64 skips x/g/z (legacy), 256 skips x/g/z (NOREAD_ALL, no compute double-pm),
    // 512 skips x only, 1024 skips g only, 2048 skips z only.
    constexpr uint32_t ABL_R = get_compile_time_arg_val(6);
    constexpr bool NOREAD_ALL = (ABL_R & 64) || (ABL_R & 256);
    constexpr bool NO_X_RD = NOREAD_ALL || (ABL_R & 512);
    constexpr bool NO_G_RD = NOREAD_ALL || (ABL_R & 1024);
    constexpr bool NO_Z_RD = NOREAD_ALL || (ABL_R & 2048);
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
#if !T2_LN_NO_GB
    const uint32_t tv = get_tile_size(gamma_cb);
#elif defined(T2_LN_FOLD_BIAS)
    const uint32_t tv = get_tile_size(beta_cb);
#endif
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
#if !T2_LN_NO_GB
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
#elif defined(T2_LN_FOLD_BIAS)
    cb_reserve_back(beta_cb, Nt);
#endif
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
#if !T2_LN_NO_GB
        w = get_write_ptr(gamma_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, gm, w);
        w = get_write_ptr(beta_cb);
        for (uint32_t t = 0; t < Kt; ++t, w += tv) noc_async_read_page(t, bt, w);
#elif defined(T2_LN_FOLD_BIAS)
        w = get_write_ptr(beta_cb);
        for (uint32_t t = 0; t < Nt; ++t, w += tv) noc_async_read_page(t, bt, w);
#endif
        noc_async_read_barrier();
#if (!T2_LN_NO_GB && defined(T2_LN_FUSED) && (T2_LN_FUSED & 2)) || (T2_LN_NO_GB && defined(T2_LN_FOLD_BIAS))
        // Replicate row 0 of each bf16 gamma / beta (or folded bias) tile across all 32 rows once.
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
#if !T2_LN_NO_GB
        bcast_row0_bf16(get_write_ptr(gamma_cb), Kt);
        bcast_row0_bf16(get_write_ptr(beta_cb), Kt);
#else
        bcast_row0_bf16(get_write_ptr(beta_cb), Nt);
#endif
#endif
    }
    if constexpr (T2MCAST) {
        if (sender) {
#if T2_LN_NO_GB && defined(T2_LN_FOLD_BIAS)
            const uint32_t addr[] = {get_write_ptr(in1_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * Nt * tw, Nt * tv};
            weight_mcast::send<7>(addr, bytes, 2);
#elif T2_LN_NO_GB
            const uint32_t addr[] = {get_write_ptr(in1_cb)};
            const uint32_t bytes[] = {Kt * Nt * tw};
            weight_mcast::send<7>(addr, bytes, 1);
#else
            const uint32_t addr[] = {get_write_ptr(in1_cb), get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
            const uint32_t bytes[] = {Kt * Nt * tw, Kt * tv, Kt * tv};
            weight_mcast::send<7>(addr, bytes, 3);
#endif
        } else {
            weight_mcast::receive<7>();
        }
    }
    cb_push_back(in1_cb, (1 + GATE) * Kt * Nt);
#if !T2_LN_NO_GB
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);
#elif defined(T2_LN_FOLD_BIAS)
    cb_push_back(beta_cb, Nt);
#endif

#ifdef T2_RETILE
    // T2_RETILE (= St, compute_ln.cpp): x is the einsum's channel-major [B, Kt * 32, N, N] and m0 the first unit
    // (b, it, jt). At a unit's first block its Kt * 32 channel tiles x[b, c, it, jt], whole pages, go to c_15 a
    // channel block (32 tiles) at a time; compute re-tiles them into c_0. The unit's rows it * 32 + i sit St apart.
    constexpr uint32_t St = T2_RETILE, RS = St, BPU = 32 / Mb;
    constexpr uint32_t xin_cb = tt::CBIndex::c_15;
#if defined(T2_PK_PIPE) && T2_PK_PIPE > 1
    constexpr uint32_t PK_PIPE = T2_PK_PIPE;
    static_assert(Kt % PK_PIPE == 0, "T2_PK_PIPE must divide Kt");
#else
    constexpr uint32_t PK_PIPE = 1;
#endif
#if defined(T2_PK_PREFETCH) && T2_PK_PREFETCH > 0
    constexpr uint32_t PK_PREFETCH = T2_PK_PREFETCH;
    static_assert(PK_PIPE == 1, "T2_PK_PREFETCH requires PK_PIPE == 1");
    static_assert(PK_PREFETCH <= Kt, "T2_PK_PREFETCH exceeds Kt");
#else
    constexpr uint32_t PK_PREFETCH = 0;
#endif
    const uint32_t txi = get_tile_size(xin_cb);
    (void)tb;
    constexpr uint32_t StSt = St * St;
    auto read_x_blocks = [&](uint32_t u, uint32_t ct_start, uint32_t ct_end) {
        const uint32_t bb = u / StSt, blk = u % StSt;
        for (uint32_t ct0 = ct_start; ct0 < ct_end; ct0 += PK_PIPE) {
            cb_reserve_back(xin_cb, 32 * PK_PIPE);
            uint32_t wx = get_write_ptr(xin_cb);
            for (uint32_t d = 0; d < PK_PIPE; ++d) {
                const uint32_t ct = ct0 + d;
#ifdef T2_ROT
                uint32_t base_p = (bb * Kt * 32 + ct * 32) * StSt;
                uint32_t slot = (blk + bb * Kt * 32 + ct * 32) % StSt;
                for (uint32_t c = 0; c < (NO_X_RD ? 0 : 32); ++c, wx += txi, base_p += StSt) {
                    noc_async_read_page(base_p + slot, x, wx);
                    if (++slot == StSt) slot = 0;
#else
                uint32_t page = (bb * Kt * 32 + ct * 32) * StSt + blk;
                for (uint32_t c = 0; c < (NO_X_RD ? 0 : 32); ++c, wx += txi, page += StSt) {
                    noc_async_read_page(page, x, wx);
#endif
#if defined(T2_XPACE) && T2_XPACE > 0
                    if (((c + 1) % T2_XPACE) == 0 && (c + 1) < 32) noc_async_read_barrier();
#endif
                }
            }
            noc_async_read_barrier();
            cb_push_back(xin_cb, 32 * PK_PIPE);
        }
    };
#ifndef T2_G_SPLIT
#define T2_G_SPLIT 0
#endif
    auto read_retile_block = [&](uint32_t u, uint32_t r_in_u, bool load_x, uint32_t ct_start,
                                 uint32_t prefetch_u, bool do_prefetch) {
        const uint32_t m = ((u / St) * 32 + r_in_u) * St + u % St;
        if (load_x) {
            read_x_blocks(u, ct_start, Kt);
        }
        constexpr uint32_t MG = Mb * gt;
        constexpr uint32_t MN = Mb * Nt;
        auto issue_g = [&]() {
#ifndef T2_GW
            cb_reserve_back(g_cb, MG);
            w = get_write_ptr(g_cb);
            for (uint32_t t = 0; t < (NO_G_RD ? 0 : MG); ++t, w += tg) {
                noc_async_read_page((m + t / gt * RS) * gt + t % gt, g, w);
#if defined(T2_GPACE) && T2_GPACE > 0
                if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MG) noc_async_read_barrier();
#endif
            }
#endif
        };
        auto issue_z = [&]() {
#ifndef T2_ZW
            cb_reserve_back(z_cb, MN);
            uint32_t wz = get_write_ptr(z_cb);
            for (uint32_t t = 0; t < (NO_Z_RD ? 0 : MN); ++t, wz += tz) {
                noc_async_read_page((m + t / Nt * RS) * Nt + t % Nt, z, wz);
#if defined(T2_GPACE) && T2_GPACE > 0
                if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
            }
#endif
        };
        if constexpr (T2_G_SPLIT == 2) {
            issue_z();
#if defined(T2_GPACE) && T2_GPACE > 0
            if constexpr (!NO_Z_RD) noc_async_read_barrier();
#endif
            issue_g();
            noc_async_read_barrier();
#ifndef T2_GW
            cb_push_back(g_cb, MG);
#endif
#ifndef T2_ZW
            cb_push_back(z_cb, MN);
#endif
        } else if constexpr (T2_G_SPLIT == 1) {
            issue_g();
            noc_async_read_barrier();
#ifndef T2_GW
            cb_push_back(g_cb, MG);
#endif
            issue_z();
            noc_async_read_barrier();
#ifndef T2_ZW
            cb_push_back(z_cb, MN);
#endif
        } else if constexpr (T2_G_SPLIT == 3) {
            issue_g();
            if (load_x) {
                noc_async_read_barrier();
#ifndef T2_GW
                cb_push_back(g_cb, MG);
#endif
                issue_z();
                noc_async_read_barrier();
#ifndef T2_ZW
                cb_push_back(z_cb, MN);
#endif
            } else {
#if defined(T2_GPACE) && T2_GPACE > 0
                if constexpr (!NO_G_RD) noc_async_read_barrier();
#endif
                issue_z();
                noc_async_read_barrier();
#ifndef T2_GW
                cb_push_back(g_cb, MG);
#endif
#ifndef T2_ZW
                cb_push_back(z_cb, MN);
#endif
            }
        } else {
            issue_g();
#if defined(T2_GPACE) && T2_GPACE > 0
            if constexpr (!NO_G_RD) noc_async_read_barrier();
#endif
            issue_z();
            noc_async_read_barrier();
#ifndef T2_GW
            cb_push_back(g_cb, MG);
#endif
#ifndef T2_ZW
            cb_push_back(z_cb, MN);
#endif
        }
        if constexpr (PK_PREFETCH > 0) {
            if (do_prefetch) read_x_blocks(prefetch_u, 0, PK_PREFETCH);
        }
    };
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t u = m0 + b / BPU;
        const uint32_t ct_start = (PK_PREFETCH > 0 && b > 0) ? PK_PREFETCH : 0;
        const bool do_prefetch = (b % BPU == BPU - 1) && (b + 1 < nblocks);
        read_retile_block(u, (b % BPU) * Mb, b % BPU == 0, ct_start, u + 1, do_prefetch);
    }
#ifdef T2_RETILE_TAIL
    const uint32_t tu = get_arg_val<uint32_t>(2 + T2MCAST);
    const uint32_t t_row0 = get_arg_val<uint32_t>(3 + T2MCAST);
    const uint32_t t_nb = get_arg_val<uint32_t>(4 + T2MCAST);
    for (uint32_t b = 0; b < t_nb; ++b) {
        read_retile_block(tu, t_row0 + b * Mb, b == 0, 0, 0, false);
    }
#endif
#else
    constexpr uint32_t RS = 1;
    for (uint32_t b = 0; b < nblocks; ++b) {
        const uint32_t m = m0 + b * Mb;
        cb_reserve_back(in0_cb, Mb * Kt);
        w = get_write_ptr(in0_cb);
        constexpr uint32_t MK = Mb * Kt;
        for (uint32_t t = 0; t < (NO_X_RD ? 0 : MK); ++t, w += tb) {
            noc_async_read_page(m * Kt + t, x, w);
#if defined(T2_XPACE) && T2_XPACE > 0
            if (((t + 1) % T2_XPACE) == 0 && (t + 1) < MK) noc_async_read_barrier();
#endif
        }
        noc_async_read_barrier();
        cb_push_back(in0_cb, Mb * Kt);

        cb_reserve_back(g_cb, Mb * gt);
        w = get_write_ptr(g_cb);
        constexpr uint32_t MG = Mb * gt;
        for (uint32_t t = 0; t < (NO_G_RD ? 0 : MG); ++t, w += tg) {
            noc_async_read_page((m + t / gt * RS) * gt + t % gt, g, w);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MG) noc_async_read_barrier();
#endif
        }
#ifndef T2_ZW
#if defined(T2_GPACE) && T2_GPACE > 0
        if constexpr (!NO_G_RD) noc_async_read_barrier();
#endif
        cb_reserve_back(z_cb, Mb * Nt);
        uint32_t wz = get_write_ptr(z_cb);
        constexpr uint32_t MN = Mb * Nt;
        for (uint32_t t = 0; t < (NO_Z_RD ? 0 : MN); ++t, wz += tz) {
            noc_async_read_page((m + t / Nt * RS) * Nt + t % Nt, z, wz);
#if defined(T2_GPACE) && T2_GPACE > 0
            if (((t + 1) % T2_GPACE) == 0 && (t + 1) < MN) noc_async_read_barrier();
#endif
        }
#endif
        noc_async_read_barrier();
        cb_push_back(g_cb, Mb * gt);
#ifndef T2_ZW
        cb_push_back(z_cb, Mb * Nt);
#endif
    }
#endif
}
