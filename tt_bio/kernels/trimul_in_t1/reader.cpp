// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// trimul input side T1 reader. Once: [Wp^T | Wg^T] into c_0 (as gin_moved), Wg_out [K, N] into c_18,
// gamma / beta (Kt tiles each, row 0 carries the [K] vector) into c_8 / c_9, the 1/K reduce scaler
// into c_10 and a full fp32 eps tile into c_11 (as T2). Then per unit (b, xt, yt) the 32 raw z row
// tiles R_il = (b, x = xt*32 + il, yt), il = 0..31, in il order, Kt tiles each, RB rows per barrier,
// into c_7: compute normalises them row by row. With MASK the unit's 32 row-broadcast mask tiles
// follow in c_6, cut exactly as gin_moved's reader cuts them.
// A launch covers one channel group: [a | b] channel tiles Q0 .. Q0 + QN of CT2 and g_out tiles N0 .. N0 + NG
// of NTGT, so c_z 256 / 384 fit L1 as two / three launches that each read z once. IL = 16 or 8 cuts the
// unit to the rows h * IL .. h * IL + IL - 1 of its x tile (units (b, xt, h, yt)); the writer then fills
// those rows of each output tile.
// ABL (bench-only define, trimul_tail.T1_ABL; 0 in every model path): bits that skip one stage's
// work while keeping its circular-buffer traffic, to time each stage by difference (perf/spd_trimul/in_t1.py --abl).
//   1 layer_norm, 2 g_out matmul, 4 [a | b] matmuls, 8 gate multiply, 16 z reads, 32 writer gather, 64 writer writes.
#ifndef ABL
#define ABL 0
#endif
// T1PRE (trimul_tail.T1_LN1): x is the first launch's xn, already normalised, in z's layout; its row tiles go
// straight into compute's xn_cb at slot dt * IL + il, so this launch runs no layer_norm.
#ifndef T1PRE
#define T1PRE 0
#endif
// T1SPLIT (trimul_tail.T1_SPLIT): this reader also gathers and writes the launch's even [a | b] channel tiles, which
// compute sends to c_21 (gather.hpp, as writer.cpp does the odd ones). The first two z barriers of the next unit are
// read before this unit's gathers, so compute's next layer_norm does not wait on them; a T1PRE launch reads no z and
// gathers right after its unit's xn.
#ifndef T1SPLIT
#define T1SPLIT 0
#endif
// T1ZPRE (bench knob trimul_tail.T1_ZPRE): barriers of the next unit read ahead of the gathers, x_cb sized to hold them.
// T1ZIL (trimul_tail.T1_ZIL): the rest of the next unit is read between gather tiles, whenever x_cb has room.
// Neither changes which bytes land where: bit-identical.
#ifndef T1ZPRE
#define T1ZPRE 2
#endif
#ifndef T1ZIL
#define T1ZIL 0
#endif
#ifndef T1B8
#define T1B8 0
#endif
#ifndef T1B8_B
#define T1B8_B 0
#endif
// T1MCAST (trimul_tail.T1_MCAST): every core needs every resident weight tile, so one core (per-core arg 2 set) reads
// [Wp^T | Wg^T], gamma, beta and Wg_out from DRAM and multicasts the four CB regions to the grid rectangle instead
// of each core pulling the same 575 KB (RFD4's key), common/weight_mcast.hpp. The same bytes land in the same CBs:
// bit-identical.
// T1STATS (trimul_tail.fused_in_ln `stats`): the row statistics come from the kernel that wrote z, as a ROW_MAJOR fp32
// tensor with one 256-byte page per z row tile (32 means, then 32 rstd). Each barrier's pages land in a scratch CB (c_22)
// and are spread into column 0 of one fp32 tile for cb_mean and one for cb_rstd per row tile, which compute's
// layer_norm reads in place of computing them (ln_prologue.hpp LN_STATS). T1STATS_RND rounds each rstd to bf16 on the way
// (1 to nearest even, 2 upward; 0 keeps fp32): an fp32 rstd under HiFi2's MUL_COL lost accuracy against fp64 that a
// bf16 one does not (in_t1.py --stats-diag, g_out rel_rms 0.0160 fp32 vs 0.0144 bf16, 0.0134 computed in place).
#ifndef T1STATS
#define T1STATS 0
#endif
#ifndef T1STATS_RND
#define T1STATS_RND 0
#endif
// T1_LN_NO_GB (lever t1_ln_nogb, bench knob trimul_tail.T1_LN_NO_GB): gamma is folded into the three projection
// weights on host (zero-bias LayerNorm), so the reader skips gamma / beta CBs, DRAM reads, row0 broadcast, and mcast.
#ifndef T1_LN_NO_GB
#define T1_LN_NO_GB 0
#endif
#ifndef T1MCAST
#define T1MCAST 0
#endif
// T1GMASK (trimul_tail.t1_fgate with a mask): compute runs unmasked (MASK 0) and the gathers fold the 0/1 pair mask
// into `a` (gather.hpp GM). This reader reads the unit's mask tile into c_3 for its own gathers (T1SPLIT); the writer
// reads its own copy.
#ifndef T1GMASK
#define T1GMASK 0
#endif
#ifndef T1WSTREAM
#define T1WSTREAM 0
#endif
#ifndef T1_WS_QC
#define T1_WS_QC 1
#endif
#ifndef T1_WS_WO_RES
#define T1_WS_WO_RES 0
#endif
#ifndef T1_WPAIR
#define T1_WPAIR 0
#endif
#ifndef T1_PAIR4
#define T1_PAIR4 0
#endif
#ifndef T1_ZPIPE
#define T1_ZPIPE 0
#endif
#ifndef T1_GOUT_FL
#define T1_GOUT_FL 0
#endif
// The streamed launch multicasts gamma/beta as its first row message; trimul_tail never pairs it with T1_LN_NO_GB.
static_assert(!(T1WSTREAM && T1_LN_NO_GB), "T1WSTREAM sends gamma/beta, T1_LN_NO_GB has none");
#ifndef T1OR
#define T1OR 0
#endif
#ifndef T1OR_NO_PRE
#define T1OR_NO_PRE 0
#endif
#ifndef T1OR_DROP_EPS
#define T1OR_DROP_EPS 0
#endif
#ifndef T1OR_FAST_COPY
#define T1OR_FAST_COPY 0
#endif
#ifndef T1OR_OVLP
#define T1OR_OVLP 0
#endif
#ifndef T1OR_PRE_DEFER
#define T1OR_PRE_DEFER 0
#endif
static_assert(!(T1OR && T1STATS), "T1OR and T1STATS are mutually exclusive");
static_assert(!(T1OR && T1PRE), "T1OR and T1PRE are mutually exclusive");
static_assert(!(T1OR && T1WSTREAM), "T1OR and T1WSTREAM are mutually exclusive");
#include "api/dataflow/dataflow_api.h"
#include "unit.hpp"
#if T1MCAST
#include "../common/weight_mcast.hpp"
#endif
#include "gather.hpp"
#include "ttnn/kernel/dataflow/generate_reduce_scaler.hpp"

void kernel_main() {
#ifdef T1PROF
    t1_prof::begin();
#endif
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t QN = get_compile_time_arg_val(1);       // [a | b] channel tiles of this launch
    constexpr uint32_t St = get_compile_time_arg_val(2);
    constexpr uint32_t MASK = get_compile_time_arg_val(3);
    constexpr uint32_t NG = get_compile_time_arg_val(4);       // g_out channel tiles of this launch, 0: none
    constexpr uint32_t RB = get_compile_time_arg_val(5);       // row tiles per read barrier
    constexpr uint32_t SCALER = get_compile_time_arg_val(6);   // packed bf16 pair, 1/K
    constexpr uint32_t EPS = get_compile_time_arg_val(7);      // fp32 bits
    constexpr uint32_t Q0 = get_compile_time_arg_val(8);
    constexpr uint32_t N0 = get_compile_time_arg_val(9);
    constexpr uint32_t NTGT = get_compile_time_arg_val(10);    // g_out channel tiles in all
    constexpr uint32_t IL = get_compile_time_arg_val(11);      // row tiles per unit, 32, 16, 8 or 4
    constexpr uint32_t H = 32 / IL;
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto wp_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<wp_args.next_compile_time_args_offset()>();
    constexpr auto wo_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto gm_args = TensorAccessorArgs<wo_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<gm_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();
    static_assert(IL % RB == 0 && (IL == 32 || IL == 16 || IL == 8 || IL == 4), "RB must divide the IL row tiles of a unit");

    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0));
    const auto wp = TensorAccessor(wp_args, get_common_arg_val<uint32_t>(1));
    const auto wg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(2));
    const auto wo = TensorAccessor(wo_args, get_common_arg_val<uint32_t>(3));
    const auto gm = TensorAccessor(gm_args, get_common_arg_val<uint32_t>(4));
    const auto bt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(5));
    const auto mk = TensorAccessor(m_args, get_common_arg_val<uint32_t>(6));
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);
#ifdef T1_USTRIDE
    constexpr uint32_t USTRIDE = T1_USTRIDE;
#else
    constexpr uint32_t USTRIDE = 1;
#endif
#ifdef T1_Q_ORDER
    constexpr uint32_t QORD = T1_Q_ORDER;
#else
    constexpr uint32_t QORD = 0;
#endif
    auto map_q = [](uint32_t qi) -> uint32_t {
        if constexpr (QORD == 1 && QN % 2 == 0) {
            return (qi >> 1) + (qi & 1u) * (QN / 2);
        } else if constexpr (QORD == 2 && QN % 4 == 0) {
            const uint32_t blk = qi >> 2;
            const uint32_t rem = qi & 3u;
            return (rem < 2 ? 0 : QN / 2) + blk * 2 + (rem & 1u);
        } else if constexpr (QORD == 4 && QN % 4 == 0) {
            const uint32_t blk = qi >> 2;
            const uint32_t rem = qi & 3u;
            return (rem < 2 ? QN / 2 : 0) + blk * 2 + (rem & 1u);
        } else {
            return qi;
        }
    };
#if T1SPLIT
    constexpr uint32_t CT = get_compile_time_arg_val(m_args.next_compile_time_args_offset()) / 2;
    constexpr uint32_t NB = get_compile_time_arg_val(m_args.next_compile_time_args_offset() + 1);
    constexpr auto a_args = TensorAccessorArgs<m_args.next_compile_time_args_offset() + 2>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto oa = TensorAccessor(a_args, get_common_arg_val<uint32_t>(7));
    const auto ob = TensorAccessor(b_args, get_common_arg_val<uint32_t>(8));
    t1_gather::Gather<NB, IL, ABL, T1B8, T1GMASK, T1_WPAIR, (QN + 1) / 2> gather;
#endif
#if T1STATS
#if T1SPLIT
    constexpr auto st_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
#else
    constexpr auto st_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
#endif
    const auto sts = TensorAccessor(st_args, get_common_arg_val<uint32_t>(T1SPLIT ? 9 : 7));
    constexpr uint32_t st_cb = tt::CBIndex::c_22, mean_cb = tt::CBIndex::c_12, rstd_cb = tt::CBIndex::c_14;
#endif

#if T1OR
#if T1SPLIT
    constexpr auto pi_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
#else
    constexpr auto pi_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
#endif
    constexpr auto pj_args = TensorAccessorArgs<pi_args.next_compile_time_args_offset()>();
    const auto pi_acc = TensorAccessor(pi_args, get_common_arg_val<uint32_t>(T1SPLIT ? 9 : 7));
    const auto pj_acc = TensorAccessor(pj_args, get_common_arg_val<uint32_t>(T1SPLIT ? 10 : 8));
    constexpr uint32_t pi_cb = tt::CBIndex::c_29, pj_cb = tt::CBIndex::c_30, pj_r0_cb = tt::CBIndex::c_31;
    static_assert(Kt * 64 <= 2048, "T1OR pj_r0_cb holds Kt * 64 bytes of row 0 backup");
#endif

    constexpr uint32_t w_cb = tt::CBIndex::c_0;
    constexpr uint32_t mscratch_cb = tt::CBIndex::c_3;
    constexpr uint32_t m_cb = tt::CBIndex::c_6;
    constexpr uint32_t x_cb = tt::CBIndex::c_7;
    constexpr uint32_t gamma_cb = tt::CBIndex::c_8;
    constexpr uint32_t beta_cb = tt::CBIndex::c_9;
    constexpr uint32_t scaler_cb = tt::CBIndex::c_10;
    constexpr uint32_t eps_cb = tt::CBIndex::c_11;
    constexpr uint32_t wo_cb = tt::CBIndex::c_18;
    constexpr uint32_t S = St * 32;
    const uint32_t tb = get_tile_size(x_cb);       // z's tile: bf16, or bfp8 under pair_bfp8z
#if !T1_LN_NO_GB
    const uint32_t gtb = get_tile_size(gamma_cb);  // bf16
#elif defined(T1_LN_FOLD_BIAS)
    const uint32_t gtb = get_tile_size(gamma_cb);  // bf16 pre-broadcast folded bias [2*QN + NG]
    (void)bt;
#else
    (void)gm;
    (void)bt;
#endif
    const uint32_t wtb = get_tile_size(w_cb);    // bfp8 under trimul_t1w8, else tb
    const uint32_t otb = get_tile_size(wo_cb);

    generate_reduce_scaler(scaler_cb, SCALER);
#if !(T1OR && T1OR_DROP_EPS)
    {
        cb_reserve_back(eps_cb, 1);
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(eps_cb));
        for (uint32_t i = 0; i < 1024; ++i) p[i] = EPS;
        cb_push_back(eps_cb, 1);
    }
#endif
#if !T1WSTREAM
    cb_reserve_back(w_cb, 2 * QN * Kt);
#endif
#if !T1_LN_NO_GB
    cb_reserve_back(gamma_cb, Kt);
    cb_reserve_back(beta_cb, Kt);
#elif defined(T1_LN_FOLD_BIAS)
    cb_reserve_back(gamma_cb, 2 * QN + NG);
#endif
#if !T1WSTREAM || T1_WS_WO_RES
    if constexpr (NG) cb_reserve_back(wo_cb, Kt * NG);
#endif
#if T1MCAST
    constexpr uint32_t MC = (T1SPLIT ? 9 : 7) + T1STATS + (T1OR ? 2 : 0);   // weight_mcast.hpp's common args
    const bool sender = get_arg_val<uint32_t>(2);
#if T1WSTREAM
    const uint32_t row_py = get_arg_val<uint32_t>(4);
#endif
    if (sender) {
#endif
    uint32_t w;
#if !T1WSTREAM
    w = get_write_ptr(w_cb);
    for (uint32_t t = Q0 * Kt; t < (Q0 + QN) * Kt; ++t, w += wtb) noc_async_read_page(t, wp, w);
    for (uint32_t t = Q0 * Kt; t < (Q0 + QN) * Kt; ++t, w += wtb) noc_async_read_page(t, wg, w);
#endif
#if !T1_LN_NO_GB
    w = get_write_ptr(gamma_cb);
    for (uint32_t t = 0; t < Kt; ++t, w += gtb) noc_async_read_page(t, gm, w);
    w = get_write_ptr(beta_cb);
    for (uint32_t t = 0; t < Kt; ++t, w += gtb) noc_async_read_page(t, bt, w);
#elif defined(T1_LN_FOLD_BIAS)
    w = get_write_ptr(gamma_cb);
    for (uint32_t t = 0; t < 2 * QN + NG; ++t, w += gtb) noc_async_read_page(t, gm, w);
#endif
#if !T1WSTREAM || T1_WS_WO_RES
    if constexpr (NG) {
        w = get_write_ptr(wo_cb);
        for (uint32_t k = 0; k < Kt; ++k)
            for (uint32_t n = N0; n < N0 + NG; ++n, w += otb) noc_async_read_page(k * NTGT + n, wo, w);
    }
#endif
    noc_async_read_barrier();
#if !T1_LN_NO_GB && defined(T1_LN_FUSED) && (T1_LN_FUSED & 2)
    // Replicate row 0 of each bf16 gamma / beta tile across all 32 rows once on sender (before
    // multicast) so compute's fused in-DEST affine uses BroadcastType::NONE (DEST_TO_SRCB).
    {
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
    }
#endif
#if T1MCAST
    }
    if (sender) {
#if T1WSTREAM && T1_WS_WO_RES
        const uint32_t addr[] = {get_write_ptr(gamma_cb), get_write_ptr(beta_cb), NG ? get_write_ptr(wo_cb) : 0};
        const uint32_t bytes[] = {Kt * gtb, Kt * gtb, Kt * NG * otb};
        weight_mcast::send_row<MC>(addr, bytes, NG ? 3 : 2, row_py, 1);
#elif T1WSTREAM
        const uint32_t addr[] = {get_write_ptr(gamma_cb), get_write_ptr(beta_cb)};
        const uint32_t bytes[] = {Kt * gtb, Kt * gtb};
        weight_mcast::send_row<MC>(addr, bytes, 2, row_py, 1);
#elif T1_LN_NO_GB && defined(T1_LN_FOLD_BIAS)
        const uint32_t addr[] = {get_write_ptr(w_cb), get_write_ptr(gamma_cb), NG ? get_write_ptr(wo_cb) : 0};
        const uint32_t bytes[] = {2 * QN * Kt * wtb, (2 * QN + NG) * gtb, Kt * NG * otb};
        weight_mcast::send<MC>(addr, bytes, NG ? 3 : 2);
#elif T1_LN_NO_GB
        const uint32_t addr[] = {get_write_ptr(w_cb), NG ? get_write_ptr(wo_cb) : 0};
        const uint32_t bytes[] = {2 * QN * Kt * wtb, Kt * NG * otb};
        weight_mcast::send<MC>(addr, bytes, NG ? 2 : 1);
#else
        const uint32_t addr[] = {get_write_ptr(w_cb), get_write_ptr(gamma_cb), get_write_ptr(beta_cb),
                                 NG ? get_write_ptr(wo_cb) : 0};
        const uint32_t bytes[] = {2 * QN * Kt * wtb, Kt * gtb, Kt * gtb, Kt * NG * otb};
        weight_mcast::send<MC>(addr, bytes, NG ? 4 : 3);
#endif
    } else {
#if T1WSTREAM
        weight_mcast::receive_row<MC>(row_py, 1);
#else
        weight_mcast::receive<MC>();
#endif
    }
#endif
#if !T1WSTREAM
    cb_push_back(w_cb, 2 * QN * Kt);
#endif
#if !T1_LN_NO_GB
    cb_push_back(gamma_cb, Kt);
    cb_push_back(beta_cb, Kt);
#elif defined(T1_LN_FOLD_BIAS)
    cb_push_back(gamma_cb, 2 * QN + NG);
#endif
#if !T1WSTREAM || T1_WS_WO_RES
    if constexpr (NG) cb_push_back(wo_cb, Kt * NG);
#endif
#if T1SPLIT
#if defined(T1_DIRECT_L1_A) && defined(T1_Q_ORDER) && T1_Q_ORDER == 1
    // Even qi all route to `a` (L1 direct), so reader never uses c_25 staging.
    gather.init(tt::CBIndex::c_25, tt::CBIndex::c_27, true);
#else
    // Init gather after weight_mcast (which uses write_reg_cmd_buf on sender core).
    gather.init(tt::CBIndex::c_25, tt::CBIndex::c_27);
#endif
#endif

    // Row tile (b, x, yt) of z is page ((b * S + x) * St + yt) * Kt + dt (trimul_tail.t1_x_page); z_page is unit u's
    // first row tile.
    constexpr bool PAIR = (T1B8 || T1B8_B) && IL == 8;
    auto z_page = [](uint32_t u) -> uint32_t {
        const auto [b, xt, h, yt] = t1_unit::decode<St, H, PAIR, T1_PAIR4>(u);
        return ((b * S + xt * 32 + h * IL) * St + yt) * Kt;
    };
    auto issue_rows = [&](uint32_t page, uint32_t i0, uint32_t nrows) {
        page += i0 * St * Kt;
        T1P_T(tr);
        cb_reserve_back(x_cb, nrows * Kt);
        T1P_ADD(Z_RESV, tr);
        T1P_T(ti);
        uint32_t dst = get_write_ptr(x_cb);
        for (uint32_t r = 0; r < nrows; ++r, page += St * Kt)
            for (uint32_t dt = 0; dt < Kt; ++dt, dst += tb)
                if constexpr (!(ABL & 16)) noc_async_read_page(page + dt, x, dst);
        T1P_ADD(Z_ISSUE, ti);
#if T1STATS
        const uint32_t sc = get_write_ptr(st_cb);
        for (uint32_t r = 0; r < nrows; ++r)
            noc_async_read_page((page - (nrows - r) * St * Kt) / Kt, sts, sc + r * 256);
#endif
    };
    auto finish_rows = [&](uint32_t nrows) {
        T1P_T(tzb);
        noc_async_read_barrier();
        T1P_ADD(Z_BAR, tzb);
        cb_push_back(x_cb, nrows * Kt);
#if T1STATS
        // column 0 of a 32 x 32 fp32 tile: rows 0-15 at face 0, 16 floats a row, rows 16-31 at face 2 (+512)
        cb_reserve_back(mean_cb, nrows);
        cb_reserve_back(rstd_cb, nrows);
        volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(st_cb));
        volatile tt_l1_ptr uint32_t* mt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(mean_cb));
        volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(rstd_cb));
        for (uint32_t r = 0; r < nrows; ++r, src += 64, mt += 1024, rt += 1024)
            for (uint32_t i = 0; i < 32; ++i) {
                const uint32_t o = i < 16 ? i * 16 : 512 + (i - 16) * 16;
                mt[o] = src[i];
                const uint32_t v = src[32 + i];   // rstd > 0
                if constexpr (T1STATS_RND == 1) rt[o] = (v + 0x7FFF + ((v >> 16) & 1)) & 0xFFFF0000u;
                else if constexpr (T1STATS_RND == 2) rt[o] = (v + 0xFFFF) & 0xFFFF0000u;
                else rt[o] = v;
            }
        cb_push_back(mean_cb, nrows);
        cb_push_back(rstd_cb, nrows);
#endif
    };
    // Rows i0 .. i1 - 1 of the unit at `page`, RB per barrier, into x_cb.
    auto read_rows = [&](uint32_t page, uint32_t i0, uint32_t i1) {
        for (uint32_t il0 = i0; il0 < i1; il0 += RB) {
            issue_rows(page, il0, RB);
            finish_rows(RB);
        }
    };
    // Barriers of the next unit read ahead of this unit's gathers: x_cb holds T1ZPRE (T1SPLIT), none otherwise.
    constexpr uint32_t NBAR = IL / RB;
    constexpr uint32_t PRE = T1SPLIT && !T1PRE ? (NBAR < T1ZPRE ? NBAR : T1ZPRE) : 0;
    uint32_t pre = 0;   // barriers of unit u already read
    [[maybe_unused]] uint32_t last_mk_page = ~0u;
#if T1OR
    static_assert(RB >= 1 && (IL % RB == 0), "T1OR requires RB dividing IL");
    const uint32_t ptb = get_tile_size(pi_cb);   // bf16: 2048 B
    cb_reserve_back(pj_r0_cb, 1);                // reader-private row-0 backup: never pushed
    const uint32_t pj_r0_addr = get_write_ptr(pj_r0_cb);
    uint32_t have_pi = 0xFFFFFFFFu, have_pj = 0xFFFFFFFFu;
    uint32_t have_pj_slot = 0u;
    bool have_pre_pj = false;
    auto copy_row32 = [](uint32_t dst, uint32_t src) __attribute__((always_inline)) {
#if T1OR_FAST_COPY
        __builtin_memcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), 32);
#else
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
        #pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) d[w] = s[w];
#endif
    };
    auto backup_pj_r0 = [&](uint32_t slot_addr) {
        for (uint32_t dt = 0; dt < Kt; ++dt) {
            const uint32_t tile = slot_addr + dt * ptb;
            copy_row32(pj_r0_addr + dt * 64, tile);
            copy_row32(pj_r0_addr + dt * 64 + 32, tile + 512);
        }
#if T1OR_FAST_COPY
        asm volatile("" ::: "memory");
#endif
    };
    auto patch_pj_row = [&](uint32_t src_slot, uint32_t dst_slot, uint32_t r) {
        if (r == 0) {
            for (uint32_t dt = 0; dt < Kt; ++dt) {
                const uint32_t tile = dst_slot + dt * ptb;
                copy_row32(tile, pj_r0_addr + dt * 64);
                copy_row32(tile + 512, pj_r0_addr + dt * 64 + 32);
            }
        } else {
            const uint32_t foff = (r >> 4) * 1024 + (r & 15) * 32;
            for (uint32_t dt = 0; dt < Kt; ++dt) {
                const uint32_t stile = src_slot + dt * ptb + foff;
                const uint32_t dtile = dst_slot + dt * ptb;
                copy_row32(dtile, stile);
                copy_row32(dtile + 512, stile + 512);
            }
        }
#if T1OR_FAST_COPY
        asm volatile("" ::: "memory");
#endif
    };
#if T1OR_OVLP
    auto load_pi = [&](uint32_t b, uint32_t yt) {
        const uint32_t by = b * St + yt;
        if (by != have_pi) {
            cb_reserve_back(pi_cb, Kt);
            uint32_t dst = get_write_ptr(pi_cb);
            for (uint32_t dt = 0; dt < Kt; ++dt, dst += ptb)
                noc_async_read_page(by * Kt + dt, pi_acc, dst);
            noc_async_read_barrier();
            cb_push_back(pi_cb, Kt);
            have_pi = by;
        }
    };
    auto load_pj_row = [&](uint32_t b, uint32_t xt, uint32_t r) {
        const uint32_t bx = b * St + xt;
        cb_reserve_back(pj_cb, Kt);
        const uint32_t dst = get_write_ptr(pj_cb);
        bool pj_miss = false;
        if (bx != have_pj) {
            uint32_t d = dst;
            for (uint32_t dt = 0; dt < Kt; ++dt, d += ptb)
                noc_async_read_page(bx * Kt + dt, pj_acc, d);
            noc_async_read_barrier();
            backup_pj_r0(dst);
            have_pj = bx;
            have_pj_slot = dst;
            pj_miss = true;
        }
        if (!(T1OR_FAST_COPY && pj_miss && r == 0u))
            patch_pj_row(have_pj_slot, dst, r);
        cb_push_back(pj_cb, Kt);
    };
#endif
#endif

#if T1WSTREAM
    constexpr uint32_t GSBW = NG % 4 == 0 ? 4 : (NG % 2 == 0 ? 2 : 1);
    const uint32_t max_nunits = get_arg_val<uint32_t>(2 + T1MCAST);
    uint32_t mcast_seq = 2;
    auto stream_wo = [&](uint32_t n0, bool active) {
        if (active) cb_reserve_back(wo_cb, Kt * GSBW);
        const uint32_t dst = get_write_ptr(wo_cb);
#if T1MCAST
        if (sender) {
            uint32_t p = dst;
            for (uint32_t k = 0; k < Kt; ++k)
                for (uint32_t n = 0; n < GSBW; ++n, p += otb)
                    noc_async_read_page(k * NTGT + N0 + n0 + n, wo, p);
            noc_async_read_barrier();
            const uint32_t b = Kt * GSBW * otb;
            weight_mcast::send_row<MC>(&dst, &b, 1, row_py, mcast_seq++);
        } else {
            weight_mcast::receive_row<MC>(row_py, mcast_seq++);
        }
#else
        if (active) {
            uint32_t p = dst;
            for (uint32_t k = 0; k < Kt; ++k)
                for (uint32_t n = 0; n < GSBW; ++n, p += otb)
                    noc_async_read_page(k * NTGT + N0 + n0 + n, wo, p);
            noc_async_read_barrier();
        }
#endif
        if (active) cb_push_back(wo_cb, Kt * GSBW);
    };
    static_assert(T1_WS_QC >= 1 && (QN % T1_WS_QC == 0), "T1_WS_QC must divide QN");
    auto stream_q = [&](uint32_t qi0, bool active) {
        if (active) cb_reserve_back(w_cb, 2 * T1_WS_QC * Kt);
        const uint32_t dst = get_write_ptr(w_cb);
#if T1MCAST
        if (sender) {
            uint32_t p = dst;
            for (uint32_t j = 0; j < T1_WS_QC; ++j) {
                const uint32_t q = map_q(qi0 + j);
                for (uint32_t t = (Q0 + q) * Kt; t < (Q0 + q + 1) * Kt; ++t, p += wtb) noc_async_read_page(t, wp, p);
                for (uint32_t t = (Q0 + q) * Kt; t < (Q0 + q + 1) * Kt; ++t, p += wtb) noc_async_read_page(t, wg, p);
            }
            noc_async_read_barrier();
            const uint32_t b = 2 * T1_WS_QC * Kt * wtb;
            weight_mcast::send_row<MC>(&dst, &b, 1, row_py, mcast_seq++);
        } else {
            weight_mcast::receive_row<MC>(row_py, mcast_seq++);
        }
#else
        if (active) {
            uint32_t p = dst;
            for (uint32_t j = 0; j < T1_WS_QC; ++j) {
                const uint32_t q = map_q(qi0 + j);
                for (uint32_t t = (Q0 + q) * Kt; t < (Q0 + q + 1) * Kt; ++t, p += wtb) noc_async_read_page(t, wp, p);
                for (uint32_t t = (Q0 + q) * Kt; t < (Q0 + q + 1) * Kt; ++t, p += wtb) noc_async_read_page(t, wg, p);
            }
            noc_async_read_barrier();
        }
#endif
        if (active) cb_push_back(w_cb, 2 * T1_WS_QC * Kt);
    };
    for (uint32_t ui = 0; ui < max_nunits; ++ui) {
        const bool active = ui < nunits;
        const uint32_t u = u0 + (active ? ui : 0) * USTRIDE;
        [[maybe_unused]] const auto [b, xt, h, yt] = t1_unit::decode<St, H, PAIR>(u);
        if (active) {
            read_rows(z_page(u), 0, IL);
            if constexpr (MASK) {
                const uint32_t scratch = get_write_ptr(mscratch_cb);
                noc_async_read_page((b * St + xt) * St + yt, mk, scratch);
                noc_async_read_barrier();
                cb_reserve_back(m_cb, IL);
                uint32_t d = get_write_ptr(m_cb);
                volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
                for (uint32_t il = h * IL; il < h * IL + IL; ++il, d += gtb) {
                    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d);
                    const uint32_t s0 = (((il >> 4) * 2) * 256 + (il & 15) * 16) / 2;
                    for (uint32_t k = 0; k < 8; ++k) {
                        dst[k] = src[s0 + k];
                        dst[128 + k] = src[s0 + 128 + k];
                    }
                }
                cb_push_back(m_cb, IL);
            }
#if T1SPLIT
            if constexpr (T1GMASK) {
                const uint32_t scratch = get_write_ptr(mscratch_cb);
                const uint32_t mk_pg = (b * St + xt) * St + yt;
                if (mk_pg != last_mk_page) {
                    noc_async_read_page(mk_pg, mk, scratch);
                    noc_async_read_barrier();
                    last_mk_page = mk_pg;
                }
                gather.mask(scratch, h * IL);
            }
#endif
        } else if (ui == nunits && nunits > 0) {
            // Wait until this core's compute has popped its last unit's streamed weights before sender overwrites L1.
            cb_reserve_back(w_cb, 4 * T1_WS_QC * Kt);
            if constexpr (NG && !T1_WS_WO_RES) cb_reserve_back(wo_cb, 2 * Kt * GSBW);
        }
        if constexpr (NG && !T1_WS_WO_RES) {
            for (uint32_t n0 = 0; n0 < NG; n0 += GSBW) stream_wo(n0, active);
        }
        stream_q(0, active);
        const uint32_t cube = xt * St + yt;
        for (uint32_t qi = 0; qi < QN; qi += T1_WS_QC) {
            if (qi + T1_WS_QC < QN) stream_q(qi + T1_WS_QC, active);
#if T1SPLIT
            if (active) {
                for (uint32_t j = 0; j < T1_WS_QC; ++j) {
                    const uint32_t qj = qi + j;
                    if (!(qj & 1u)) {
                        const uint32_t q = Q0 + map_q(qj);
                        using R = t1_q::Route<2 * CT, Q0, QN>;
                        const uint32_t pg = (b * R::CT + R::ch(q)) * 32 * St * St + cube;
                        if (R::is_a(q)) gather.tile(tt::CBIndex::c_21, oa, pg, h * IL, St * St, qj / 2, true);
                        else gather.tile(tt::CBIndex::c_21, ob, pg, h * IL, St * St, qj / 2);
                    }
                }
            }
#endif
        }
    }
#else
    for (uint32_t ui = 0; ui < nunits; ++ui) {
        const uint32_t u = u0 + ui * USTRIDE;
        [[maybe_unused]] const auto [b, xt, h, yt] = t1_unit::decode<St, H, PAIR, T1_PAIR4>(u);   // the mask's and the gather's
        uint32_t page = z_page(u);
        if constexpr (T1PRE) {
            constexpr uint32_t xn_cb = tt::CBIndex::c_1;
            cb_reserve_back(xn_cb, IL * Kt);
            const uint32_t base = get_write_ptr(xn_cb), ntb = get_tile_size(xn_cb);   // the bf16 xn, not z
            for (uint32_t il = 0; il < IL; ++il, page += St * Kt)
                for (uint32_t dt = 0; dt < Kt; ++dt) noc_async_read_page(page + dt, x, base + (dt * IL + il) * ntb);
            noc_async_read_barrier();
            cb_push_back(xn_cb, IL * Kt);
        }
        if constexpr (!T1PRE) {
#if T1OR && T1OR_OVLP
            if (!have_pre_pj) {
                load_pi(b, yt);
                load_pj_row(b, xt, h * IL);
            }
            have_pre_pj = false;
            if constexpr (RB == 1) {
                for (uint32_t il = 0; il < IL; ++il) {
                    if (il >= pre * RB) {
                        issue_rows(page, il, 1);
                        if (il > 0) load_pj_row(b, xt, h * IL + il);
                        finish_rows(1);
                    } else if (il > 0) {
                        load_pj_row(b, xt, h * IL + il);
                    }
                }
            } else {
                for (uint32_t il0 = 0; il0 < IL; il0 += RB) {
                    if (il0 >= pre * RB) {
                        issue_rows(page, il0, RB);
                        if (il0 > 0) load_pj_row(b, xt, h * IL + il0);
                        finish_rows(RB);
                        for (uint32_t ri = 1; ri < RB; ++ri)
                            load_pj_row(b, xt, h * IL + il0 + ri);
                    } else {
                        for (uint32_t ri = 0; ri < RB; ++ri) {
                            const uint32_t il = il0 + ri;
                            if (il > 0) load_pj_row(b, xt, h * IL + il);
                        }
                    }
                }
            }
#elif T1OR
            const uint32_t bx = b * St + xt;
            const uint32_t by = b * St + yt;
            for (uint32_t il0 = 0; il0 < IL; il0 += RB) {
                bool did_read = false;
                const bool need_z = (il0 >= pre * RB);
                if (need_z) {
                    issue_rows(page, il0, RB);
                    did_read = true;
                }
                bool pi_miss = false;
                if (il0 == 0 && !have_pre_pj && by != have_pi) {
                    cb_reserve_back(pi_cb, Kt);
                    uint32_t dst_pi = get_write_ptr(pi_cb);
                    for (uint32_t dt = 0; dt < Kt; ++dt, dst_pi += ptb)
                        noc_async_read_page(by * Kt + dt, pi_acc, dst_pi);
                    have_pi = by;
                    pi_miss = true;
                    did_read = true;
                }
                const bool pj_prefetched = (il0 == 0 && have_pre_pj);
                uint32_t pj_dst0 = 0u;
                bool pj_miss = false;
                if (!pj_prefetched) {
                    cb_reserve_back(pj_cb, Kt);
                    pj_dst0 = get_write_ptr(pj_cb);
                    if (bx != have_pj) {
                        uint32_t d = pj_dst0;
                        for (uint32_t dt = 0; dt < Kt; ++dt, d += ptb)
                            noc_async_read_page(bx * Kt + dt, pj_acc, d);
                        pj_miss = true;
                        did_read = true;
                    }
                }
                if (did_read) {
                    T1P_T(tzb);
                    noc_async_read_barrier();
                    T1P_ADD(Z_BAR, tzb);
                }
                if (pi_miss) cb_push_back(pi_cb, Kt);
                if (!pj_prefetched) {
                    if (pj_miss) {
                        backup_pj_r0(pj_dst0);
                        have_pj = bx;
                        have_pj_slot = pj_dst0;
                    }
                    if (!(T1OR_FAST_COPY && pj_miss && (h * IL + il0) == 0u))
                        patch_pj_row(have_pj_slot, pj_dst0, h * IL + il0);
                    cb_push_back(pj_cb, Kt);
                }
                if (need_z) cb_push_back(x_cb, RB * Kt);
                for (uint32_t ri = 1; ri < RB; ++ri) {
                    cb_reserve_back(pj_cb, Kt);
                    const uint32_t pj_dstr = get_write_ptr(pj_cb);
                    patch_pj_row(have_pj_slot, pj_dstr, h * IL + il0 + ri);
                    cb_push_back(pj_cb, Kt);
                }
            }
            have_pre_pj = false;
#else
            read_rows(page, pre * RB, IL);
#endif
        }
        if constexpr (MASK) {
            const uint32_t scratch = get_write_ptr(mscratch_cb);
            noc_async_read_page((b * St + xt) * St + yt, mk, scratch);
            noc_async_read_barrier();
            cb_reserve_back(m_cb, IL);
            uint32_t d = get_write_ptr(m_cb);
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
            // Row il of a bf16 tile: 16 elements in face (il / 16) * 2 and 16 in the face after it,
            // row il % 16 of each; row 0 of the destination is the first row of faces 0 and 1.
            const uint32_t mtb = get_tile_size(m_cb);   // bf16
            for (uint32_t il = h * IL; il < h * IL + IL; ++il, d += mtb) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(d);
                const uint32_t s0 = (((il >> 4) * 2) * 256 + (il & 15) * 16) / 2;
                for (uint32_t k = 0; k < 8; ++k) {
                    dst[k] = src[s0 + k];
                    dst[128 + k] = src[s0 + 128 + k];
                }
            }
            cb_push_back(m_cb, IL);
        }
        T1P_INC(UNITS);
#if T1SPLIT
        if constexpr (T1GMASK) {
            T1P_T(tk);
            const uint32_t scratch = get_write_ptr(mscratch_cb);
            const uint32_t mk_pg = (b * St + xt) * St + yt;
            if (mk_pg != last_mk_page) {
                noc_async_read_page(mk_pg, mk, scratch);
                noc_async_read_barrier();
                last_mk_page = mk_pg;
            }
            gather.mask(scratch, h * IL);
            T1P_ADD(MASK, tk);
        }
        const bool next = ui + 1 < nunits;
        const uint32_t u_next = u + USTRIDE;
        pre = next ? (T1_ZPIPE == 2 ? (PRE < 2 ? PRE : 2) : PRE) : 0;
#if T1_ZPIPE && defined(T1_GATH_WR) && !T1PRE && !T1OR
        static_assert(PRE * RB * 256 <= 2048 || T1_ZPIPE == 2, "T1_ZPIPE==1 requires st_cb to hold PRE*RB rows");
        uint32_t zpipe_pending = 0;
        if constexpr (T1_ZPIPE == 1) {
            if (next && pre > 0) {
                issue_rows(z_page(u_next), 0, pre * RB);
                zpipe_pending = pre * RB;
            }
        } else if constexpr (T1_ZPIPE == 2) {
            if (next && pre > 0) {
                issue_rows(z_page(u_next), 0, RB);
                zpipe_pending = RB;
            }
        }
#else
#if T1OR && T1OR_OVLP
        if constexpr (T1OR_NO_PRE) {
            pre = 0;
        } else if (next) {
            const auto [bn, xtn, hn, ytn] = t1_unit::decode<St, H, PAIR, T1_PAIR4>(u_next);
#if T1OR_PRE_DEFER == 1
            if (pre > 0) issue_rows(z_page(u_next), 0, pre * RB);
            load_pi(bn, ytn);
            load_pj_row(bn, xtn, hn * IL);
            have_pre_pj = true;
            if (pre > 0) finish_rows(pre * RB);
#elif T1OR_PRE_DEFER == 3
            const uint32_t byn = bn * St + ytn;
            const uint32_t bxn = bn * St + xtn;
            const bool need_pi = (byn != have_pi);
            if (pre > 0) issue_rows(z_page(u_next), 0, pre * RB);
            if (need_pi) {
                cb_reserve_back(pi_cb, Kt);
                uint32_t dst_pi = get_write_ptr(pi_cb);
                for (uint32_t dt = 0; dt < Kt; ++dt, dst_pi += ptb)
                    noc_async_read_page(byn * Kt + dt, pi_acc, dst_pi);
            }
            cb_reserve_back(pj_cb, Kt);
            const uint32_t pj_dst = get_write_ptr(pj_cb);
            const bool need_pj_read = (bxn != have_pj);
            if (need_pj_read) {
                uint32_t d = pj_dst;
                for (uint32_t dt = 0; dt < Kt; ++dt, d += ptb)
                    noc_async_read_page(bxn * Kt + dt, pj_acc, d);
            }
            if (pre > 0) {
                finish_rows(pre * RB);
            } else if (need_pi || need_pj_read) {
                T1P_T(tzb);
                noc_async_read_barrier();
                T1P_ADD(Z_BAR, tzb);
            }
            if (need_pi) {
                cb_push_back(pi_cb, Kt);
                have_pi = byn;
            }
            if (need_pj_read) {
                backup_pj_r0(pj_dst);
                have_pj = bxn;
                have_pj_slot = pj_dst;
            }
            if (!(T1OR_FAST_COPY && need_pj_read && (hn * IL) == 0u))
                patch_pj_row(have_pj_slot, pj_dst, hn * IL);
            cb_push_back(pj_cb, Kt);
            have_pre_pj = true;
#else
            load_pi(bn, ytn);
            load_pj_row(bn, xtn, hn * IL);
            have_pre_pj = true;
            read_rows(z_page(u_next), 0, pre * RB);
#endif
        }
#elif T1OR
        if constexpr (T1OR_NO_PRE) {
            pre = 0;
        } else if (next) {
            const auto [bn, xtn, hn, ytn] = t1_unit::decode<St, H, PAIR, T1_PAIR4>(u_next);
            const uint32_t byn = bn * St + ytn;
            const uint32_t bxn = bn * St + xtn;
            bool did_pre = false;
            bool pi_miss = false;
            if (byn != have_pi) {
                cb_reserve_back(pi_cb, Kt);
                uint32_t dst_pi = get_write_ptr(pi_cb);
                for (uint32_t dt = 0; dt < Kt; ++dt, dst_pi += ptb)
                    noc_async_read_page(byn * Kt + dt, pi_acc, dst_pi);
                have_pi = byn;
                pi_miss = true;
                did_pre = true;
            }
            cb_reserve_back(pj_cb, Kt);
            const uint32_t pj_dst = get_write_ptr(pj_cb);
            bool pj_miss = false;
            if (bxn != have_pj) {
                uint32_t d = pj_dst;
                for (uint32_t dt = 0; dt < Kt; ++dt, d += ptb)
                    noc_async_read_page(bxn * Kt + dt, pj_acc, d);
                pj_miss = true;
                did_pre = true;
            }
            if (pre > 0) {
                issue_rows(z_page(u_next), 0, pre * RB);
                did_pre = true;
            }
            if (did_pre) {
                T1P_T(tzb);
                noc_async_read_barrier();
                T1P_ADD(Z_BAR, tzb);
            }
            if (pi_miss) cb_push_back(pi_cb, Kt);
            if (pj_miss) {
                backup_pj_r0(pj_dst);
                have_pj = bxn;
                have_pj_slot = pj_dst;
            }
            if (!(T1OR_FAST_COPY && pj_miss && (hn * IL) == 0u))
                patch_pj_row(have_pj_slot, pj_dst, hn * IL);
            cb_push_back(pj_cb, Kt);
            if (pre > 0) cb_push_back(x_cb, pre * RB * Kt);
            have_pre_pj = true;
        }
#else
        if (next) read_rows(z_page(u_next), 0, PRE * RB);
#endif
#endif
        const uint32_t cube = xt * St + yt;
        for (uint32_t qi = 0; qi < QN; qi += 2) {
            const uint32_t q = Q0 + map_q(qi);
            using R = t1_q::Route<2 * CT, Q0, QN>;
            const uint32_t pg = (b * R::CT + R::ch(q)) * 32 * St * St + cube;
            if (R::is_a(q)) gather.tile(tt::CBIndex::c_21, oa, pg, h * IL, St * St, qi / 2, true);
            else gather.tile(tt::CBIndex::c_21, ob, pg, h * IL, St * St, qi / 2);
#if T1_ZPIPE == 2 && defined(T1_GATH_WR) && !T1PRE && !T1OR
            if (next && qi == 2 && zpipe_pending) {
                finish_rows(zpipe_pending);
                zpipe_pending = 0;
                if (pre > 1) {
                    issue_rows(z_page(u_next), RB, RB);
                    zpipe_pending = RB;
                }
            }
#endif
            if constexpr (T1ZIL && !T1PRE && !T1_ZPIPE) {
                if (next && pre < NBAR && cb_pages_reservable_at_back(x_cb, RB * Kt)) {
                    read_rows(z_page(u_next), pre * RB, pre * RB + RB);
                    ++pre;
                }
            }
        }
#if T1_ZPIPE && defined(T1_GATH_WR) && !T1PRE && !T1OR
        if (zpipe_pending) finish_rows(zpipe_pending);
#endif
#endif
    }
#endif
#if T1SPLIT
    gather.fini();
    T1P_T(tf);
    noc_async_write_barrier();
    T1P_ADD(FIN, tf);
#ifdef T1PROF
    constexpr auto p_args = TensorAccessorArgs<T1PROF>();
    t1_prof::dump(TensorAccessor(p_args, get_common_arg_val<uint32_t>(T1PROF_CA), 64), 0, gather.stage0);
#endif
#endif
}
