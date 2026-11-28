// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// triangle attention tail, weights resident: out = [z +] (o * sigmoid(g)) @ Wo, one output row tile
// (Kt in, Nt out) per unit. The gate runs in DST: g is copied in, sigmoid applied, and o multiplied
// on the FPU with the sigmoid moved to srcA, so sigmoid(g) is never packed. The product is packed to
// bf16 (c_4) for the matmul, which takes the whole K in one block, Nt in DW-wide strips. With RESID
// the projection is packed to bf16 (c_5) and z added on the FPU, the order production's add_ uses.
// RNE bit 0 rounds the gated product to nearest-even before its pack (the pack truncates), bit 1
// the output. RNE bit 2 (the pair-RNE switch, rne_add.PAIR) makes each residual sum exact: z and the update
// unpacked into DST, added by the SFPU in float32 and rounded once to nearest-even (`exact_sum_rne`). The FPU
// add_tiles follows its narrowest operand and breaks ties away from zero, so bit 1 after it changes nothing and
// every tri-att residual pushed z outward (state/opendde-v2/evidence/confshift.md). KB1 takes K one tile per DST pass and sums the passes in the packer (fp32 L1
// accumulate into c_6), the order ttnn's matmul uses at in0_block_w 1: on Wormhole, fp32 DST
// accumulation across a multi-tile K block writes rare elements off by exactly 1, 2 or 4.
// OBIAS (KB1 only) seeds that fp32 sum with the out projection's bias: c_7 holds Nt bias tiles with
// every row equal to b, packed into c_6 before the first K pass, so the bias is added exactly in fp32
// and rounded once with the sum.
// TRANS = R (KB1, no RESID): every R units are one R x 32 block of the ending block's update; the writer
// shuffles it into z^T's orientation (c_18) beside the z tiles it lands on (c_3), one channel tile of
// 32 at a time, and the sums come back here: add_tiles into the 32-bit DEST packed to bf16, the
// arithmetic of pair_transpose_add, so the bytes are the two-program path's.
// TAIL_PG (lever triatt_tail_pg, Blackhole; no OBIAS, bf16 g, RNE bits 0 and 1 off): the gate runs on the PACKER
// thread's SFPU while the FPU projects. A gate pass copies two o and two g tiles into one fp32 dest half and the
// packer multiplies o by sigmoid(g) there (trimul_in_t1's T1FGATE pattern) and packs x; between two gate passes the
// math thread projects two output tiles of the row BEFORE, all of K in one dest pass. With RESID the pass starts from
// z copied into the fp32 dest, so z + update is rounded once (nearest-even, by the packer's SFPU: the pack itself
// truncates) and the residual costs no SFPU add. Before,
// sigmoid, residual add and projection ran one after another on the math thread (43k cycles a row tile at c 512,
// 12k of them matmul). The product is exact in fp32 instead of sigmoid(g) cut to bf16 first, K sums in dest
// instead of the packer, and z joins the sum first: not bit-identical, graded against float64.
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/sfpu_split_includes.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "../trimul_gin_moved/sigmoid_poly.hpp"
#if defined(TAIL_PG) && defined(TRISC_PACK)
#include "llk_math_eltwise_unary_sfpu_silu.h"   // the packer-side SFPU init, as trimul_in_t1's T1_PSIG
#endif
#ifndef TAIL_ABL
#define TAIL_ABL 0   // bench-only stage skips (triatt_qkv.TAIL_ABL), 0 in production
#endif
#ifndef TAIL_PG_SEQ
#define TAIL_PG_SEQ 0   // bench only (triatt_qkv.TAIL_PG_SEQ): a row's gate before its own strips, the base handshake order
#endif
#ifndef TPIPE_H
#define TPIPE_H 0   // half-tile (16-tile) z_cb double-buffering in TRANS (writer_t.cpp)
#endif

ALWI void sigmoid_bf16_tile(uint32_t idst) {
    MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, false>(idst, (int)VectorMode::RC)));
}

// out <- round_rne_bf16(z + u) for n tiles, two a DST batch (z and u side by side in a 32-bit DST). Leaves
// srcA in z_cb's format and the SFPU programmed for the add: the caller re-inits its sigmoid.
ALWI void exact_sum_rne(uint32_t z_cb, uint32_t u_cb, uint32_t z0, uint32_t u0, uint32_t n, uint32_t out_cb) {
    for (uint32_t j = 0; j < n; j += 2) {
        const uint32_t r = n - j < 2 ? n - j : 2;
        tile_regs_acquire();
        copy_tile_to_dst_init_short_with_dt(u_cb, z_cb);
        for (uint32_t i = 0; i < r; ++i) copy_tile(z_cb, z0 + j + i, i);
        copy_tile_to_dst_init_short_with_dt(z_cb, u_cb);
        for (uint32_t i = 0; i < r; ++i) copy_tile(u_cb, u0 + j + i, 2 + i);
        add_binary_tile_init();
        for (uint32_t i = 0; i < r; ++i) add_binary_tile(i, 2 + i, i);
        for (uint32_t i = 0; i < r; ++i) round_bf16_rne_tile(i);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < r; ++i) pack_tile(i, out_cb);
        tile_regs_release();
    }
    copy_tile_to_dst_init_short_with_dt(u_cb, z_cb);
}

#ifdef TAIL_PG
// x tiles k0, k0 + 1 of the row being gated <- o * sigmoid(g), the SFPU work on the packer's dest half.
template <uint32_t V>
ALWI void pg_gate(uint32_t o_cb, uint32_t g_cb, uint32_t x_cb, uint32_t k0) {
    tile_regs_acquire();
    if constexpr (!(TAIL_ABL & 1)) {
        copy_tile_to_dst_init_short(o_cb);
        copy_tile(o_cb, k0, 0);
        copy_tile(o_cb, k0 + 1, 1);
        copy_tile(g_cb, k0, 2);
        copy_tile(g_cb, k0 + 1, 3);
    }
    tile_regs_commit();
    PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                     p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
    if constexpr (!(TAIL_ABL & 1)) {
        gate_poly_tile_pack<V, 2>(0);
        gate_poly_tile_pack<V, 2>(1);
        round_bf16_rne_tile_pack(0);   // the pack truncates: round the fp32 product once, nearest-even
        round_bf16_rne_tile_pack(1);
    }
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_tile<true>(0, x_cb, k0);
    pack_tile<true>(1, x_cb, k0 + 1);
    tile_regs_release();
}

// Output tiles n0, n0 + 1 of the row at x_cb's front: [z +] x @ Wo, all of K in one dest pass.
template <uint32_t Kt, uint32_t Nt, bool SEED>
ALWI void pg_strip(uint32_t x_cb, uint32_t w_cb, uint32_t z_cb, uint32_t out_cb, uint32_t n0) {
    tile_regs_acquire();
    if constexpr (SEED) {
        copy_tile_to_dst_init_short(z_cb);
        copy_tile(z_cb, n0, 0);
        copy_tile(z_cb, n0 + 1, 1);
    }
    mm_block_init_short(x_cb, w_cb, false, 2, 1, Kt);
    if constexpr (!(TAIL_ABL & 2)) {
        for (uint32_t k = 0; k < Kt; ++k) matmul_block(x_cb, w_cb, k, k * Nt + n0, 0, false, 2, 1, Kt);
    }
    tile_regs_commit();
    if constexpr (SEED) {   // z + update, rounded once; the packer's SFPU is idle between two gate passes
        PACK(TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK),
                         p_stall::STALL_ON_ZERO));
        PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
        round_bf16_rne_tile_pack(0);
        round_bf16_rne_tile_pack(1);
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    } else {   // the z^T form's update packs as the base tail's does (its block-end sums use the MATH SFPU)
        tile_regs_wait();
    }
    pack_tile<true>(0, out_cb, n0);
    pack_tile<true>(1, out_cb, n0 + 1);
    tile_regs_release();
}
#endif

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t RESID = get_compile_time_arg_val(2);
    constexpr uint32_t SIGPOLY = get_compile_time_arg_val(3);
    constexpr uint32_t RNE = get_compile_time_arg_val(4);
    constexpr uint32_t DW = get_compile_time_arg_val(5);
    constexpr uint32_t KB1 = get_compile_time_arg_val(6);
    constexpr uint32_t OBIAS = get_compile_time_arg_val(7);
    constexpr uint32_t GB8 = get_compile_time_arg_val(8);   // g is bfp8: srcA takes g's format for the copy only
    constexpr uint32_t TRANS = get_compile_time_arg_val(9);
    constexpr uint32_t RB = TRANS ? TRANS : 1;   // b rows per TRANS unit, never a zero divisor
    constexpr uint32_t GRAN = get_compile_time_arg_val(10);
    const uint32_t nunits = get_arg_val<uint32_t>(0);

    constexpr uint32_t w_cb = tt::CBIndex::c_0;
    constexpr uint32_t o_cb = tt::CBIndex::c_1;
    constexpr uint32_t g_cb = tt::CBIndex::c_2;
    constexpr uint32_t z_cb = tt::CBIndex::c_3;
    constexpr uint32_t x_cb = tt::CBIndex::c_4;
    constexpr uint32_t u_cb = tt::CBIndex::c_5;
    constexpr uint32_t acc_cb = tt::CBIndex::c_6;
    constexpr uint32_t b_cb = tt::CBIndex::c_7;
    constexpr uint32_t out_cb = tt::CBIndex::c_16;
    constexpr uint32_t mm_cb = KB1 ? acc_cb : RESID ? u_cb : out_cb;
    constexpr uint32_t sum_cb = KB1 ? acc_cb : u_cb;   // the update the residual add reads

    mm_init(x_cb, w_cb, KB1 ? x_cb : mm_cb);
    sigmoid_tile_init();
    cb_wait_front(w_cb, Kt * Nt);
    if constexpr (OBIAS) cb_wait_front(b_cb, Nt);

#ifdef TAIL_PG
    static_assert(Kt % 2 == 0 && Nt % 2 == 0 && !OBIAS && !GB8 && !(RNE & 3) && !(RESID && TRANS),
                  "TAIL_PG: see the header");
    constexpr uint32_t PAIRS = (Kt > Nt ? Kt : Nt) / 2;
    PACK((llk_math_eltwise_unary_sfpu_silu_init<true>()));   // the packer thread's SFPU address modes
    pack_reconfig_data_format(x_cb);   // x, the output and the z^T sums are all bf16
    if (nunits && !TAIL_PG_SEQ) {   // row 0's gate has no projection to overlap
        cb_wait_front(g_cb, Kt);
        cb_wait_front(o_cb, Kt);
        cb_reserve_back(x_cb, Kt);
        for (uint32_t k0 = 0; k0 < Kt; k0 += 2) pg_gate<SIGPOLY>(o_cb, g_cb, x_cb, k0);
        cb_push_back(x_cb, Kt);
        cb_pop_front(g_cb, Kt);
        cb_pop_front(o_cb, Kt);
    }
#endif
    for (uint32_t u = 0; u < nunits; ++u) {
#ifdef TAIL_PG
        // row u's projection, each strip beside one gate pass of row u + 1
        const bool next = !TAIL_PG_SEQ && u + 1 < nunits;
        if constexpr (TAIL_PG_SEQ) {
            cb_wait_front(g_cb, Kt);
            cb_wait_front(o_cb, Kt);
            cb_reserve_back(x_cb, Kt);
            for (uint32_t k0 = 0; k0 < Kt; k0 += 2) pg_gate<SIGPOLY>(o_cb, g_cb, x_cb, k0);
            cb_push_back(x_cb, Kt);
            cb_pop_front(g_cb, Kt);
            cb_pop_front(o_cb, Kt);
        }
        cb_wait_front(x_cb, Kt);
        if constexpr (RESID) cb_wait_front(z_cb, Nt);
        cb_reserve_back(out_cb, Nt);
        if (next) {
            cb_wait_front(g_cb, Kt);
            cb_wait_front(o_cb, Kt);
            cb_reserve_back(x_cb, Kt);
        }
        for (uint32_t i = 0; i < PAIRS; ++i) {
            if (next && 2 * i < Kt) pg_gate<SIGPOLY>(o_cb, g_cb, x_cb, 2 * i);
            if (2 * i < Nt) pg_strip<Kt, Nt, RESID && !(TAIL_ABL & 16)>(x_cb, w_cb, z_cb, out_cb, 2 * i);
        }
        if (next) {
            cb_push_back(x_cb, Kt);
            cb_pop_front(g_cb, Kt);
            cb_pop_front(o_cb, Kt);
        }
        cb_push_back(out_cb, Nt);
        cb_pop_front(x_cb, Kt);
        if constexpr (RESID) cb_pop_front(z_cb, Nt);
#else
        // gate: x = o * sigmoid(g)
        cb_wait_front(g_cb, Kt);
        cb_wait_front(o_cb, Kt);
        cb_reserve_back(x_cb, Kt);
        if constexpr (KB1) {
            reconfig_data_format(g_cb, o_cb);
            pack_reconfig_data_format(x_cb);
        }
        for (uint32_t k0 = 0; k0 < Kt && !(TAIL_ABL & 1); k0 += DW) {
            tile_regs_acquire();
            if constexpr (GB8) reconfig_data_format_srca(o_cb, g_cb);
            copy_tile_to_dst_init_short(g_cb);
            for (uint32_t i = 0; i < DW; ++i) copy_tile(g_cb, k0 + i, i);
            for (uint32_t i = 0; i < DW; ++i) {
                if constexpr (SIGPOLY) sigmoid_poly_tile(i);
                else sigmoid_bf16_tile(i);
            }
            if constexpr (GB8) reconfig_data_format_srca(g_cb, o_cb);
            binary_dest_reuse_tiles_init<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(o_cb);
            for (uint32_t i = 0; i < DW; ++i)
                binary_dest_reuse_tiles<EltwiseBinaryType::ELWMUL, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(
                    o_cb, k0 + i, i);
            if constexpr (RNE & 1) {
                for (uint32_t i = 0; i < DW; ++i) round_bf16_rne_tile(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DW; ++i) pack_tile(i, x_cb);
            tile_regs_release();
        }
        cb_push_back(x_cb, Kt);
        cb_pop_front(g_cb, Kt);
        cb_pop_front(o_cb, Kt);

        // projection: x @ Wo, all of K in one block
        cb_wait_front(x_cb, Kt);
        cb_reserve_back(mm_cb, Nt);
        mm_block_init_short(x_cb, w_cb, false, DW, 1, Kt);
        if constexpr (KB1) {
            pack_reconfig_data_format(acc_cb);
            for (uint32_t n0 = 0; n0 < Nt && !(TAIL_ABL & 2); n0 += DW) {
                if constexpr (OBIAS) {
                    tile_regs_acquire();
                    copy_tile_to_dst_init_short(b_cb);
                    for (uint32_t i = 0; i < DW; ++i) copy_tile(b_cb, n0 + i, i);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(0);
                    for (uint32_t i = 0; i < DW; ++i) pack_tile<true>(i, acc_cb, n0 + i);
                    tile_regs_release();
                    mm_block_init_short(x_cb, w_cb, false, DW, 1, Kt);
                }
                for (uint32_t k = 0; k < Kt; ++k) {
                    tile_regs_acquire();
                    matmul_block(x_cb, w_cb, k, k * Nt + n0, 0, false, DW, 1, Kt);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_l1_acc(OBIAS || k > 0);
                    for (uint32_t i = 0; i < DW; ++i) pack_tile<true>(i, acc_cb, n0 + i);
                    tile_regs_release();
                }
            }
            pack_reconfig_l1_acc(0);
            pack_reconfig_data_format(out_cb);
        } else
        for (uint32_t n0 = 0; n0 < Nt; n0 += DW) {
            tile_regs_acquire();
            for (uint32_t k = 0; k < Kt; ++k) matmul_block(x_cb, w_cb, k, k * Nt + n0, 0, false, DW, 1, Kt);
            if constexpr (!RESID && (RNE & 2)) {
                for (uint32_t i = 0; i < DW; ++i) round_bf16_rne_tile(i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < DW; ++i) pack_tile(i, mm_cb);
            tile_regs_release();
        }
        cb_push_back(mm_cb, Nt);
        cb_pop_front(x_cb, Kt);

        if constexpr (KB1 && !RESID) {   // the fp32 sum to the bf16 output
            cb_wait_front(acc_cb, Nt);
            cb_reserve_back(out_cb, Nt);
            copy_tile_to_dst_init_short_with_dt(x_cb, acc_cb);
            for (uint32_t n0 = 0; n0 < Nt; n0 += DW) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DW; ++i) copy_tile(acc_cb, n0 + i, i);
                if constexpr (RNE & 2) {
                    for (uint32_t i = 0; i < DW; ++i) round_bf16_rne_tile(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DW; ++i) pack_tile(i, out_cb);
                tile_regs_release();
            }
            cb_push_back(out_cb, Nt);
            cb_pop_front(acc_cb, Nt);
        }

        if constexpr (RESID) {
            cb_wait_front(sum_cb, Nt);
            cb_wait_front(z_cb, Nt);
            cb_reserve_back(out_cb, Nt);
            if constexpr (KB1) reconfig_data_format(z_cb, acc_cb);
            if constexpr (TAIL_ABL & 16) {
            } else if constexpr (RNE & 4) {
                exact_sum_rne(z_cb, sum_cb, 0, 0, Nt, out_cb);
                sigmoid_tile_init();
            } else {
            add_tiles_init(z_cb, sum_cb);
            for (uint32_t n0 = 0; n0 < Nt; n0 += DW) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < DW; ++i) add_tiles(z_cb, sum_cb, n0 + i, n0 + i, i);
                if constexpr (RNE & 2) {
                    for (uint32_t i = 0; i < DW; ++i) round_bf16_rne_tile(i);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < DW; ++i) pack_tile(i, out_cb);
                tile_regs_release();
            }
            }
            cb_push_back(out_cb, Nt);
            cb_pop_front(sum_cb, Nt);
            cb_pop_front(z_cb, Nt);
        }
#endif   // TAIL_PG
        if constexpr (TRANS) {
            if (u % RB == RB - 1) {
                constexpr uint32_t t_cb = tt::CBIndex::c_18, s_cb = tt::CBIndex::c_17;
                reconfig_data_format(z_cb, t_cb);
                pack_reconfig_data_format(s_cb);
                add_tiles_init(z_cb, t_cb);
                for (uint32_t n = 0; n < Nt; ++n) {
                    cb_wait_front(t_cb, 32);
                    if constexpr (TPIPE_H) {
                        for (uint32_t h = 0; h < 2; ++h) {
                            cb_wait_front(z_cb, 16);
                            for (uint32_t q = 0; q < 16; q += GRAN) {
                                cb_reserve_back(s_cb, GRAN);
                                if constexpr (TAIL_ABL & 128) {
                                } else if constexpr (RNE & 4) {
                                    exact_sum_rne(z_cb, t_cb, q, h * 16 + q, GRAN, s_cb);
                                } else {
                                    tile_regs_acquire();
                                    for (uint32_t j = 0; j < GRAN; ++j) add_tiles(z_cb, t_cb, q + j, h * 16 + q + j, j);
                                    tile_regs_commit();
                                    tile_regs_wait();
                                    for (uint32_t j = 0; j < GRAN; ++j) pack_tile(j, s_cb);
                                    tile_regs_release();
                                }
                                if (q + GRAN == 16) {
                                    cb_pop_front(z_cb, 16);
                                    if (h == 1) cb_pop_front(t_cb, 32);
                                }
                                cb_push_back(s_cb, GRAN);
                            }
                        }
                    } else {
                    cb_wait_front(z_cb, 32);
                    for (uint32_t q = 0; q < 32; q += GRAN) {
                        cb_reserve_back(s_cb, GRAN);
                        if constexpr (TAIL_ABL & 128) {
                        } else if constexpr (RNE & 4) {
                            exact_sum_rne(z_cb, t_cb, q, q, GRAN, s_cb);
                        } else {
                        tile_regs_acquire();
                        for (uint32_t j = 0; j < GRAN; ++j) add_tiles(z_cb, t_cb, q + j, q + j, j);
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t j = 0; j < GRAN; ++j) pack_tile(j, s_cb);
                        tile_regs_release();
                        }
                        if (q + GRAN == 32) {
                            cb_pop_front(t_cb, 32);
                            cb_pop_front(z_cb, 32);
                        }
                        cb_push_back(s_cb, GRAN);
                    }
                    }
                }
                sigmoid_tile_init();
            }
        }
    }
}
