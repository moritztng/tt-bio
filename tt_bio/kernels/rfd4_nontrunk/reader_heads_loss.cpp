// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hardware-SFPU fused RFD4 Heads Flow-Matching + Sequence CE reader (BRISC, ZERO soft-fp!)
// (tt_bio/rfd4/nontrunk_fused.py):
//   - Reads ca_raw, ll_raw, packed_all (2 tiles), and seq_raw (SEQ_WT tiles) under one barrier.
//   - Uses pure integer IEEE-754 ordered-key comparison to find row-wise max logit (zero soft-fp!).
//   - Broadcasts per-row scalars into cb_params and builds 1-hot target sg tiles into cb_onehot,
//     handing ALL floating-point math (FM error/loss/grad, exp, log, div, softmax grad) to TRISC SFPU!
//   - When DO_SEQ=1, waits on 1-tile cb_se_col from TRISC and broadcasts col 0 -> all 32 cols of
//     cb_se_bcast for exact fp32 log(se) and sg/se in TRISC.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t F32_NEG_BIG = 0xF193E593u;  // -1e30f (exp(-1e30) == 0.0f exact)

FORCE_INLINE uint32_t tile_idx(uint32_t r, uint32_t c) {
    return ((r & 16u) << 5) | ((c & 16u) << 4) | ((r & 15u) << 4) | (c & 15u);
}

// Monotonic signed-int32 order key for IEEE-754 float32 bit patterns (exact float max in 2 int ops!).
FORCE_INLINE int32_t f32_order_key(uint32_t bits) {
    int32_t s = static_cast<int32_t>(bits);
    return s ^ ((s >> 31) & 0x7FFFFFFF);
}

// Exact integer decoder for non-negative float32 class index (round-to-nearest, zero soft-fp!).
FORCE_INLINE uint32_t f32_bits_to_u32_round(uint32_t bits) {
    if ((bits & 0x7FFFFFFFu) == 0u || (bits & 0x80000000u) != 0u) {
        return 0u;
    }
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    if (exp < 0) {
        return (exp == -1) ? 1u : 0u;
    }
    const uint32_t mant = (bits & 0x7FFFFFu) | 0x800000u;
    if (exp >= 23) {
        return (exp < 31) ? (mant << static_cast<uint32_t>(exp - 23)) : 0xFFFFFFFFu;
    }
    const uint32_t shift = static_cast<uint32_t>(23 - exp);
    return (mant + (1u << (shift - 1u))) >> shift;
}

// Fill row r cols [0..D-1] with val and cols [D..31] with 0.
FORCE_INLINE void fill_row_masked(uint32_t* tile, uint32_t r, uint32_t D, uint32_t val) {
    const uint32_t base0 = ((r & 16u) << 5) | ((r & 15u) << 4);
    const uint32_t base1 = base0 + 256u;
    const uint32_t d0 = (D < 16u) ? D : 16u;
    for (uint32_t c = 0; c < d0; ++c) tile[base0 + c] = val;
    for (uint32_t c = d0; c < 16u; ++c) tile[base0 + c] = 0u;
    const uint32_t d1 = (D > 16u) ? (D - 16u) : 0u;
    for (uint32_t c = 0; c < d1; ++c) tile[base1 + c] = val;
    for (uint32_t c = d1; c < 16u; ++c) tile[base1 + c] = 0u;
}

FORCE_INLINE void fill_row_all(uint32_t* tile, uint32_t r, uint32_t val) {
    const uint32_t base0 = ((r & 16u) << 5) | ((r & 15u) << 4);
    const uint32_t base1 = base0 + 256u;
#pragma GCC unroll 8
    for (uint32_t c = 0; c < 16u; ++c) {
        tile[base0 + c] = val;
        tile[base1 + c] = val;
    }
}

FORCE_INLINE void zero_tile(uint32_t* tile) {
    for (uint32_t i = 0; i < 1024u; ++i) {
        tile[i] = 0u;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t ca_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t ll_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t seq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t pack_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_trs = get_arg_val<uint32_t>(1);

    constexpr uint32_t DO_SEQ = get_compile_time_arg_val(0);
    constexpr uint32_t C_SEQ = get_compile_time_arg_val(1);
    constexpr uint32_t D_CA = get_compile_time_arg_val(2);
    constexpr uint32_t D_LL = get_compile_time_arg_val(3);
    constexpr uint32_t SEQ_WT = get_compile_time_arg_val(4);
    constexpr uint32_t N_PARAMS = (DO_SEQ != 0) ? 10u : 6u;
    if (num_trs == 0) {
        return;
    }

    constexpr uint32_t cb_ca = tt::CBIndex::c_0;
    constexpr uint32_t cb_ll = tt::CBIndex::c_1;
    constexpr uint32_t cb_seq = tt::CBIndex::c_2;
    constexpr uint32_t cb_pack = tt::CBIndex::c_3;
    constexpr uint32_t cb_params = tt::CBIndex::c_4;
    constexpr uint32_t cb_onehot = tt::CBIndex::c_5;
    constexpr uint32_t cb_se_col = tt::CBIndex::c_7;
    constexpr uint32_t cb_se_bcast = tt::CBIndex::c_8;

    constexpr auto ca_args = TensorAccessorArgs<5>();
    constexpr auto ll_args = TensorAccessorArgs<ca_args.next_compile_time_args_offset()>();
    constexpr auto seq_args = TensorAccessorArgs<ll_args.next_compile_time_args_offset()>();
    constexpr auto pk_args = TensorAccessorArgs<seq_args.next_compile_time_args_offset()>();

    const auto sca = TensorAccessor(ca_args, ca_addr);
    const auto sll = TensorAccessor(ll_args, ll_addr);
    const auto sseq = TensorAccessor(seq_args, seq_addr);
    const auto spk = TensorAccessor(pk_args, pack_addr);

    for (uint32_t k = 0; k < num_trs; ++k) {
        const uint32_t page = first_tr + k;

        cb_reserve_back(cb_ca, 1);
        cb_reserve_back(cb_ll, 1);
        cb_reserve_back(cb_pack, 2);
        const uint32_t l1_ca = get_write_ptr(cb_ca);
        const uint32_t l1_ll = get_write_ptr(cb_ll);
        const uint32_t l1_pk = get_write_ptr(cb_pack);
        noc_async_read_page(page, sca, l1_ca);
        noc_async_read_page(page, sll, l1_ll);
        noc_async_read_page(page * 2u, spk, l1_pk);
        noc_async_read_page(page * 2u + 1u, spk, l1_pk + 4096u);
        uint32_t l1_seq = 0;
        if constexpr (DO_SEQ != 0) {
            cb_reserve_back(cb_seq, SEQ_WT);
            l1_seq = get_write_ptr(cb_seq);
            const uint32_t seq_base = page * SEQ_WT;
            for (uint32_t t = 0; t < SEQ_WT; ++t) {
                noc_async_read_page(seq_base + t, sseq, l1_seq + t * 4096u);
            }
        }
        noc_async_read_barrier();

        cb_reserve_back(cb_params, N_PARAMS);
        uint32_t* p_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_params));
        uint32_t* p_omt_ca   = p_base + 0u * 1024u;
        uint32_t* p_alpha_ca = p_base + 1u * 1024u;
        uint32_t* p_gsc_ca   = p_base + 2u * 1024u;
        uint32_t* p_omt_ll   = p_base + 3u * 1024u;
        uint32_t* p_alpha_ll = p_base + 4u * 1024u;
        uint32_t* p_gsc_ll   = p_base + 5u * 1024u;

        uint32_t* pk0 = reinterpret_cast<uint32_t*>(l1_pk);
        uint32_t* pk1 = pk0 + 1024u;

        uint32_t* p_mx = nullptr;
        uint32_t* p_ztgt = nullptr;
        uint32_t* p_sl = nullptr;
        uint32_t* p_sg = nullptr;
        uint32_t* oh_base = nullptr;
        uint32_t* sq = nullptr;

        if constexpr (DO_SEQ != 0) {
            p_mx   = p_base + 6u * 1024u;
            p_ztgt = p_base + 7u * 1024u;
            p_sl   = p_base + 8u * 1024u;
            p_sg   = p_base + 9u * 1024u;
            zero_tile(p_ztgt);
            zero_tile(p_sl);

            cb_reserve_back(cb_onehot, SEQ_WT);
            oh_base = reinterpret_cast<uint32_t*>(get_write_ptr(cb_onehot));
            const uint32_t oh_words = SEQ_WT * 1024u;
            for (uint32_t i = 0; i < oh_words; ++i) {
                oh_base[i] = 0u;
            }
            sq = reinterpret_cast<uint32_t*>(l1_seq);
        }

        for (uint32_t r = 0; r < 32u; ++r) {
            const uint32_t rbase0 = ((r & 16u) << 5) | ((r & 15u) << 4);
            const uint32_t rbase1 = rbase0 + 256u;

            // Read all packed per-row scalars BEFORE zeroing pk0 cols [D_CA..31].
            const uint32_t omt_ca   = pk0[rbase0 + 3u];
            const uint32_t alpha_ca = pk0[rbase0 + 4u];
            const uint32_t gsc_ca   = pk0[rbase0 + 5u];
            const uint32_t omt_ll   = pk0[rbase0 + 6u];
            const uint32_t alpha_ll = pk0[rbase0 + 7u];
            const uint32_t gsc_ll   = pk0[rbase0 + 8u];
            const uint32_t tgt_bits = pk0[rbase0 + 9u];
            const uint32_t sl_bits  = pk0[rbase0 + 10u];
            const uint32_t sg_bits  = pk0[rbase0 + 11u];

            // Zero padded cols in pk0 [D_CA..31] and pk1 [D_LL..31] so TRISC err == 0 outside D.
            for (uint32_t c = D_CA; c < 16u; ++c) pk0[rbase0 + c] = 0u;
            for (uint32_t c = 0u; c < 16u; ++c) pk0[rbase1 + c] = 0u;
            if constexpr (D_LL < 32u) {
                if constexpr (D_LL < 16u) {
                    for (uint32_t c = D_LL; c < 16u; ++c) pk1[rbase0 + c] = 0u;
                    for (uint32_t c = 0u; c < 16u; ++c) pk1[rbase1 + c] = 0u;
                } else {
                    for (uint32_t c = D_LL - 16u; c < 16u; ++c) pk1[rbase1 + c] = 0u;
                }
            }

            fill_row_masked(p_omt_ca,   r, D_CA, omt_ca);
            fill_row_masked(p_alpha_ca, r, D_CA, alpha_ca);
            fill_row_masked(p_gsc_ca,   r, D_CA, gsc_ca);
            fill_row_masked(p_omt_ll,   r, D_LL, omt_ll);
            fill_row_masked(p_alpha_ll, r, D_LL, alpha_ll);
            fill_row_masked(p_gsc_ll,   r, D_LL, gsc_ll);

            if constexpr (DO_SEQ != 0) {
                const bool active = ((sl_bits & 0x7FFFFFFFu) != 0u) || ((sg_bits & 0x7FFFFFFFu) != 0u);
                if (active) {
                    const uint32_t tgt = f32_bits_to_u32_round(tgt_bits);
                    int32_t best_k = static_cast<int32_t>(0x80000000u);
                    uint32_t best_bits = 0xFF7FFFFFu;  // -FLT_MAX
                    for (uint32_t t = 0; t < SEQ_WT; ++t) {
                        uint32_t* sq_t = sq + (t << 10);
                        const uint32_t c_base = t << 5;
                        const uint32_t c_end = (c_base + 32u <= C_SEQ) ? 32u : (C_SEQ - c_base);
                        const uint32_t e0 = (c_end < 16u) ? c_end : 16u;
                        for (uint32_t cl = 0; cl < e0; ++cl) {
                            const uint32_t u = sq_t[rbase0 + cl];
                            const int32_t ok = f32_order_key(u);
                            if (ok > best_k) {
                                best_k = ok;
                                best_bits = u;
                            }
                        }
                        for (uint32_t cl = e0; cl < 16u; ++cl) {
                            sq_t[rbase0 + cl] = F32_NEG_BIG;
                        }
                        const uint32_t e1 = (c_end > 16u) ? (c_end - 16u) : 0u;
                        for (uint32_t cl = 0; cl < e1; ++cl) {
                            const uint32_t u = sq_t[rbase1 + cl];
                            const int32_t ok = f32_order_key(u);
                            if (ok > best_k) {
                                best_k = ok;
                                best_bits = u;
                            }
                        }
                        for (uint32_t cl = e1; cl < 16u; ++cl) {
                            sq_t[rbase1 + cl] = F32_NEG_BIG;
                        }
                    }
                    fill_row_all(p_mx, r, best_bits);
                    if (tgt < C_SEQ) {
                        const uint32_t tt = tgt >> 5;
                        const uint32_t tc = tgt & 31u;
                        const uint32_t tidx = tile_idx(r, tc);
                        p_ztgt[rbase0] = sq[(tt << 10) + tidx];
                        oh_base[(tt << 10) + tidx] = sg_bits;
                    } else {
                        // tgt out of range -> z_tgt - mx == 0.0f
                        p_ztgt[rbase0] = best_bits;
                    }
                    p_sl[rbase0] = sl_bits;
                    fill_row_all(p_sg, r, sg_bits);
                } else {
                    // Inactive / padded row: force safe finite values (se=1, loss=0, grad=0).
                    for (uint32_t t = 0; t < SEQ_WT; ++t) {
                        fill_row_all(sq + (t << 10), r, F32_NEG_BIG);
                    }
                    sq[rbase0] = 0u;  // 0.0f -> exp(0 - 0) == 1.0f -> se == 1.0f
                    fill_row_all(p_mx, r, 0u);
                    p_ztgt[rbase0] = 0u;
                    p_sl[rbase0] = 0u;
                    fill_row_all(p_sg, r, 0u);
                }
            }
        }
        asm volatile("" ::: "memory");

        cb_push_back(cb_ca, 1);
        cb_push_back(cb_ll, 1);
        cb_push_back(cb_pack, 2);
        cb_push_back(cb_params, N_PARAMS);
        if constexpr (DO_SEQ != 0) {
            cb_push_back(cb_seq, SEQ_WT);
            cb_push_back(cb_onehot, SEQ_WT);

            // Wait for TRISC row-summed se (col 0 of cb_se_col), broadcast -> all 32 cols of cb_se_bcast.
            cb_wait_front(cb_se_col, 1);
            cb_reserve_back(cb_se_bcast, 1);
            const uint32_t* se_in = reinterpret_cast<const uint32_t*>(get_read_ptr(cb_se_col));
            uint32_t* se_out = reinterpret_cast<uint32_t*>(get_write_ptr(cb_se_bcast));
            for (uint32_t r = 0; r < 32u; ++r) {
                const uint32_t rbase0 = ((r & 16u) << 5) | ((r & 15u) << 4);
                fill_row_all(se_out, r, se_in[rbase0]);
            }
            asm volatile("" ::: "memory");
            cb_pop_front(cb_se_col, 1);
            cb_push_back(cb_se_bcast, 1);
        }
    }
}
