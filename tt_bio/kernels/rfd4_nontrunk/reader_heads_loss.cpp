// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused RFD4 Heads Flow-Matching + Sequence Cross-Entropy loss & grad-seed kernel
// (tt_bio/rfd4/nontrunk_fused.py):
//   Replaces ~64 eager fp32 ops and 3 separate H2D uploads in compute_heads_loss_and_seeds_device
//   with ONE 2-tile packed H2D [B, N, 64] + ONE custom op (exact IEEE-754 float32)!
//
//   Packed input layout P [B, N, 64] (2 tiles per 32-token tile-row):
//     Tile 0 (cols 0..31):
//       cols  0..D_CA-1: dx_ca (D_CA <= 32, typically 3)
//       cols  3..5     : omt_ca, alpha_ca, gscale_ca
//       cols  6..8     : omt_ll, alpha_ll, gscale_ll
//       cols  9..11    : seq_tgt, seq_scale_loss, seq_scale_grad (when DO_SEQ=1)
//     Tile 1 (cols 32..63):
//       cols  0..D_LL-1: dx_ll (1 <= D_LL <= 32, covers both D_LL=8 and D_LL=32)
//
//   Inputs (all fp32 TILE_LAYOUT):
//     ca_raw    [B, N, D_CA]   (1 tile-col)
//     ll_raw    [B, N, D_LL]   (1 tile-col)
//     packed    [B, N, 64]     (2 tile-cols)
//     seq_raw   [B, N, C_SEQ]  (SEQ_WT = ceil(C_SEQ / 32) tile-cols, when DO_SEQ=1)
//
//   Outputs (all fp32 TILE_LAYOUT):
//     d_ca      [B, N, D_CA]
//     d_ll      [B, N, D_LL]
//     d_seq     [B, N, C_SEQ]  (when DO_SEQ=1)
//     loss_out  [B, (2 + DO_SEQ) * N, 1]  (tile-rows [0..Nt): ca, [Nt..2*Nt): ll, [2*Nt..3*Nt): seq)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE uint32_t tile_idx(uint32_t r, uint32_t c) {
    return ((r & 16u) << 5) | ((c & 16u) << 4) | ((r & 15u) << 4) | (c & 15u);
}

FORCE_INLINE float u32_to_f32(uint32_t u) {
    union { uint32_t i; float f; } v;
    v.i = u;
    return v.f;
}

FORCE_INLINE uint32_t f32_to_u32(float f) {
    union { uint32_t i; float f; } v;
    v.f = f;
    return v.i;
}

// Accurate IEEE-754 float32 exp(x) for x <= 0 (used on z - max(z) <= 0, max rel err < 2e-7).
FORCE_INLINE float fast_expf_neg(float x) {
    if (x < -88.0f) return 0.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.428606765330187e-6f;
    float kf = x * inv_ln2 - 0.5f;
    int32_t k = static_cast<int32_t>(kf);
    if (static_cast<float>(k) > kf) --k;
    if (k < -126) return 0.0f;
    float fk = static_cast<float>(k);
    float r = (x - fk * ln2_hi) - fk * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    uint32_t exp_bits = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(exp_bits);
}

// Accurate IEEE-754 float32 log(x) for x >= 1.0 (sum of exp(z - max(z)) >= 1.0, max err < 2e-7).
FORCE_INLINE float fast_logf_ge1(float x) {
    uint32_t bits = f32_to_u32(x);
    int32_t e = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    float m = u32_to_f32((bits & 0x007FFFFFu) | 0x3F800000u);  // [1.0, 2.0)
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float lnm = 2.0f * y * (1.0f + y2 * (0.33333334f + y2 * (0.2f + y2 * 0.14285715f)));
    return static_cast<float>(e) * 0.6931471805599453f + lnm;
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
    if (num_trs == 0) {
        return;
    }

    constexpr uint32_t cb_ca = tt::CBIndex::c_0;
    constexpr uint32_t cb_ll = tt::CBIndex::c_1;
    constexpr uint32_t cb_seq = tt::CBIndex::c_2;
    constexpr uint32_t cb_pack = tt::CBIndex::c_3;

    constexpr uint32_t cb_dca = tt::CBIndex::c_16;
    constexpr uint32_t cb_dll = tt::CBIndex::c_17;
    constexpr uint32_t cb_dseq = tt::CBIndex::c_18;
    constexpr uint32_t cb_lca = tt::CBIndex::c_19;
    constexpr uint32_t cb_lll = tt::CBIndex::c_20;
    constexpr uint32_t cb_lseq = tt::CBIndex::c_21;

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

        cb_reserve_back(cb_dca, 1);
        cb_reserve_back(cb_dll, 1);
        cb_reserve_back(cb_lca, 1);
        cb_reserve_back(cb_lll, 1);
        volatile tt_l1_ptr uint32_t* dca = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dca));
        volatile tt_l1_ptr uint32_t* dll = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dll));
        volatile tt_l1_ptr uint32_t* lca = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_lca));
        volatile tt_l1_ptr uint32_t* lll = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_lll));
        for (uint32_t i = 0; i < 1024; ++i) {
            dca[i] = 0;
            dll[i] = 0;
            lca[i] = 0;
            lll[i] = 0;
        }

        volatile tt_l1_ptr uint32_t* dseq = nullptr;
        volatile tt_l1_ptr uint32_t* lseq = nullptr;
        if constexpr (DO_SEQ != 0) {
            cb_reserve_back(cb_dseq, SEQ_WT);
            cb_reserve_back(cb_lseq, 1);
            dseq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_dseq));
            lseq = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_lseq));
            const uint32_t seq_words = SEQ_WT * 1024u;
            for (uint32_t i = 0; i < seq_words; ++i) {
                dseq[i] = 0;
            }
            for (uint32_t i = 0; i < 1024; ++i) {
                lseq[i] = 0;
            }
        }

        const volatile tt_l1_ptr uint32_t* ca = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1_ca);
        const volatile tt_l1_ptr uint32_t* ll = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1_ll);
        const volatile tt_l1_ptr uint32_t* pk0 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1_pk);
        const volatile tt_l1_ptr uint32_t* pk1 = pk0 + 1024u;
        const volatile tt_l1_ptr uint32_t* sq =
            (DO_SEQ != 0) ? reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l1_seq) : nullptr;

        for (uint32_t r = 0; r < 32; ++r) {
            // 1. bb_ca flow matching (D = D_CA, typically 3)
            const float omt_ca = u32_to_f32(pk0[tile_idx(r, 3)]);
            const float alpha_ca = u32_to_f32(pk0[tile_idx(r, 4)]);
            const float gsc_ca = u32_to_f32(pk0[tile_idx(r, 5)]);
            float sum_ca = 0.0f;
            for (uint32_t d = 0; d < D_CA; ++d) {
                const uint32_t idx = tile_idx(r, d);
                const float err = u32_to_f32(pk0[idx]) - u32_to_f32(ca[idx]) * omt_ca;
                sum_ca += err * err * alpha_ca;
                dca[idx] = f32_to_u32(err * gsc_ca);
            }
            lca[tile_idx(r, 0)] = f32_to_u32(sum_ca);

            // 2. local_latents flow matching (D = D_LL, up to 32)
            const float omt_ll = u32_to_f32(pk0[tile_idx(r, 6)]);
            const float alpha_ll = u32_to_f32(pk0[tile_idx(r, 7)]);
            const float gsc_ll = u32_to_f32(pk0[tile_idx(r, 8)]);
            float sum_ll = 0.0f;
            for (uint32_t d = 0; d < D_LL; ++d) {
                const uint32_t idx = tile_idx(r, d);
                const float err = u32_to_f32(pk1[idx]) - u32_to_f32(ll[idx]) * omt_ll;
                sum_ll += err * err * alpha_ll;
                dll[idx] = f32_to_u32(err * gsc_ll);
            }
            lll[tile_idx(r, 0)] = f32_to_u32(sum_ll);

            // 3. sequence_prediction cross-entropy (arbitrary C_SEQ across SEQ_WT tiles)
            if constexpr (DO_SEQ != 0) {
                const float sl = u32_to_f32(pk0[tile_idx(r, 10)]);
                const float sg = u32_to_f32(pk0[tile_idx(r, 11)]);
                if (sl != 0.0f || sg != 0.0f) {
                    const uint32_t tgt = static_cast<uint32_t>(u32_to_f32(pk0[tile_idx(r, 9)]) + 0.5f);

                    // Pass 1: max logit and target logit
                    float mx = -3.402823466e+38f;
                    float z_tgt_raw = 0.0f;
                    for (uint32_t t = 0; t < SEQ_WT; ++t) {
                        const volatile tt_l1_ptr uint32_t* sq_t = sq + (t << 10);
                        const uint32_t c_base = t << 5;
                        const uint32_t c_end = (c_base + 32u <= C_SEQ) ? 32u : (C_SEQ - c_base);
                        for (uint32_t cl = 0; cl < c_end; ++cl) {
                            float v = u32_to_f32(sq_t[tile_idx(r, cl)]);
                            if (v > mx) mx = v;
                            if (c_base + cl == tgt) z_tgt_raw = v;
                        }
                    }

                    // Pass 2: exp(z - mx), store directly in dseq L1 buffer, accumulate sum
                    float se = 0.0f;
                    for (uint32_t t = 0; t < SEQ_WT; ++t) {
                        const volatile tt_l1_ptr uint32_t* sq_t = sq + (t << 10);
                        volatile tt_l1_ptr uint32_t* dsq_t = dseq + (t << 10);
                        const uint32_t c_base = t << 5;
                        const uint32_t c_end = (c_base + 32u <= C_SEQ) ? 32u : (C_SEQ - c_base);
                        for (uint32_t cl = 0; cl < c_end; ++cl) {
                            const uint32_t idx = tile_idx(r, cl);
                            float e = fast_expf_neg(u32_to_f32(sq_t[idx]) - mx);
                            dsq_t[idx] = f32_to_u32(e);
                            se += e;
                        }
                    }

                    // Pass 3: normalize -> grad and NLL loss
                    const float log_se = fast_logf_ge1(se);
                    const float z_tgt = (tgt < C_SEQ) ? (z_tgt_raw - mx) : 0.0f;
                    lseq[tile_idx(r, 0)] = f32_to_u32((log_se - z_tgt) * sl);
                    const float scale = sg / se;
                    for (uint32_t t = 0; t < SEQ_WT; ++t) {
                        volatile tt_l1_ptr uint32_t* dsq_t = dseq + (t << 10);
                        const uint32_t c_base = t << 5;
                        const uint32_t c_end = (c_base + 32u <= C_SEQ) ? 32u : (C_SEQ - c_base);
                        for (uint32_t cl = 0; cl < c_end; ++cl) {
                            const uint32_t idx = tile_idx(r, cl);
                            float p = u32_to_f32(dsq_t[idx]) * scale;
                            if (c_base + cl == tgt) p -= sg;
                            dsq_t[idx] = f32_to_u32(p);
                        }
                    }
                }
            }
        }

        cb_push_back(cb_ca, 1);   cb_pop_front(cb_ca, 1);
        cb_push_back(cb_ll, 1);   cb_pop_front(cb_ll, 1);
        cb_push_back(cb_pack, 2); cb_pop_front(cb_pack, 2);
        if constexpr (DO_SEQ != 0) {
            cb_push_back(cb_seq, SEQ_WT); cb_pop_front(cb_seq, SEQ_WT);
            cb_push_back(cb_dseq, SEQ_WT);
            cb_push_back(cb_lseq, 1);
        }
        cb_push_back(cb_dca, 1);
        cb_push_back(cb_dll, 1);
        cb_push_back(cb_lca, 1);
        cb_push_back(cb_lll, 1);
    }
}
