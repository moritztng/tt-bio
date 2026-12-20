// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_init reader (runs in parallel with writer, which gathers palette -> cb_p on the other RISC/NOC).
// Unit u = (row bi = b * N + i, 32-pair block jt) owns output pages u * KT .. u * KT + KT - 1 of z [B, N, N, C].
// Loads w_dist [NB, C] into L1 once, edges_sq [NB - 1] once, ln_w2 [KT] once, coords [N, 4] / mask [N] / wg / beta
// once per design b. Computes exact IEEE fp32 squared CA distance (axis order 0, 2, 1 matching bionemo-ir 0.3.0, zero
// sqrtf via exact uint32 thresholds for sqrt_rn(d2) > edge[k]), gathers w_dist[bin] from L1 via stateful 64-byte NOC
// reads into cb_d, and overlaps cb_keep construction with the in-flight reads when HAS_MASK == 1.
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t face_row(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * 256 + (r & 15) * 16; }

inline uint32_t f32_bits(float v) {
    uint32_t b;
    __builtin_memcpy(&b, &v, sizeof(b));
    return b;
}

inline uint32_t dist_bin(float xi, float yi, float zi, float xj, float yj, float zj,
                         const volatile tt_l1_ptr uint32_t* edges, uint32_t nb) {
    // Non-contracted fp32: RV32IM has no FMA unit. Axis order (0, 2, 1) matches bionemo-ir rfd4_pair_init.py.
    const float dx = xi - xj;
    const float dy = yi - yj;
    const float dz = zi - zj;
    const float d2 = (dx * dx + dz * dz) + dy * dy;
    const uint32_t bits = f32_bits(d2);
    const uint32_t last = nb - 2;
    // ~90-95% of protein pairs exceed max_dist (3.0 nm); fast-path hits in 1 integer compare.
    if (bits >= edges[last]) {
        return nb - 1;
    }
    uint32_t lo = 0, hi = last;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (bits >= edges[mid]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);         // padded tokens
    constexpr uint32_t NT = get_compile_time_arg_val(1);        // N / 32
    constexpr uint32_t KT = get_compile_time_arg_val(2);        // C / 32
    constexpr uint32_t NB = get_compile_time_arg_val(3);        // distance bins (30)
    constexpr uint32_t HAS_MASK = get_compile_time_arg_val(4);  // 0 unpadded, 1 apply padding mask
    constexpr auto wd_args = TensorAccessorArgs<5>();
    constexpr auto co_args = TensorAccessorArgs<wd_args.next_compile_time_args_offset()>();
    constexpr auto ed_args = TensorAccessorArgs<co_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<ed_args.next_compile_time_args_offset()>();
    constexpr auto wg_args = TensorAccessorArgs<w2_args.next_compile_time_args_offset()>();
    constexpr auto bt_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto mk_args = TensorAccessorArgs<bt_args.next_compile_time_args_offset()>();

    constexpr uint32_t C = KT * 32;
    constexpr uint32_t WROW = C * 4;
    constexpr uint32_t SROW = N * 4;
    constexpr uint32_t CROW = N * 16;
    constexpr uint32_t cb_d = 0, cb_wg = 3, cb_beta = 4, cb_w2 = 5, cb_keep = 7;
    constexpr uint32_t cb_tab_d = 24, cb_coords = 27, cb_edges = 28, cb_mask = 29;

    const auto swd = TensorAccessor(wd_args, get_common_arg_val<uint32_t>(0), WROW);
    const auto sco = TensorAccessor(co_args, get_common_arg_val<uint32_t>(1), CROW);
    const auto sed = TensorAccessor(ed_args, get_common_arg_val<uint32_t>(2), 32 * 4);
    const auto sw2 = TensorAccessor(w2_args, get_common_arg_val<uint32_t>(3));
    const auto swg = TensorAccessor(wg_args, get_common_arg_val<uint32_t>(4));
    const auto sbt = TensorAccessor(bt_args, get_common_arg_val<uint32_t>(5));
    const auto smk = TensorAccessor(mk_args, get_common_arg_val<uint32_t>(6), SROW);

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t ts = get_tile_size(cb_d);

    const uint32_t tab_d_l1 = get_write_ptr(cb_tab_d);
    const uint32_t coords_l1 = get_write_ptr(cb_coords);
    const uint32_t edges_l1 = get_write_ptr(cb_edges);
    uint32_t mask_l1 = 0;
    if constexpr (HAS_MASK) {
        mask_l1 = get_write_ptr(cb_mask);
    }

    for (uint32_t k = 0; k < NB; ++k) {
        noc_async_read(swd.get_noc_addr(k), tab_d_l1 + k * WROW, WROW);
    }
    noc_async_read(sed.get_noc_addr(0), edges_l1, 32 * 4);
    cb_reserve_back(cb_w2, KT);
    uint32_t ww2 = get_write_ptr(cb_w2);
    for (uint32_t ct = 0; ct < KT; ++ct, ww2 += ts) {
        noc_async_read_page(ct, sw2, ww2);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w2, KT);

    const volatile tt_l1_ptr float* coords = reinterpret_cast<volatile tt_l1_ptr float*>(coords_l1);
    const volatile tt_l1_ptr uint32_t* edges = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(edges_l1);
    const volatile tt_l1_ptr uint32_t* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mask_l1);

    uint32_t o0_b[32], o1_b[32];
    for (uint32_t r = 0; r < 32; ++r) {
        o0_b[r] = face_row(r, 0) * 4;
        o1_b[r] = face_row(r, 1) * 4;
    }

    uint32_t design = 0xFFFFFFFFu;
    uint32_t d_bins[32];
    uint32_t r_keep[32];

    for (uint32_t u = u0; u < u0 + nu; ++u) {
        const uint32_t bi = u / NT, jt = u % NT, b = bi / N, i = bi - b * N;
        if (b != design) {
            cb_reserve_back(cb_wg, KT);
            cb_reserve_back(cb_beta, KT);
            uint32_t ww = get_write_ptr(cb_wg), we = get_write_ptr(cb_beta);
            for (uint32_t ct = 0; ct < KT; ++ct, ww += ts, we += ts) {
                noc_async_read_page(b * KT + ct, swg, ww);
                noc_async_read_page(b * KT + ct, sbt, we);
            }
            noc_async_read(sco.get_noc_addr(b), coords_l1, CROW);
            if constexpr (HAS_MASK) {
                noc_async_read(smk.get_noc_addr(b), mask_l1, SROW);
            }
            noc_async_read_barrier();
            cb_push_back(cb_wg, KT);
            cb_push_back(cb_beta, KT);
            design = b;
        }

        const uint32_t j0 = jt * 32;
        const bool mi = HAS_MASK ? (mask[i] != 0) : true;
        const float xi = coords[i * 4 + 0];
        const float yi = coords[i * 4 + 1];
        const float zi = coords[i * 4 + 2];

        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t j = j0 + r;
            const bool keep = HAS_MASK ? (mi && mask[j] != 0) : true;
            r_keep[r] = keep ? 0x3F800000u : 0u;
            if (keep) {
                d_bins[r] = dist_bin(xi, yi, zi, coords[j * 4 + 0], coords[j * 4 + 1], coords[j * 4 + 2], edges, NB);
            } else {
                d_bins[r] = 0;
            }
        }

        cb_reserve_back(cb_d, KT);
        const uint32_t gd = get_write_ptr(cb_d);
        noc_async_read_one_packet_set_state(get_noc_addr(tab_d_l1), 64);
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t src_d = tab_d_l1 + d_bins[r] * WROW;
            const uint32_t o0 = o0_b[r];
            const uint32_t o1 = o1_b[r];
            uint32_t dd = gd;
            for (uint32_t ct = 0; ct < KT; ++ct, src_d += 128, dd += ts) {
                noc_async_read_one_packet_with_state(src_d, dd + o0);
                noc_async_read_one_packet_with_state(src_d + 64, dd + o1);
            }
        }

        // Fill cb_keep while cb_d's 64-byte L1 gathers are in flight.
        if constexpr (HAS_MASK) {
            cb_reserve_back(cb_keep, 1);
            uint32_t* kp = reinterpret_cast<uint32_t*>(get_write_ptr(cb_keep));
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t v = r_keep[r];
                uint32_t* dst0 = kp + face_row(r, 0);
                uint32_t* dst1 = kp + face_row(r, 1);
                for (uint32_t c = 0; c < 16; ++c) {
                    dst0[c] = v;
                    dst1[c] = v;
                }
            }
            cb_push_back(cb_keep, 1);
        }

        noc_async_read_barrier();
        cb_push_back(cb_d, KT);
    }
}
