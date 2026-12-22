// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// dknn: the outside-mask part of RFD3's atom neighbour index on the data-movement RISC-Vs, in integers.
// Coordinates arrive as int32 fixed point (|q| <= 2^30), so |dx| < 2^31 and dx^2 + dy^2 + dz^2 < 2^64 is an
// exact uint64 key. Per row: key of every atom, the k-th smallest key (quickselect), then the atoms
// outside the row's mask whose key is <= it; if more than n_fill, the n_fill smallest (ties to the lower index).
// That is what _neighbours_kdtree keeps from a k-nearest query. Merged with the row's sequence entries (its first
// K - n_fill mask bits, which is how seq_idx is built), that is _neighbours_kdtree's row: written ascending, padded
// with L.
// The same source runs on BRISC and NCRISC; each takes its own row range and its own L1 buffers.
// Candidate mode (CW > 0, a design's static atoms): row i of the candidate table names a static row r, a key bound
// and that row's nearest static atoms; the keys are taken over those and the mover range [m0, m1) only. When the
// k-th of them is under the bound, no other atom can be within it (the host set the bound below every other static
// atom's key at this step's scale), so the row is the full one; otherwise the row is computed in full.
#include "api/dataflow/dataflow_api.h"

namespace {

inline uint64_t kth(uint64_t* a, int32_t n, int32_t t) {   // the t-th smallest (0-based) of a[0..n); reorders a
    int32_t lo = 0, hi = n - 1;
    while (lo < hi) {
        const uint64_t piv = a[(lo + hi) >> 1];
        int32_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < piv) ++i;
            while (a[j] > piv) --j;
            if (i <= j) {
                const uint64_t s = a[i]; a[i] = a[j]; a[j] = s;
                ++i; --j;
            }
        }
        if (t <= j) hi = j;
        else if (t >= i) lo = i;
        else break;
    }
    return a[t];
}

#ifdef DKNN_CBOX
inline uint32_t isqrt_u64(uint64_t v) {   // floor(sqrt(v)), exact for all v < 2^64
    uint32_t r = 0;
    for (uint32_t bit = 1u << 31; bit != 0; bit >>= 1) {
        const uint32_t t = r | bit;
        if (uint64_t(t) * t <= v) r = t;
    }
    return r;
}

inline uint32_t uabs_diff(int32_t a, int32_t b) {   // exact |a - b| as uint32_t, no signed UB
    const uint32_t du = uint32_t(a) - uint32_t(b);
    return (du & 0x80000000u) ? (0u - du) : du;
}

#ifdef DKNN_CBOX_BOX
struct Aabb {
    int32_t x0, x1, y0, y1, z0, z1;
};

constexpr uint32_t MAX_BOX = 128;

inline uint32_t box_dist1(int32_t q, int32_t lo, int32_t hi) {
    if (q < lo) return uint32_t(lo) - uint32_t(q);
    if (q > hi) return uint32_t(q) - uint32_t(hi);
    return 0u;
}

inline bool box_can_hit(const Aabb& b, int32_t qx, int32_t qy, int32_t qz,
                        uint32_t rb, uint64_t cut, bool use_le) {
    const uint32_t bx = box_dist1(qx, b.x0, b.x1);
    if (bx > rb) return false;
    const uint32_t by = box_dist1(qy, b.y0, b.y1);
    if (by > rb) return false;
    const uint32_t bz = box_dist1(qz, b.z0, b.z1);
    if (bz > rb) return false;
    const uint64_t bd = uint64_t(bx) * bx + uint64_t(by) * by + uint64_t(bz) * bz;
    return use_le ? (bd <= cut) : (bd < cut);
}

inline uint32_t build_boxes(const int32_t* x, uint32_t a0, uint32_t a1, Aabb* boxes, uint32_t& step_out, Aabb& all_out) {
    const uint32_t n = a1 > a0 ? (a1 - a0) : 0u;
    if (n == 0) {
        step_out = 64u;
        return 0u;
    }
    uint32_t step = 64u;
    if (n > MAX_BOX * step) {
        step = (n + MAX_BOX - 1u) / MAX_BOX;
    }
    step_out = step;
    uint32_t nb = 0;
    for (uint32_t j0 = a0; j0 < a1; j0 += step) {
        const uint32_t j1 = (j0 + step < a1) ? (j0 + step) : a1;
        int32_t x0 = x[4 * j0], x1 = x0;
        int32_t y0 = x[4 * j0 + 1], y1 = y0;
        int32_t z0 = x[4 * j0 + 2], z1 = z0;
        for (uint32_t j = j0 + 1; j < j1; ++j) {
            const int32_t vx = x[4 * j], vy = x[4 * j + 1], vz = x[4 * j + 2];
            if (vx < x0) x0 = vx;
            if (vx > x1) x1 = vx;
            if (vy < y0) y0 = vy;
            if (vy > y1) y1 = vy;
            if (vz < z0) z0 = vz;
            if (vz > z1) z1 = vz;
        }
        boxes[nb++] = {x0, x1, y0, y1, z0, z1};
        if (nb == 1) {
            all_out = {x0, x1, y0, y1, z0, z1};
        } else {
            if (x0 < all_out.x0) all_out.x0 = x0;
            if (x1 > all_out.x1) all_out.x1 = x1;
            if (y0 < all_out.y0) all_out.y0 = y0;
            if (y1 > all_out.y1) all_out.y1 = y1;
            if (z0 < all_out.z0) all_out.z0 = z0;
            if (z1 > all_out.z1) all_out.z1 = z1;
        }
    }
    return nb;
}
#endif
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t L = get_compile_time_arg_val(0);       // atoms
    constexpr uint32_t K = get_compile_time_arg_val(1);       // neighbours of the k-nearest query
    constexpr uint32_t MW = get_compile_time_arg_val(2);      // mask row words: [n_fill, bits of L...], padded to 8
    constexpr uint32_t WO = get_compile_time_arg_val(3);      // output row width (>= K), padded to 8
    constexpr uint32_t CB_X = get_compile_time_arg_val(4);    // this RISC-V's CBs: coords, keys, scratch, mask, out
    constexpr uint32_t CW = get_compile_time_arg_val(5);      // candidate row words [r, bound lo, hi, 0, ids...]; 0 = off
    constexpr uint32_t CB_D = CB_X + 1, CB_S = CB_X + 2, CB_M = CB_X + 3, CB_O = CB_X + 4, CB_C = CB_X + 5;
#ifdef DKNN_CBOX_BOX
    constexpr uint32_t CB_BOX = CB_X + 6;
#endif
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto m_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    if (nr == 0) return;
    const auto sx = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), L * 16);
    const auto sm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(1), MW * 4);
    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2), WO * 4);
    const uint32_t o0 = get_common_arg_val<uint32_t>(3);     // first row of the output (a row range's start)
    const auto sc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(4), (CW > 0 ? CW : 1) * 4);
    const uint32_t m0 = get_common_arg_val<uint32_t>(5), m1 = get_common_arg_val<uint32_t>(6);   // candidate mode movers

    const uint32_t x_l1 = get_write_ptr(CB_X), m_l1 = get_write_ptr(CB_M), o_l1 = get_write_ptr(CB_O);
    const uint32_t c_l1 = CW > 0 ? get_write_ptr(CB_C) : 0;
    noc_async_read(sx.get_noc_addr(0), x_l1, L * 16);
    noc_async_read_barrier();
    const int32_t* x = reinterpret_cast<const int32_t*>(x_l1);
    uint64_t* d = reinterpret_cast<uint64_t*>(get_write_ptr(CB_D));
    uint64_t* s = reinterpret_cast<uint64_t*>(get_write_ptr(CB_S));
    volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(m_l1);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o_l1);

    // The k-th key is bounded by a sample: the TS-th smallest key of every SS-th atom. Collect only the atoms at or
    // under that bound; if fewer than K made it, the bound was too tight and every atom is collected instead. Either
    // way the k-th key is the k-th of the collected keys, so the row is the same, and quickselect runs on ~2K keys.
    constexpr uint32_t KK = K < L ? K : L;
    constexpr uint32_t SS = 8, NS = (L + SS - 1) / SS, TS = 2 * KK / SS - 1;
    constexpr bool SAMPLED = L >= 4 * KK && TS < NS;

#ifdef DKNN_CBOX_BOX
    Aabb* boxes = reinterpret_cast<Aabb*>(get_write_ptr(CB_BOX));
    Aabb all_box = {0, 0, 0, 0, 0, 0};
    uint32_t box_step = 64u;
    const uint32_t box_a0 = (CW > 0) ? m0 : 0u;
    const uint32_t box_a1 = (CW > 0) ? m1 : L;
    const uint32_t nbox = build_boxes(x, box_a0, box_a1, boxes, box_step, all_box);
#endif

    for (uint32_t i = r0; i < r0 + nr; ++i) {
        uint32_t r = i;
        uint64_t cbound = 0;
        volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(c_l1);
        if constexpr (CW > 0) {
            noc_async_read(sc.get_noc_addr(i), c_l1, CW * 4);
            noc_async_read_barrier();
            r = cw[0];
            cbound = uint64_t(cw[1]) | (uint64_t(cw[2]) << 32);
        }
        noc_async_read(sm.get_noc_addr(r), m_l1, MW * 4);
        const int32_t qx = x[4 * r], qy = x[4 * r + 1], qz = x[4 * r + 2];
        auto key = [&](uint32_t j) {
            const int32_t ax = x[4 * j] - qx, ay = x[4 * j + 1] - qy, az = x[4 * j + 2] - qz;
            const uint32_t ux = ax < 0 ? uint32_t(-ax) : uint32_t(ax);
            const uint32_t uy = ay < 0 ? uint32_t(-ay) : uint32_t(ay);
            const uint32_t uz = az < 0 ? uint32_t(-az) : uint32_t(az);
            return uint64_t(ux) * ux + uint64_t(uy) * uy + uint64_t(uz) * uz;
        };
        auto collect = [&](uint64_t bound) {   // (key, index) pairs with key <= bound, ascending by index
            uint32_t c = 0;
#ifdef DKNN_CBOX_BOX
            if (bound != ~uint64_t(0)) {
                const uint32_t rb = isqrt_u64(bound);
                for (uint32_t bi = 0; bi < nbox; ++bi) {
                    if (!box_can_hit(boxes[bi], qx, qy, qz, rb, bound, true)) continue;
                    const uint32_t j0 = box_a0 + bi * box_step;
                    const uint32_t j1 = (j0 + box_step < box_a1) ? (j0 + box_step) : box_a1;
                    for (uint32_t j = j0; j < j1; ++j) {
                        const uint32_t ux = uabs_diff(x[4 * j], qx);
                        if (ux > rb) continue;
                        const uint32_t uy = uabs_diff(x[4 * j + 1], qy);
                        if (uy > rb) continue;
                        const uint32_t uz = uabs_diff(x[4 * j + 2], qz);
                        if (uz > rb) continue;
                        const uint64_t v = uint64_t(ux) * ux + uint64_t(uy) * uy + uint64_t(uz) * uz;
                        if (v <= bound) {
                            s[2 * c] = v;
                            s[2 * c + 1] = j;
                            ++c;
                        }
                    }
                }
                return c;
            }
#endif
            for (uint32_t j = 0; j < L; ++j) {
                const uint64_t v = key(j);
                if (v <= bound) {
                    s[2 * c] = v;
                    s[2 * c + 1] = j;
                    ++c;
                }
            }
            return c;
        };
        uint32_t c = 0;
        uint64_t dk = 0;
        bool done = false;
        if constexpr (CW > 0) {
            // the row's static candidates and every mover; the selection below does not depend on their order
            for (uint32_t t = 4; t < CW && cw[t] < L; ++t) {
                const uint32_t j = cw[t];
                s[2 * c] = key(j);
                s[2 * c + 1] = j;
                ++c;
            }
#ifdef DKNN_CBOX
            // Exact box filter on movers using min(cbound, k-th static key): movers strictly outside the
            // tightened radius cannot lower dk or tie-break at dk, and dk >= cbound falls back to !done.
            uint64_t cut = cbound;
            bool use_le = false;
            if (c >= KK) {
                for (uint32_t t = 0; t < c; ++t) d[t] = s[2 * t];
                const uint64_t d_stat = kth(d, int32_t(c), int32_t(KK) - 1);
                if (d_stat < cbound) {
                    cut = d_stat;
                    use_le = true;
                }
            }
            const uint32_t rb = isqrt_u64(cut);
            const uint32_t c_stat = c;
#ifdef DKNN_CBOX_BOX
            if (nbox > 0 && box_can_hit(all_box, qx, qy, qz, rb, cut, use_le)) {
                for (uint32_t bi = 0; bi < nbox; ++bi) {
                    if (!box_can_hit(boxes[bi], qx, qy, qz, rb, cut, use_le)) continue;
                    const uint32_t j0 = box_a0 + bi * box_step;
                    const uint32_t j1 = (j0 + box_step < box_a1) ? (j0 + box_step) : box_a1;
                    for (uint32_t j = j0; j < j1; ++j) {
                        const uint32_t ux = uabs_diff(x[4 * j], qx);
                        if (ux > rb) continue;
                        const uint32_t uy = uabs_diff(x[4 * j + 1], qy);
                        if (uy > rb) continue;
                        const uint32_t uz = uabs_diff(x[4 * j + 2], qz);
                        if (uz > rb) continue;
                        const uint64_t v = uint64_t(ux) * ux + uint64_t(uy) * uy + uint64_t(uz) * uz;
                        if (use_le ? (v <= cut) : (v < cut)) {
                            s[2 * c] = v;
                            s[2 * c + 1] = j;
                            ++c;
                        }
                    }
                }
            }
#else
            for (uint32_t j = m0; j < m1; ++j) {
                const uint32_t ux = uabs_diff(x[4 * j], qx);
                if (ux > rb) continue;
                const uint32_t uy = uabs_diff(x[4 * j + 1], qy);
                if (uy > rb) continue;
                const uint32_t uz = uabs_diff(x[4 * j + 2], qz);
                if (uz > rb) continue;
                const uint64_t v = uint64_t(ux) * ux + uint64_t(uy) * uy + uint64_t(uz) * uz;
                if (use_le ? (v <= cut) : (v < cut)) {
                    s[2 * c] = v;
                    s[2 * c + 1] = j;
                    ++c;
                }
            }
#endif
            if (use_le) {
                if (c == c_stat) {
                    dk = cut;
                } else {
                    for (uint32_t t = 0; t < c; ++t) d[t] = s[2 * t];
                    dk = kth(d, int32_t(c), int32_t(KK) - 1);
                }
                done = dk < cbound;
            } else if (c >= KK) {
                for (uint32_t t = 0; t < c; ++t) d[t] = s[2 * t];
                dk = kth(d, int32_t(c), int32_t(KK) - 1);
                done = dk < cbound;
            }
#else
            for (uint32_t j = m0; j < m1; ++j) {
                s[2 * c] = key(j);
                s[2 * c + 1] = j;
                ++c;
            }
            if (c >= KK) {
                for (uint32_t t = 0; t < c; ++t) d[t] = s[2 * t];
                dk = kth(d, int32_t(c), int32_t(KK) - 1);
                done = dk < cbound;
            }
#endif
        }
        if (!done) {
            uint64_t bound = ~uint64_t(0);
            if constexpr (SAMPLED) {
                for (uint32_t t = 0; t < NS; ++t) d[t] = key(t * SS);
                bound = kth(d, int32_t(NS), int32_t(TS));
            }
            c = collect(bound);
            if (c < KK) c = collect(~uint64_t(0));
            for (uint32_t t = 0; t < c; ++t) d[t] = s[2 * t];
            dk = kth(d, int32_t(c), int32_t(KK) - 1);
        }
        noc_async_read_barrier();
        const uint32_t n_fill = m[0];
        // outside-mask candidates within the k-th key, compacted in place (still ascending by index)
        uint32_t c2 = 0;
        for (uint32_t t = 0; t < c; ++t) {
            const uint32_t j = uint32_t(s[2 * t + 1]);
            if (s[2 * t] <= dk && !((m[1 + (j >> 5)] >> (j & 31)) & 1u)) {
                s[2 * c2] = s[2 * t];
                s[2 * c2 + 1] = j;
                ++c2;
            }
        }
        c = c2;
        uint32_t w = 0;
        if (c <= n_fill) {
            for (uint32_t t = 0; t < c; ++t) o[w++] = uint32_t(s[2 * t + 1]);
        } else {
            // n_fill smallest of c (at most ~K) pairs: partial selection sort by (key, index), c is small
            for (uint32_t t = 0; t < n_fill; ++t) {
                uint32_t b = t;
                for (uint32_t u = t + 1; u < c; ++u) {
                    if (s[2 * u] < s[2 * b] || (s[2 * u] == s[2 * b] && s[2 * u + 1] < s[2 * b + 1])) b = u;
                }
                const uint64_t k0 = s[2 * t], i0 = s[2 * t + 1];
                s[2 * t] = s[2 * b]; s[2 * t + 1] = s[2 * b + 1];
                s[2 * b] = k0; s[2 * b + 1] = i0;
                o[w++] = uint32_t(s[2 * t + 1]);
            }
        }
        // ascending by index (insertion sort, w <= K), then pad
        for (uint32_t a = 1; a < w; ++a) {
            const uint32_t v = o[a];
            uint32_t b = a;
            while (b > 0 && o[b - 1] > v) { o[b] = o[b - 1]; --b; }
            o[b] = v;
        }
        // the sequence entries (ascending, disjoint from the kept atoms, ns + w <= K) merged in from the back
        const uint32_t ns = K - n_fill;
        uint32_t* q = reinterpret_cast<uint32_t*>(s);
        uint32_t n = 0;
        for (uint32_t wd = 0; n < ns; ++wd) {
            for (uint32_t b = m[1 + wd], j = wd << 5; b != 0 && n < ns; b >>= 1, ++j) {
                if (b & 1u) q[n++] = j;
            }
        }
        for (int32_t a = int32_t(w) - 1, b = int32_t(ns) - 1, t = int32_t(ns + w) - 1; b >= 0; --t) {
            o[t] = (a >= 0 && o[a] > q[b]) ? o[a--] : q[b--];
        }
        for (uint32_t t = ns + w; t < WO; ++t) o[t] = L;
        noc_async_write(o_l1, so.get_noc_addr(r - o0), WO * 4);
        noc_async_write_barrier();
    }
}
