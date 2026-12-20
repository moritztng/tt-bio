// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// T1's work item u as (b, xt, h, yt): rows h * IL .. of x tile xt, y tile yt (trimul_tail.t1_unit mirrors it).
// PAIR (bfp8 at IL 8): items 2k and 2k + 1 are the two halves h = 2 hp, 2 hp + 1 of one face pair of the same
// (b, xt, yt), and the host gives every core whole pairs, so one core writes the face pair's exponent bytes once.
#pragma once

#include <cstdint>

namespace t1_unit {

struct Unit {
    uint32_t b, xt, h, yt;
};

template <uint32_t St, uint32_t H, bool PAIR, bool PAIR4 = false>
inline Unit decode(uint32_t u) {
    const uint32_t b = u / (St * St * H);
    if constexpr (PAIR4) {
        static_assert(H == 4, "PAIR4 requires H == 4 (IL == 8)");
        const uint32_t xt = (u / (St * H)) % St;
        return {b, xt, u & 3u, (u / 4) % St};
    }
    if constexpr (PAIR) {
        const uint32_t xt = (u / (St * H)) % St;
        return {b, xt, 2 * ((u / (2 * St)) % (H / 2)) + (u & 1u), (u / 2) % St};
    }
#ifdef T1_H_OUTER
    const uint32_t rem = u % (St * St * H);
    const uint32_t h = rem / (St * St);
    const uint32_t cube = rem % (St * St);
    // Bijective yt rotation per h spreads ragged boundary tiles (yt == St - 1) across distinct cores under RR stride.
    return {b, cube / St, h, (cube + h * 5u) % St};
#else
    const uint32_t xt = (u / (St * H)) % St;
    return {b, xt, (u / St) % H, u % St};
#endif
}

}  // namespace t1_unit

#ifndef T1PAIR
#define T1PAIR 0
#endif
// Where [a | b] channel tile q of a launch (Q0 .. Q0 + QN of CT2) lands. Default: q < CT2 / 2 is a, the rest b, in
// the whole hidden's a and b. T1PAIR (lever trimul_t1_gx): the host orders the weight rows as one [a_g | b_g] block
// per channel group, so a launch's first QN / 2 tiles are a and the rest b of the same channels, written to that
// group's own [B, QN / 2, S, S] a and b. The einsum can then take each group as it lands.
namespace t1_q {

template <uint32_t CT2, uint32_t Q0, uint32_t QN>
struct Route {
    static constexpr uint32_t CT = T1PAIR ? QN / 2 : CT2 / 2;   // channel tiles of the a / b this launch writes
    static constexpr bool is_a(uint32_t q) { return T1PAIR ? q - Q0 < QN / 2 : q < CT2 / 2; }
    static constexpr uint32_t ch(uint32_t q) { return T1PAIR ? (q - Q0) % (QN / 2) : (q < CT ? q : q - CT); }
};

}  // namespace t1_q
