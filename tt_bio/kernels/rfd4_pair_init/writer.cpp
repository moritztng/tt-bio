// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rfd4_pair_init writer: doubles gather throughput by running palette[sid] -> cb_p on the writer RISC/NOC in
// parallel with reader's w_dist[bin] -> cb_d, then draining cb_out (bfloat8_b / bfloat16 / float32) to DRAM.
// Deadlock-free 1-unit pipeline: cb_p has depth 2 * KT, so push_p(u) never blocks on drain_out(u - 1).
#include "api/dataflow/dataflow_api.h"

namespace {
inline uint32_t face_row(uint32_t r, uint32_t half) { return ((r >> 4) * 2 + half) * 256 + (r & 15) * 16; }
}  // namespace

void kernel_main() {
    constexpr uint32_t N = get_compile_time_arg_val(0);   // padded tokens
    constexpr uint32_t NT = get_compile_time_arg_val(1);  // N / 32
    constexpr uint32_t KT = get_compile_time_arg_val(2);  // C / 32
    constexpr uint32_t UP = get_compile_time_arg_val(3);  // static palette rows (<= 256)
    constexpr uint32_t SU = get_compile_time_arg_val(4);  // sid rows: N (shared) or B * N
    constexpr auto o_args = TensorAccessorArgs<5>();
    constexpr auto pl_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto sd_args = TensorAccessorArgs<pl_args.next_compile_time_args_offset()>();

    constexpr uint32_t C = KT * 32;
    constexpr uint32_t WROW = C * 4;
    constexpr uint32_t SROW = N * 4;
    constexpr uint32_t cb_p = 1, cb_out = 16, cb_tab_p = 25, cb_sid = 26;

    const auto so = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto spl = TensorAccessor(pl_args, get_common_arg_val<uint32_t>(1), WROW);
    const auto ssd = TensorAccessor(sd_args, get_common_arg_val<uint32_t>(2), SROW);
    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nu = get_arg_val<uint32_t>(1);
    const uint32_t ts_p = get_tile_size(cb_p);
    const uint32_t ts_out = get_tile_size(cb_out);

    const uint32_t tab_p_l1 = get_write_ptr(cb_tab_p);
    const uint32_t sid_l1 = get_write_ptr(cb_sid);
    for (uint32_t k = 0; k < UP; ++k) {
        noc_async_read(spl.get_noc_addr(k), tab_p_l1 + k * WROW, WROW);
    }
    noc_async_read_barrier();

    const volatile tt_l1_ptr uint32_t* sid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sid_l1);
    uint32_t o0_b[32], o1_b[32];
    for (uint32_t r = 0; r < 32; ++r) {
        o0_b[r] = face_row(r, 0) * 4;
        o1_b[r] = face_row(r, 1) * 4;
    }

    uint32_t row = 0xFFFFFFFFu;
    const uint64_t tab_p_noc = get_noc_addr(tab_p_l1);

    auto push_p = [&](uint32_t u) {
        const uint32_t bi = u / NT, jt = u % NT, b = bi / N, i = bi - b * N;
        const uint32_t sbi = (SU == N) ? i : bi;
        if (sbi != row) {
            noc_async_read(ssd.get_noc_addr(sbi), sid_l1, SROW);
            noc_async_read_barrier();
            row = sbi;
        }
        const uint32_t j0 = jt * 32;
        cb_reserve_back(cb_p, KT);
        const uint32_t gp = get_write_ptr(cb_p);
        noc_async_read_one_packet_set_state(tab_p_noc, 64);
        for (uint32_t r = 0; r < 32; ++r) {
            uint32_t s = sid[j0 + r];
            s = s < UP ? s : 0;
            uint32_t src_p = tab_p_l1 + s * WROW;
            const uint32_t o0 = o0_b[r];
            const uint32_t o1 = o1_b[r];
            uint32_t dp = gp;
            for (uint32_t ct = 0; ct < KT; ++ct, src_p += 128, dp += ts_p) {
                noc_async_read_one_packet_with_state(src_p, dp + o0);
                noc_async_read_one_packet_with_state(src_p + 64, dp + o1);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_p, KT);
    };

    auto drain_out = [&](uint32_t u) {
        cb_wait_front(cb_out, KT);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < KT; ++t, rd += ts_out) {
            noc_async_write_page(u * KT + t, so, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, KT);
    };

    if (nu > 0) {
        push_p(u0);
        for (uint32_t u = u0 + 1; u < u0 + nu; ++u) {
            push_p(u);
            drain_out(u - 1);
        }
        drain_out(u0 + nu - 1);
    }
    noc_async_write_barrier();
}
