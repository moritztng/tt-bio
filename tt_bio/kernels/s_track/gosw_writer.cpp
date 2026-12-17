// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid writer (tt_bio/s_track_fused.py):
//   Per batch of B <= B_MAX (=2) row tiles on core (cx, cy):
//     1. Wait on cb_smid_own[B]: copy row b -> own cb_smid_row[b*CT + cx] and unicast to CT-1 row peers,
//        1 barrier, inc peers' sem 3, bump own sem 4.
//     2. Wait on cb_part[CT, B] (peer-major contiguous!): copy slot cx -> own cb_peer_part[cx*B..],
//        unicast B contiguous fp32 tiles for peer d -> peer d's cb_peer_part[cx*B..], 1 barrier,
//        inc peers' sem 5, bump own sem 6.
//     3. Wait on cb_out[B]: write back in-place to s[r0 + r + b, cx] in DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t B_MAX = get_compile_time_arg_val(1);
    constexpr auto s_args = TensorAccessorArgs<2>();
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0));

    // Per-core args: 0: r0, 1: nr, 2: cx, 3..(3+CT-1): peer_xy[0..CT-1] = (px << 16) | py
    const uint32_t r0 = get_arg_val<uint32_t>(0);
    const uint32_t nr = get_arg_val<uint32_t>(1);
    const uint32_t cx = get_arg_val<uint32_t>(2);
    uint32_t peer_xy[CT];
    for (uint32_t d = 0; d < CT; ++d) peer_xy[d] = get_arg_val<uint32_t>(3 + d);

    constexpr uint32_t cb_smid_row = tt::CBIndex::c_7;
    constexpr uint32_t cb_peer_part = tt::CBIndex::c_20;
    constexpr uint32_t cb_part = tt::CBIndex::c_22;
    constexpr uint32_t cb_smid_own = tt::CBIndex::c_23;
    constexpr uint32_t cb_out = tt::CBIndex::c_25;

    const uint32_t smid_base = get_write_ptr(cb_smid_row);
    const uint32_t ppart_base = get_write_ptr(cb_peer_part);
    const uint32_t tb_bf16 = get_tile_size(cb_smid_own);     // 2048
    const uint32_t tb_f32 = get_tile_size(cb_part);          // 4096

    const uint32_t sem_peer_smid = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* own_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t sem_peer_part = get_semaphore(5);
    volatile tt_l1_ptr uint32_t* own_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));

    uint32_t b_idx = 0;
    for (uint32_t r = 0; r < nr; r += B_MAX, ++b_idx) {
        const uint32_t B = (nr - r < B_MAX) ? (nr - r) : B_MAX;

        // 1. Batched all-gather of s_mid[0..B-1, cx] -> peers' cb_smid_row[b*CT + cx]
        cb_wait_front(cb_smid_own, B);
        const uint32_t src_smid = get_read_ptr(cb_smid_own);
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            const uint32_t px = pxy >> 16, py = pxy & 0xffff;
            for (uint32_t b = 0; b < B; ++b) {
                noc_async_write(src_smid + b * tb_bf16,
                                get_noc_addr(px, py, smid_base + (b * CT + cx) * tb_bf16), tb_bf16);
            }
        }
        // Local copy while NOC writes are in flight
        for (uint32_t b = 0; b < B; ++b) {
            volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_smid + b * tb_bf16);
            volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(smid_base + (b * CT + cx) * tb_bf16);
            for (uint32_t w = 0; w < tb_bf16 / 4; ++w) d32[w] = s32[w];
        }
        noc_async_write_barrier();
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_semaphore_inc(get_noc_addr(pxy >> 16, pxy & 0xffff, sem_peer_smid), 1);
        }
        *own_smid = b_idx + 1;
        cb_pop_front(cb_smid_own, B);

        // 2. Batched reduce-scatter: B contiguous fp32 tiles per peer d -> peer d's cb_peer_part[cx*B..]
        cb_wait_front(cb_part, B * CT);
        const uint32_t src_part = get_read_ptr(cb_part);
        const uint32_t chunk_bytes = B * tb_f32;
        const uint32_t dst_part = ppart_base + cx * chunk_bytes;
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_async_write(src_part + d * chunk_bytes,
                            get_noc_addr(pxy >> 16, pxy & 0xffff, dst_part), chunk_bytes);
        }
        volatile tt_l1_ptr uint32_t* ps32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_part + cx * chunk_bytes);
        volatile tt_l1_ptr uint32_t* pd32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_part);
        for (uint32_t w = 0; w < chunk_bytes / 4; ++w) pd32[w] = ps32[w];
        noc_async_write_barrier();
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_semaphore_inc(get_noc_addr(pxy >> 16, pxy & 0xffff, sem_peer_part), 1);
        }
        *own_part = b_idx + 1;
        cb_pop_front(cb_part, B * CT);

        // 3. Write final s_out[r0 + r + 0..B-1, cx] back in-place to DRAM
        cb_wait_front(cb_out, B);
        const uint32_t oa = get_read_ptr(cb_out);
        for (uint32_t b = 0; b < B; ++b) {
            noc_async_write_page((r0 + r + b) * CT + cx, s_acc, oa + b * tb_bf16);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, B);
    }
    noc_async_write_barrier();
}
