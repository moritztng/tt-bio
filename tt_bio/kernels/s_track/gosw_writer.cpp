// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// s_gate_o_swiglu_resid writer (tt_bio/s_track_fused.py):
//   Per row tile r = 0..nr-1 on core (cx, cy):
//     1. Wait on cb_smid_own (1 bf16 tile): copy to own cb_smid_row[cx] and unicast to the CT-1 row peers,
//        barrier, inc peers' sem 4, bump own sem 5.
//     2. Wait on cb_part (CT fp32 tiles): copy slot cx to own cb_peer_part[cx] and unicast slot d to peer d's
//        cb_peer_part[cx] (for d != cx), barrier, inc peers' sem 6, bump own sem 7.
//     3. Wait on cb_out (1 bf16 tile): write back in-place to s[r0 + r, cx] in DRAM.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr auto s_args = TensorAccessorArgs<1>();
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(0));

    // Per-core args:
    //  0: r0, 1: nr, 2: cx, 3..(3+CT-1): peer_xy[0..CT-1] = (px << 16) | py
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

    const uint32_t sem_peer_smid = get_semaphore(4);
    volatile tt_l1_ptr uint32_t* own_smid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    const uint32_t sem_peer_part = get_semaphore(6);
    volatile tt_l1_ptr uint32_t* own_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));

    for (uint32_t r = 0; r < nr; ++r) {
        // 1. All-gather s_mid[r, cx] -> peers' cb_smid_row[cx]
        cb_wait_front(cb_smid_own, 1);
        const uint32_t src_smid = get_read_ptr(cb_smid_own);
        const uint32_t dst_smid = smid_base + cx * tb_bf16;
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_async_write(src_smid, get_noc_addr(pxy >> 16, pxy & 0xffff, dst_smid), tb_bf16);
        }
        // Local copy while NOC writes are in flight
        volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_smid);
        volatile tt_l1_ptr uint32_t* d32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_smid);
        for (uint32_t w = 0; w < tb_bf16 / 4; ++w) d32[w] = s32[w];
        noc_async_write_barrier();
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_semaphore_inc(get_noc_addr(pxy >> 16, pxy & 0xffff, sem_peer_smid), 1);
        }
        *own_smid = r + 1;
        cb_pop_front(cb_smid_own, 1);

        // 2. Reduce-scatter partial[r, 0..CT-1] -> peer d's cb_peer_part[cx]
        cb_wait_front(cb_part, CT);
        const uint32_t src_part = get_read_ptr(cb_part);
        const uint32_t dst_part = ppart_base + cx * tb_f32;
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_async_write(src_part + d * tb_f32, get_noc_addr(pxy >> 16, pxy & 0xffff, dst_part), tb_f32);
        }
        volatile tt_l1_ptr uint32_t* ps32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_part + cx * tb_f32);
        volatile tt_l1_ptr uint32_t* pd32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_part);
        for (uint32_t w = 0; w < tb_f32 / 4; ++w) pd32[w] = ps32[w];
        noc_async_write_barrier();
        for (uint32_t d = 0; d < CT; ++d) {
            if (d == cx) continue;
            const uint32_t pxy = peer_xy[d];
            noc_semaphore_inc(get_noc_addr(pxy >> 16, pxy & 0xffff, sem_peer_part), 1);
        }
        *own_part = r + 1;
        cb_pop_front(cb_part, CT);

        // 3. Write final s_out[r0 + r, cx] back in-place to DRAM
        cb_wait_front(cb_out, 1);
        noc_async_write_page((r0 + r) * CT + cx, s_acc, get_read_ptr(cb_out));
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    noc_async_write_barrier();
}
