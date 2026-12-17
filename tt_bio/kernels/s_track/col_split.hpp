// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Parallel split-column DRAM read + 1D column multicast helper (shared by s_track readers).
// Every row cy = 0..GY-1 in column cx reads 1/GY of a column-resident weight buffer from DRAM
// (full-grid DRAM concurrency) and multicasts its slice to the up [0..cy-1] and down [cy+1..GY-1]
// column segments, then signals a monotonic column completion semaphore.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace s_track {

struct ColSplit {
    uint32_t cy;
    uint32_t gy;
    uint32_t up_nd;
    uint64_t up_m;
    uint32_t up_single_xy;
    uint32_t dn_nd;
    uint64_t dn_m;
    uint32_t dn_single_xy;
    uint32_t peer_xy[8];

    void init(uint32_t arg_off, uint32_t cy_, uint32_t gy_) {
        cy = cy_;
        gy = gy_;
        const uint32_t ux0 = get_arg_val<uint32_t>(arg_off + 0);
        const uint32_t uy0 = get_arg_val<uint32_t>(arg_off + 1);
        const uint32_t ux1 = get_arg_val<uint32_t>(arg_off + 2);
        const uint32_t uy1 = get_arg_val<uint32_t>(arg_off + 3);
        up_nd = get_arg_val<uint32_t>(arg_off + 4);
        up_single_xy = (ux0 << 16) | uy0;
        up_m = noc_index == 0 ? get_noc_multicast_addr(ux0, uy0, ux1, uy1, 0)
                              : get_noc_multicast_addr(ux1, uy1, ux0, uy0, 0);

        const uint32_t dx0 = get_arg_val<uint32_t>(arg_off + 5);
        const uint32_t dy0 = get_arg_val<uint32_t>(arg_off + 6);
        const uint32_t dx1 = get_arg_val<uint32_t>(arg_off + 7);
        const uint32_t dy1 = get_arg_val<uint32_t>(arg_off + 8);
        dn_nd = get_arg_val<uint32_t>(arg_off + 9);
        dn_single_xy = (dx0 << 16) | dy0;
        dn_m = noc_index == 0 ? get_noc_multicast_addr(dx0, dy0, dx1, dy1, 0)
                              : get_noc_multicast_addr(dx1, dy1, dx0, dy0, 0);

        for (uint32_t i = 0; i < gy; ++i) peer_xy[i] = get_arg_val<uint32_t>(arg_off + 10 + i);
    }

    inline void slice(uint32_t total, uint32_t& t0, uint32_t& t1) const {
        t0 = (total * cy) / gy;
        t1 = (total * (cy + 1)) / gy;
    }

    inline void send_region(uint32_t l1_addr, uint32_t nbytes) const {
        if (!nbytes || gy <= 1) return;
        if (up_nd == 1) {
            noc_async_write(l1_addr, get_noc_addr(up_single_xy >> 16, up_single_xy & 0xffff, l1_addr), nbytes);
        } else if (up_nd > 1) {
            noc_async_write_multicast(l1_addr, up_m | l1_addr, nbytes, up_nd, false);
        }
        if (dn_nd == 1) {
            noc_async_write(l1_addr, get_noc_addr(dn_single_xy >> 16, dn_single_xy & 0xffff, l1_addr), nbytes);
        } else if (dn_nd > 1) {
            noc_async_write_multicast(l1_addr, dn_m | l1_addr, nbytes, dn_nd, false);
        }
    }

    inline void signal_and_wait(uint32_t sem_id, uint32_t stage_idx) const {
        if (gy <= 1) return;
        noc_async_write_barrier();
        const uint32_t sem_addr = get_semaphore(sem_id);
        for (uint32_t p = 0; p < gy; ++p) {
            if (p == cy) continue;
            const uint32_t xy = peer_xy[p];
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, sem_addr), 1);
        }
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
        noc_semaphore_wait_min(sem, stage_idx * (gy - 1));
    }
};

}  // namespace s_track
