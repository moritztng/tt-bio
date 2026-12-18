// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Resident weights read once and multicast to the grid rectangle, for readers whose every core needs every weight
// tile (trimul T1, the T2 tails, the tri-attention tail). One core (the `sender`) reads the CB regions from DRAM as before and calls
// `send`; every other core skips the reads and calls `receive`. Receivers count themselves ready on the sender's
// semaphore 0; the sender then writes the regions and sets semaphore 1 on every core, ordered behind the data on
// the same path (pair_swiglu_ws's WS_MCAST handshake). Common args MC.. : x0, y0, x1, y1 (NOC coordinates of the
// rectangle), ncores, sender (x << 16 | y). The same bytes land at the same CB addresses, so results are unchanged.
#pragma once
#include "api/dataflow/dataflow_api.h"

namespace weight_mcast {

// n regions, addr[i] .. addr[i] + bytes[i] (bytes[i] > 0) of the sender's L1, the same addresses on every core.
template <uint32_t MC>
inline void send(const uint32_t* addr, const uint32_t* bytes, uint32_t n) {
    const uint32_t x0 = get_common_arg_val<uint32_t>(MC), y0 = get_common_arg_val<uint32_t>(MC + 1);
    const uint32_t x1 = get_common_arg_val<uint32_t>(MC + 2), y1 = get_common_arg_val<uint32_t>(MC + 3);
    const uint32_t ncores = get_common_arg_val<uint32_t>(MC + 4);
    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                      : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, ncores - 1);
    noc_semaphore_set(ready, 0);
    for (uint32_t i = 0; i < n; ++i) noc_async_write_multicast(addr[i], m | addr[i], bytes[i], ncores - 1, i + 1 == n);
    *valid = 1;
    noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), ncores - 1);
    noc_async_write_barrier();
}

template <uint32_t MC>
inline void receive() {
    const uint32_t sender_xy = get_common_arg_val<uint32_t>(MC + 5);
    noc_semaphore_inc(get_noc_addr(sender_xy >> 16, sender_xy & 0xffff, get_semaphore(0)), 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
}

// Repeated multicast of one region, sequenced by monotonically increasing `seq` (starts at 2 after initial send/receive).
template <uint32_t MC>
inline void send_seq(uint32_t addr, uint32_t bytes, uint32_t seq) {
    const uint32_t x0 = get_common_arg_val<uint32_t>(MC), y0 = get_common_arg_val<uint32_t>(MC + 1);
    const uint32_t x1 = get_common_arg_val<uint32_t>(MC + 2), y1 = get_common_arg_val<uint32_t>(MC + 3);
    const uint32_t ncores = get_common_arg_val<uint32_t>(MC + 4);
    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                      : get_noc_multicast_addr(x1, y1, x0, y0, 0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, ncores - 1);
    noc_semaphore_set(ready, 0);
    noc_async_write_multicast(addr, m | addr, bytes, ncores - 1, true);
    *valid = seq;
    noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), ncores - 1);
    noc_async_write_barrier();
}

template <uint32_t MC>
inline void receive_seq(uint32_t seq) {
    const uint32_t sender_xy = get_common_arg_val<uint32_t>(MC + 5);
    noc_semaphore_inc(get_noc_addr(sender_xy >> 16, sender_xy & 0xffff, get_semaphore(0)), 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), seq);
}

// Per-row 1D horizontal multicast on physical row `py` (x0 .. x1, gx cores, sender at (x0, py)).
template <uint32_t MC>
inline void send_row(const uint32_t* addr, const uint32_t* bytes, uint32_t n, uint32_t py, uint32_t seq) {
    const uint32_t x0 = get_common_arg_val<uint32_t>(MC);
    const uint32_t x1 = get_common_arg_val<uint32_t>(MC + 2);
    const uint32_t gx = get_common_arg_val<uint32_t>(MC + 4);
    const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, py, x1, py, 0)
                                      : get_noc_multicast_addr(x1, py, x0, py, 0);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    noc_semaphore_wait(ready, gx - 1);
    noc_semaphore_set(ready, 0);
    for (uint32_t i = 0; i < n; ++i) noc_async_write_multicast(addr[i], m | addr[i], bytes[i], gx - 1, i + 1 == n);
    *valid = seq;
    noc_semaphore_set_multicast(get_semaphore(1), m | get_semaphore(1), gx - 1);
    noc_async_write_barrier();
}

template <uint32_t MC>
inline void receive_row(uint32_t py, uint32_t seq) {
    const uint32_t x0 = get_common_arg_val<uint32_t>(MC);
    noc_semaphore_inc(get_noc_addr(x0, py, get_semaphore(0)), 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), seq);
}

// The same for a core set given as rectangles in runtime args from A on: nrect, then x0, y0, x1, y1, ndest per
// rectangle (NOC coordinates; ndest counts the rectangle's cores other than the sender). A raster range of the grid
// is at most three rectangles. Semaphores R (ready, on the sender) and V (valid), so a
// kernel that already uses semaphore 0 picks others.
template <uint32_t R, uint32_t V>
inline void send_rects(const uint32_t* addr, const uint32_t* bytes, uint32_t n, uint32_t A) {
    const uint32_t nrect = get_arg_val<uint32_t>(A);
    uint32_t total = 0;
    for (uint32_t r = 0; r < nrect; ++r) total += get_arg_val<uint32_t>(A + 5 + 5 * r);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(R));
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(V));
    noc_semaphore_wait(ready, total);
    noc_semaphore_set(ready, 0);
    *valid = 1;
    for (uint32_t r = 0; r < nrect; ++r) {
        const uint32_t b = A + 1 + 5 * r;
        const uint32_t x0 = get_arg_val<uint32_t>(b), y0 = get_arg_val<uint32_t>(b + 1);
        const uint32_t x1 = get_arg_val<uint32_t>(b + 2), y1 = get_arg_val<uint32_t>(b + 3);
        const uint32_t nd = get_arg_val<uint32_t>(b + 4);
        if (!nd) continue;
        const uint64_t m = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, 0)
                                          : get_noc_multicast_addr(x1, y1, x0, y0, 0);
        for (uint32_t i = 0; i < n; ++i) noc_async_write_multicast(addr[i], m | addr[i], bytes[i], nd, i + 1 == n);
        noc_semaphore_set_multicast(get_semaphore(V), m | get_semaphore(V), nd);
    }
    noc_async_write_barrier();
}

template <uint32_t R, uint32_t V>
inline void receive_from(uint32_t sender_xy) {
    noc_semaphore_inc(get_noc_addr(sender_xy >> 16, sender_xy & 0xffff, get_semaphore(R)), 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(V)), 1);
}

}  // namespace weight_mcast
