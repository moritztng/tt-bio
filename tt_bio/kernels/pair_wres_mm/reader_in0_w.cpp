// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Weight-resident 2D-multicast pair GEMM reader:
//   1. Loads each core's [Kt, pn] slice of W ONCE into cb_in1 (permanently resident in L1).
//   2. Streams X ([Mt, Kt]) across M_blk-row chunks via n_senders-striped row-multicast on NOC0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t pn = get_compile_time_arg_val(2);
    constexpr uint32_t M_blk = get_compile_time_arg_val(3);
    constexpr uint32_t in0_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t in1_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t transpose_b = get_compile_time_arg_val(6);
    constexpr uint32_t n_senders = get_compile_time_arg_val(7);
    constexpr uint32_t has_bias = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t n_start = get_arg_val<uint32_t>(0);
    const uint32_t m_blk_start = get_arg_val<uint32_t>(1);
    const uint32_t num_m_blks = get_arg_val<uint32_t>(2);
    const uint32_t my_sender = get_arg_val<uint32_t>(3);  // 0..n_senders-1, or 0xFFFFFFFF
    const uint32_t n_rx = get_arg_val<uint32_t>(4);       // gx - 1
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(5);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(6);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(7);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_bias = 2;
    constexpr uint32_t w_tiles = Kt * pn;
    constexpr uint32_t blk_tiles = M_blk * Kt;
    constexpr uint32_t m_per_sender = M_blk / n_senders;
    constexpr uint32_t chunk_tiles = m_per_sender * Kt;
    constexpr uint32_t chunk_bytes = chunk_tiles * in0_tile_bytes;

    // Phase 1: Load W slice [Kt, pn] ONCE into cb_in1 (and optional [1, pn] bias into cb_bias).
    const auto w_acc = TensorAccessor(w_args, w_addr, in1_tile_bytes);
    cb_reserve_back(cb_in1, w_tiles);
    uint32_t w_dst = get_write_ptr(cb_in1);
    if constexpr (transpose_b == 0) {
        for (uint32_t k = 0; k < Kt; ++k) {
            uint32_t row_base = k * Nt + n_start;
            for (uint32_t n = 0; n < pn; ++n) {
                noc_async_read_tile(row_base + n, w_acc, w_dst);
                w_dst += in1_tile_bytes;
            }
        }
    } else {
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t n = 0; n < pn; ++n) {
                noc_async_read_tile((n_start + n) * Kt + k, w_acc, w_dst);
                w_dst += in1_tile_bytes;
            }
        }
    }
    uint32_t b_base = 0;
    if constexpr (has_bias != 0) {
        const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
        const auto b_acc = TensorAccessor(b_args, b_addr, in1_tile_bytes);
        cb_reserve_back(cb_bias, pn);
        b_base = get_write_ptr(cb_bias);
        uint32_t b_dst = b_base;
        for (uint32_t n = 0; n < pn; ++n) {
            noc_async_read_tile(n_start + n, b_acc, b_dst);
            b_dst += in1_tile_bytes;
        }
    }
    noc_async_read_barrier();
    if constexpr (has_bias != 0) {
        // Broadcast row 0 of each 32x32 bf16 bias tile across all 32 rows in L1 ONCE.
        // Tile layout (uint32_t = 2 bf16): face 0 = [0..127] (row0=[0..7]), face 1 = [128..255]
        // (row0=[128..135]), face 2 = [256..383], face 3 = [384..511].
        for (uint32_t n = 0; n < pn; ++n) {
            volatile tt_l1_ptr uint32_t* p =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(b_base + n * in1_tile_bytes);
            uint32_t r0[8], r1[8];
            for (uint32_t i = 0; i < 8; ++i) {
                r0[i] = p[i];
                r1[i] = p[128 + i];
            }
            for (uint32_t row = 0; row < 16; ++row) {
                uint32_t off0 = row * 8;
                uint32_t off1 = 128 + off0;
                uint32_t off2 = 256 + off0;
                uint32_t off3 = 384 + off0;
                for (uint32_t i = 0; i < 8; ++i) {
                    if (row > 0) {
                        p[off0 + i] = r0[i];
                        p[off1 + i] = r1[i];
                    }
                    p[off2 + i] = r0[i];
                    p[off3 + i] = r1[i];
                }
            }
        }
        cb_push_back(cb_bias, pn);
    }
    cb_push_back(cb_in1, w_tiles);

    // Phase 2: Stream X [M_blk, Kt] via row-multicast across gx cores.
    uint32_t ready_addr[n_senders];
    uint32_t valid_addr[n_senders];
    uint64_t sender_ready_noc[n_senders];
    for (uint32_t s = 0; s < n_senders; ++s) {
        ready_addr[s] = get_semaphore(s);
        valid_addr[s] = get_semaphore(n_senders + s);
        uint32_t sx = get_arg_val<uint32_t>(9 + 2 * s);
        uint32_t sy = get_arg_val<uint32_t>(10 + 2 * s);
        sender_ready_noc[s] = get_noc_addr(sx, sy, ready_addr[s]);
    }

    const bool is_sender = (my_sender < n_senders);
    const auto x_acc = TensorAccessor(x_args, x_addr, in0_tile_bytes);
    const uint64_t mcast_base = (noc_index == 0)
        ? get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, 0)
        : get_noc_multicast_addr(mcast_x1, mcast_y1, mcast_x0, mcast_y0, 0);

    if (is_sender) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[my_sender]) = 1;
    }

    uint32_t m_row = m_blk_start * M_blk;
    for (uint32_t mb = 0; mb < num_m_blks; ++mb) {
        cb_reserve_back(cb_in0, blk_tiles);
        uint32_t l1_base = get_write_ptr(cb_in0);

        if (n_rx > 0) {
            for (uint32_t s = 0; s < n_senders; ++s) {
                if (s != my_sender) {
                    noc_semaphore_inc(sender_ready_noc[s], 1);
                }
            }
        }

        if (is_sender) {
            uint32_t my_m0 = m_row + my_sender * m_per_sender;
            uint32_t chunk_l1 = l1_base + my_sender * chunk_bytes;
            uint32_t dst = chunk_l1;
            uint32_t tile_id = my_m0 * Kt;
            for (uint32_t t = 0; t < chunk_tiles; ++t) {
                noc_async_read_tile(tile_id + t, x_acc, dst);
                dst += in0_tile_bytes;
            }
            noc_async_read_barrier();
            if (n_rx > 0) {
                volatile tt_l1_ptr uint32_t* my_ready =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr[my_sender]);
                noc_semaphore_wait(my_ready, n_rx);
                noc_semaphore_set(my_ready, 0);
                constexpr bool link_mcast = (n_senders == 1);
                noc_async_write_multicast(chunk_l1, mcast_base | chunk_l1, chunk_bytes, n_rx, link_mcast);
                noc_async_writes_flushed();
                noc_semaphore_set_multicast(valid_addr[my_sender], mcast_base | valid_addr[my_sender], n_rx);
                noc_async_writes_flushed();
            }
        }

        if (n_rx > 0) {
            for (uint32_t s = 0; s < n_senders; ++s) {
                if (s != my_sender) {
                    volatile tt_l1_ptr uint32_t* vs =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr[s]);
                    noc_semaphore_wait(vs, 1);
                    noc_semaphore_set(vs, 0);
                }
            }
        }

        cb_push_back(cb_in0, blk_tiles);
        m_row += M_blk;
    }

    if (is_sender && n_rx > 0) {
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
