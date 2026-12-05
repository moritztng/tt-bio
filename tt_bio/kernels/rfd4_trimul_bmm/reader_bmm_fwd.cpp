// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Batched TriMul forward BMM reader (tt_bio/rfd4/trimul_bmm_fused.py).
// Whole-channel L1-resident loader for [B, C, N, N] @ [B, C, N, N] (MT=KT=NT=N/32, typically 8x8=64 tiles).
// Issues all KT*NT tiles of B[c] and MT*KT tiles of A[c] in one DRAM read burst per channel (1 barrier/channel),
// maximizing DRAM bank-level parallelism on Blackhole (120 cores, 12 DRAM channels).
// TA: A is stored [K, M], read in transposed tile order (k*MT + r) into cb_a_raw for single-shot L1 transpose.
// TB: B is stored [N, K], read in transposed tile order (n*KT + k) into cb_b; matmul unpacker transposes faces.
//
// Common runtime args: a_addr, b_addr.
// Per-core runtime args: first_ch, num_ch.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);

    const uint32_t first_ch = get_arg_val<uint32_t>(0);
    const uint32_t num_ch = get_arg_val<uint32_t>(1);

    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr bool TB = get_compile_time_arg_val(4);

    constexpr uint32_t cb_a = TA ? 2 : 0;
    constexpr uint32_t cb_b = 1;
    constexpr uint32_t A_TILES = MT * KT;
    constexpr uint32_t B_TILES = KT * NT;

    constexpr auto a_args = TensorAccessorArgs<5>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    const auto sa = TensorAccessor(a_args, a_addr);
    const auto sb = TensorAccessor(b_args, b_addr);

    const uint32_t tile_bytes_a = get_tile_size(cb_a);
    const uint32_t tile_bytes_b = get_tile_size(cb_b);

    for (uint32_t c = first_ch; c < first_ch + num_ch; ++c) {
        cb_reserve_back(cb_b, B_TILES);
        cb_reserve_back(cb_a, A_TILES);

        uint32_t wb = get_write_ptr(cb_b);
        const uint32_t b_base = c * B_TILES;
        if constexpr (TB) {
            for (uint32_t k = 0; k < KT; ++k) {
                for (uint32_t n = 0; n < NT; ++n, wb += tile_bytes_b) {
                    noc_async_read_page(b_base + n * KT + k, sb, wb);
                }
            }
        } else {
            for (uint32_t i = 0; i < B_TILES; ++i, wb += tile_bytes_b) {
                noc_async_read_page(b_base + i, sb, wb);
            }
        }

        uint32_t wa = get_write_ptr(cb_a);
        const uint32_t a_base = c * A_TILES;
        if constexpr (TA) {
            for (uint32_t r = 0; r < MT; ++r) {
                for (uint32_t k = 0; k < KT; ++k, wa += tile_bytes_a) {
                    noc_async_read_page(a_base + k * MT + r, sa, wa);
                }
            }
        } else {
            for (uint32_t i = 0; i < A_TILES; ++i, wa += tile_bytes_a) {
                noc_async_read_page(a_base + i, sa, wa);
            }
        }

        noc_async_read_barrier();
        cb_push_back(cb_b, B_TILES);
        cb_push_back(cb_a, A_TILES);
    }
}
