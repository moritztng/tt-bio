// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gca_attn reader: reads Q [BT, 1, Q<=32, H*32], KV [BT, 1, K<=32, 2*H*32], mask [BT, 1, Q<=32, K<=32]
// (all bfloat16 TILE_LAYOUT, 1 tile tall per token) for a contiguous range of tokens [t0, t0 + nt).
// Also initializes cb_one with bf16(1.0) once at startup for reduce_tile.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t q_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t m_addr = get_common_arg_val<uint32_t>(2);

    const uint32_t t0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    if (nt == 0) {
        return;
    }

    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t NK = get_compile_time_arg_val(1);
    constexpr auto q_args = TensorAccessorArgs<2>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto m_args = TensorAccessorArgs<kv_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_q = 0;
    constexpr uint32_t cb_k = 1;
    constexpr uint32_t cb_v = 2;
    constexpr uint32_t cb_m = 3;
    constexpr uint32_t cb_one = 17;

    constexpr uint32_t TILE_BYTES = 32 * 32 * 2;
    const auto s_q = TensorAccessor(q_args, q_addr);
    const auto s_kv = TensorAccessor(kv_args, kv_addr);
    const auto s_m = TensorAccessor(m_args, m_addr);

    // Prime cb_one with bf16(1.0) = 0x3F80 once.
    cb_reserve_back(cb_one, 1);
    uint32_t* one_p = reinterpret_cast<uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < (TILE_BYTES / 4); ++i) {
        one_p[i] = 0x3F803F80u;
    }
    cb_push_back(cb_one, 1);

    const uint32_t end_t = t0 + nt;
    for (uint32_t t = t0; t < end_t; ++t) {
        cb_reserve_back(cb_q, H);
        cb_reserve_back(cb_k, H);
        cb_reserve_back(cb_v, H);
        cb_reserve_back(cb_m, 1);

        const uint32_t q_ptr = get_write_ptr(cb_q);
        const uint32_t k_ptr = get_write_ptr(cb_k);
        const uint32_t v_ptr = get_write_ptr(cb_v);
        const uint32_t m_ptr = get_write_ptr(cb_m);

        const uint32_t q_base = t * H;
        const uint32_t kv_base = t * (2 * H);
        for (uint32_t h = 0; h < H; ++h) {
            noc_async_read_tile(q_base + h, s_q, q_ptr + h * TILE_BYTES);
            noc_async_read_tile(kv_base + h, s_kv, k_ptr + h * TILE_BYTES);
            noc_async_read_tile(kv_base + H + h, s_kv, v_ptr + h * TILE_BYTES);
        }
        noc_async_read_tile(t, s_m, m_ptr);
        noc_async_read_barrier();

        cb_push_back(cb_q, H);
        cb_push_back(cb_k, H);
        cb_push_back(cb_v, H);

        // Tile-padded columns [NK, 32) carry 0.0 in DRAM; mask them to bf16(-1e20)
        // so softmax matches logical shape NK even on rows where all valid keys are -1e4.
        if constexpr (NK < 32) {
            constexpr uint16_t NEG_BF16 = 0xE0ADu;
            constexpr uint32_t NEG_PAIR = 0xE0ADE0ADu;
            volatile uint16_t* m16 = reinterpret_cast<volatile uint16_t*>(m_ptr);
            volatile uint32_t* m32 = reinterpret_cast<volatile uint32_t*>(m_ptr);
            if constexpr (NK < 16) {
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t row0 = r * 16;
                    const uint32_t row2 = 512 + r * 16;
                    for (uint32_t c = NK; c < 16; ++c) {
                        m16[row0 + c] = NEG_BF16;
                        m16[row2 + c] = NEG_BF16;
                    }
                }
                for (uint32_t i = 128; i < 256; ++i) {
                    m32[i] = NEG_PAIR;
                }
                for (uint32_t i = 384; i < 512; ++i) {
                    m32[i] = NEG_PAIR;
                }
            } else {
                constexpr uint32_t c0 = NK - 16;
                for (uint32_t r = 0; r < 16; ++r) {
                    const uint32_t row1 = 256 + r * 16;
                    const uint32_t row3 = 768 + r * 16;
                    for (uint32_t c = c0; c < 16; ++c) {
                        m16[row1 + c] = NEG_BF16;
                        m16[row3 + c] = NEG_BF16;
                    }
                }
            }
        }

        cb_push_back(cb_m, 1);
    }
}
