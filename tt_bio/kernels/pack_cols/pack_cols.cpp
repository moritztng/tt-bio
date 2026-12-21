// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// pack_cols: extract the first K columns (K in {1, 2, 4}) from a bf16 TILE_LAYOUT
// tensor of shape [1, N, N_pad, 32] (padded last dim = 1 tile) into a compact bf16
// ROW_MAJOR_LAYOUT tensor of shape [N, N_pad * K].
//
// Only Face 0 (offset 0..511, rows 0..15) and Face 2 (offset 1024..1535, rows 16..31)
// are read from DRAM (50% DRAM read reduction), and each output row of N_pad * K * 2
// bytes is written in one contiguous noc_async_write. Bit-exact by construction.
//
// IMPORTANT: use the api/-prefixed include path (bare dataflow_api.h is a known
// device-wedge cause in this codebase).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t src_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t row0 = get_arg_val<uint32_t>(0);
    const uint32_t n_rows = get_arg_val<uint32_t>(1);

    constexpr uint32_t writer = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t mt = get_compile_time_arg_val(3);
    constexpr uint32_t k_cols = get_compile_time_arg_val(4);
    constexpr uint32_t out_row_bytes = get_compile_time_arg_val(5);
    constexpr auto src_args = TensorAccessorArgs<6>();
    constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    const auto src = TensorAccessor(src_args, src_addr);
    const auto dst = TensorAccessor(dst_args, dst_addr);

    constexpr uint32_t face_bytes = 512;      // 16 rows x 16 bf16
    constexpr uint32_t half_tile = 1024;      // Face 0 + Face 2
    constexpr uint32_t tile_face2_off = 1024; // byte offset of Face 2 inside a 2048 B tile

    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint32_t i = row0 + r;
        if constexpr (!writer) {
            cb_reserve_back(cb_in, mt);
            uint32_t l1 = get_write_ptr(cb_in);
            uint32_t t = i * mt;
            for (uint32_t j = 0; j < mt; ++j, ++t, l1 += half_tile) {
                const uint64_t addr = src.get_noc_addr(t);
                noc_async_read(addr, l1, face_bytes);
                noc_async_read(addr + tile_face2_off, l1 + face_bytes, face_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_in, mt);
        } else {
            cb_wait_front(cb_in, mt);
            cb_reserve_back(cb_out, 1);
            const uint32_t in_base = get_read_ptr(cb_in);
            const uint32_t out_base = get_write_ptr(cb_out);
            if constexpr (k_cols == 1) {
                uint16_t* d = reinterpret_cast<uint16_t*>(out_base);
                for (uint32_t j = 0; j < mt; ++j) {
                    const uint32_t f0 = in_base + j * half_tile;
                    const uint32_t f2 = f0 + face_bytes;
                    for (uint32_t q = 0; q < 16; ++q) {
                        d[q] = *reinterpret_cast<const uint16_t*>(f0 + q * 32);
                    }
                    for (uint32_t q = 0; q < 16; ++q) {
                        d[16 + q] = *reinterpret_cast<const uint16_t*>(f2 + q * 32);
                    }
                    d += 32;
                }
            } else if constexpr (k_cols == 2) {
                uint32_t* d = reinterpret_cast<uint32_t*>(out_base);
                for (uint32_t j = 0; j < mt; ++j) {
                    const uint32_t f0 = in_base + j * half_tile;
                    const uint32_t f2 = f0 + face_bytes;
                    for (uint32_t q = 0; q < 16; ++q) {
                        d[q] = *reinterpret_cast<const uint32_t*>(f0 + q * 32);
                    }
                    for (uint32_t q = 0; q < 16; ++q) {
                        d[16 + q] = *reinterpret_cast<const uint32_t*>(f2 + q * 32);
                    }
                    d += 32;
                }
            } else if constexpr (k_cols == 4) {
                uint32_t* d = reinterpret_cast<uint32_t*>(out_base);
                for (uint32_t j = 0; j < mt; ++j) {
                    const uint32_t f0 = in_base + j * half_tile;
                    const uint32_t f2 = f0 + face_bytes;
                    for (uint32_t q = 0; q < 16; ++q) {
                        const uint32_t* s = reinterpret_cast<const uint32_t*>(f0 + q * 32);
                        d[2 * q] = s[0];
                        d[2 * q + 1] = s[1];
                    }
                    for (uint32_t q = 0; q < 16; ++q) {
                        const uint32_t* s = reinterpret_cast<const uint32_t*>(f2 + q * 32);
                        d[32 + 2 * q] = s[0];
                        d[32 + 2 * q + 1] = s[1];
                    }
                    d += 64;
                }
            }
            cb_pop_front(cb_in, mt);
            cb_push_back(cb_out, 1);
            cb_wait_front(cb_out, 1);
            noc_async_write(out_base, dst.get_noc_addr(i), out_row_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 1);
        }
    }
    if constexpr (writer) {
        noc_async_write_barrier();
    }
}
