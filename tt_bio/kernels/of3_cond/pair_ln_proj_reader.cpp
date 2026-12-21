// SPDX-License-Identifier: Apache-2.0
// RISCV_1: load wgc [288, 128] (9x4 bf16 tiles) once into L1 cb_w, then stream
// zij [1, N1, N2, 128] (4 tiles/row) + relpos [1, N1, N2, 139] (5 tiles/row, cols 139..159 zeroed)
// into double-buffered cb_x (9 tiles/row).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t NT_Z    = get_compile_time_arg_val(0); // 4
    constexpr uint32_t NT_R    = get_compile_time_arg_val(1); // 5
    constexpr uint32_t NT_O    = get_compile_time_arg_val(2); // 4
    constexpr uint32_t TAIL_C  = get_compile_time_arg_val(3); // 11
    constexpr uint32_t N_ROWS  = get_compile_time_arg_val(4);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(5);
    constexpr auto z_args = TensorAccessorArgs<6>();
    constexpr auto r_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();

    const uint32_t z_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t cid    = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x    = tt::CBIndex::c_0;
    constexpr uint32_t cb_ones = tt::CBIndex::c_1;
    constexpr uint32_t cb_w    = tt::CBIndex::c_2;
    constexpr uint32_t NT_TOT  = NT_Z + NT_R;
    constexpr uint32_t NT_W    = NT_TOT * NT_O;

    const uint32_t ts = get_tile_size(cb_x);
    const auto z_acc = TensorAccessor(z_args, z_addr, ts);
    const auto r_acc = TensorAccessor(r_args, r_addr, ts);
    const auto w_acc = TensorAccessor(w_args, w_addr, ts);

    // Fill 1 tile of exact bf16 1.0f (0x3f80).
    cb_reserve_back(cb_ones, 1);
    uint32_t* o_ptr = reinterpret_cast<uint32_t*>(get_write_ptr(cb_ones));
    for (uint32_t i = 0; i < 512; ++i) o_ptr[i] = 0x3f803f80u;
    cb_push_back(cb_ones, 1);

    // Load pre-centered wgc [288, 128] (9x4 = 36 tiles) once into L1.
    cb_reserve_back(cb_w, NT_W);
    uint32_t w_dst = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < NT_W; ++i) {
        noc_async_read_tile(i, w_acc, w_dst + i * ts);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w, NT_W);

    const uint32_t rows_base = N_ROWS / N_CORES;
    const uint32_t rows_rem  = N_ROWS % N_CORES;
    const uint32_t my_rows   = rows_base + (cid < rows_rem ? 1 : 0);
    const uint32_t row0      = cid * rows_base + (cid < rows_rem ? cid : rows_rem);

    for (uint32_t ri = 0; ri < my_rows; ++ri) {
        const uint32_t r = row0 + ri;
        cb_reserve_back(cb_x, NT_TOT);
        uint32_t dst = get_write_ptr(cb_x);
        const uint32_t z_base = r * NT_Z;
        const uint32_t r_base = r * NT_R;
        for (uint32_t k = 0; k < NT_Z; ++k) {
            noc_async_read_tile(z_base + k, z_acc, dst + k * ts);
        }
        for (uint32_t k = 0; k < NT_R; ++k) {
            noc_async_read_tile(r_base + k, r_acc, dst + (NT_Z + k) * ts);
        }
        noc_async_read_barrier();
        // Zero padded cols [TAIL_C..31] in the last relpos tile (4 faces of 16x16 bf16).
        if constexpr (TAIL_C > 0 && TAIL_C < 32) {
            uint16_t* t_ptr = reinterpret_cast<uint16_t*>(dst + (NT_TOT - 1) * ts);
            if constexpr (TAIL_C < 16) {
                for (uint32_t f_row = 0; f_row < 2; ++f_row) {
                    uint16_t* f0 = t_ptr + (f_row * 2) * 256;
                    for (uint32_t rr = 0; rr < 16; ++rr) {
                        uint16_t* rowp = f0 + rr * 16;
                        for (uint32_t cc = TAIL_C; cc < 16; ++cc) rowp[cc] = 0;
                    }
                    uint32_t* f1 = reinterpret_cast<uint32_t*>(t_ptr + (f_row * 2 + 1) * 256);
                    for (uint32_t i = 0; i < 128; ++i) f1[i] = 0;
                }
            } else {
                const uint32_t tc = TAIL_C - 16;
                for (uint32_t f_row = 0; f_row < 2; ++f_row) {
                    uint16_t* f1 = t_ptr + (f_row * 2 + 1) * 256;
                    for (uint32_t rr = 0; rr < 16; ++rr) {
                        uint16_t* rowp = f1 + rr * 16;
                        for (uint32_t cc = tc; cc < 16; ++cc) rowp[cc] = 0;
                    }
                }
            }
        }
        cb_push_back(cb_x, NT_TOT);
    }
}
