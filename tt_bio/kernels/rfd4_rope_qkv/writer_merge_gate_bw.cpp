// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused Post-SDPA Head-Merge + Sigmoid-Gate backward writer (v2).
// Eliminates 6 RISC-V software divisions per tile + uses noc_async_writes_flushed() pipelining.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t first_tile = get_arg_val<uint32_t>(0);
    const uint32_t num_tiles = get_arg_val<uint32_t>(1);
    if (num_tiles == 0) {
        return;
    }

    constexpr uint32_t GRAN = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t LT = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t cb_do = 16, cb_dg = 17;

    constexpr auto do_args = TensorAccessorArgs<4>();
    constexpr auto dg_args = TensorAccessorArgs<do_args.next_compile_time_args_offset()>();
    const auto sdo = TensorAccessor(do_args, get_common_arg_val<uint32_t>(0));
    const auto sdg = TensorAccessor(dg_args, get_common_arg_val<uint32_t>(1));

    const uint32_t tdo = get_tile_size(cb_do);
    const uint32_t tdg = get_tile_size(cb_dg);

    uint32_t p = first_tile;
    uint32_t r = p / Kt;
    uint32_t c = p - r * Kt;
    uint32_t b = r / LT;
    uint32_t lt = r - b * LT;
    uint32_t h = c / DT;
    uint32_t s = c - h * DT;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        cb_wait_front(cb_do, n);
        cb_wait_front(cb_dg, n);
        uint32_t rdo = get_read_ptr(cb_do);
        uint32_t rdg = get_read_ptr(cb_dg);
        for (uint32_t j = 0; j < n; ++j, ++p) {
            const uint32_t op = ((b * H + h) * LT + lt) * DT + s;
            noc_async_write_page(op, sdo, rdo);
            noc_async_write_page(p, sdg, rdg);
            rdo += tdo;
            rdg += tdg;
            if (++s == DT) {
                s = 0;
                if (++h == H) {
                    h = 0;
                    if (++lt == LT) {
                        lt = 0;
                        ++b;
                    }
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_do, n);
        cb_pop_front(cb_dg, n);
    }
    noc_async_write_barrier();
}
