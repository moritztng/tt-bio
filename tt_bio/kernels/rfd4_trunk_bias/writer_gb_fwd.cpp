// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// group_biases_fwd writer:
// Writes H_TOT contiguous head tiles per unit (b, ib, jb):
//   h in [0, HV)       -> out0[((b * HV + h) * NT + ib) * NT + jb]
//   h in [HV, 2*HV)    -> out1[((b * HV + (h - HV)) * NT + ib) * NT + jb]  (when N_OUT=2)
// Common args: [out0_addr, (out1_addr if N_OUT=2)].
// Per-core args: [u0, nunits].
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t HV = get_compile_time_arg_val(1);
    constexpr uint32_t H_TOT = get_compile_time_arg_val(2);
    constexpr uint32_t SW = get_compile_time_arg_val(3);  // divides H_TOT

    constexpr auto o_args = TensorAccessorArgs<4>();
    const auto so0 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
#if N_OUT == 2
    const auto so1 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
#endif

    const uint32_t u0 = get_arg_val<uint32_t>(0);
    const uint32_t nunits = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_out = 16;
    const uint32_t ts = get_tile_size(cb_out);

    for (uint32_t u = u0; u < u0 + nunits; ++u) {
        const uint32_t b = u / (NT * NT);
        const uint32_t ib = (u / NT) % NT;
        const uint32_t jb = u % NT;
        for (uint32_t h0 = 0; h0 < H_TOT; h0 += SW) {
            cb_wait_front(cb_out, SW);
            uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < SW; ++t, rd += ts) {
                const uint32_t h = h0 + t;
#if N_OUT == 2
                if (h < HV) {
                    noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
                } else {
                    noc_async_write_page(((b * HV + (h - HV)) * NT + ib) * NT + jb, so1, rd);
                }
#else
                noc_async_write_page(((b * HV + h) * NT + ib) * NT + jb, so0, rd);
#endif
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, SW);
        }
    }
    noc_async_write_barrier();
}
