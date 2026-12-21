// SPDX-License-Identifier: Apache-2.0
// FPU of3_edm_post writer (RISCV_1 / NOC_1): gathers cols 0..2 from fp32 TILE cb_xo and writes RM 384 B/page.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_api_addrgen.h"

static inline void gather_xyz_f32(const uint32_t* src, uint32_t* dst) {
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = a * 3;
        const uint32_t fi = a * 16;
        dst[o + 0] = src[fi + 0]; dst[o + 1] = src[fi + 1]; dst[o + 2] = src[fi + 2];
    }
    for (uint32_t a = 0; a < 16; ++a) {
        const uint32_t o = (a + 16) * 3;
        const uint32_t fi = 512 + a * 16;
        dst[o + 0] = src[fi + 0]; dst[o + 1] = src[fi + 1]; dst[o + 2] = src[fi + 2];
    }
}

void kernel_main() {
    const uint32_t b_idx    = get_arg_val<uint32_t>(0);
    const uint32_t tr_first = get_arg_val<uint32_t>(1);
    const uint32_t tr_count = get_arg_val<uint32_t>(2);
    if (tr_count == 0) return;

    constexpr uint32_t NT_A = get_compile_time_arg_val(0);
    constexpr auto xo_args = TensorAccessorArgs<1>();
    const auto s_xo = TensorAccessor(xo_args, get_common_arg_val<uint32_t>(0));

    constexpr uint32_t cb_xo = tt::CBIndex::c_8;  // MAX_TR * 4096 B fp32
    constexpr uint32_t cb_rm = tt::CBIndex::c_9;  // MAX_TR * 384 B

    const uint32_t rm_base = get_write_ptr(cb_rm);
    const uint32_t base_page = b_idx * NT_A + tr_first;
    for (uint32_t i = 0; i < tr_count; ++i) {
        cb_wait_front(cb_xo, 1);
        uint32_t* dst = reinterpret_cast<uint32_t*>(rm_base + i * 384);
        gather_xyz_f32(reinterpret_cast<const uint32_t*>(get_read_ptr(cb_xo)), dst);
        noc_async_write_page(base_page + i, s_xo, reinterpret_cast<uint32_t>(dst));
        noc_async_write_barrier();
        cb_pop_front(cb_xo, 1);
    }
}
