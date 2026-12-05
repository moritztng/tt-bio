// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused RFD4 PairBuilder double-RMSNorm + AdaLN backward writer
// (tt_bio/rfd4/nontrunk_fused.py):
//   Streams bank-staggered (dx_hi, dx_lo) bf16 tiles to canonical DRAM pages,
//   then flushes per-core fp32 partials (p_dBl, p_dGl, p_dlnw) to canonical column order.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t dx_hi_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dx_lo_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t p_bl_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t p_gl_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t p_lnw_addr = get_common_arg_val<uint32_t>(4);

    const uint32_t first_row = get_arg_val<uint32_t>(0);
    const uint32_t num_rows = get_arg_val<uint32_t>(1);
    const uint32_t core_id = get_arg_val<uint32_t>(2);
    const uint32_t bank_shift = get_arg_val<uint32_t>(3);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t DO_BL = get_compile_time_arg_val(1);
    constexpr uint32_t DO_GL = get_compile_time_arg_val(2);
    constexpr uint32_t DO_LNW = get_compile_time_arg_val(3);
    constexpr uint32_t DO_DX = get_compile_time_arg_val(4);

    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t cb_dx_hi = tt::CBIndex::c_16;
    constexpr uint32_t cb_dx_lo = tt::CBIndex::c_17;
    constexpr uint32_t cb_wo = tt::CBIndex::c_20;

    constexpr auto hi_args = TensorAccessorArgs<5>();
    constexpr auto lo_args = TensorAccessorArgs<hi_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<lo_args.next_compile_time_args_offset()>();

    if constexpr (DO_DX) {
        const auto shi = TensorAccessor(hi_args, dx_hi_addr);
        const auto slo = TensorAccessor(lo_args, dx_lo_addr);
        const uint32_t thi = get_tile_size(cb_dx_hi);
        const uint32_t tlo = get_tile_size(cb_dx_lo);
        for (uint32_t r = 0; r < num_rows; ++r) {
            const uint32_t page = (first_row + r) * Wt;
            cb_wait_front(cb_dx_hi, Wt);
            cb_wait_front(cb_dx_lo, Wt);
            uint32_t rhi = get_read_ptr(cb_dx_hi);
            uint32_t rlo = get_read_ptr(cb_dx_lo);
            uint32_t j = bank_shift;
            for (uint32_t k = 0; k < Wt; ++k, rhi += thi, rlo += tlo) {
                noc_async_write_page(page + j, shi, rhi);
                noc_async_write_page(page + j, slo, rlo);
                if (++j == Wt) {
                    j = 0;
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_dx_hi, Wt);
            cb_pop_front(cb_dx_lo, Wt);
        }
    }

    const uint32_t tw = get_tile_size(cb_wo);
    const uint32_t p_off = core_id * Wt;
    auto flush_partial = [&](uint32_t addr) {
        const auto sp = TensorAccessor(p_args, addr);
        cb_wait_front(cb_wo, Wt);
        uint32_t ra = get_read_ptr(cb_wo);
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k, ra += tw) {
            noc_async_write_page(p_off + j, sp, ra);
            if (++j == Wt) {
                j = 0;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_wo, Wt);
    };

    if constexpr (DO_BL) {
        flush_partial(p_bl_addr);
    }
    if constexpr (DO_GL) {
        flush_partial(p_gl_addr);
    }
    if constexpr (DO_LNW) {
        flush_partial(p_lnw_addr);
    }
    noc_async_write_barrier();
}
