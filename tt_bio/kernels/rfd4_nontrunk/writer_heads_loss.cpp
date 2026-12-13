// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Hardware-SFPU fused RFD4 Heads Flow-Matching + Sequence CE writer (NCRISC)
// (tt_bio/rfd4/nontrunk_fused.py):
//   Zeroes cols 1..31 of loss tiles (clean [B, (2+DO_SEQ)*N, 1] TILE hygiene) and writes
//   d_ca, d_ll, optional d_seq (SEQ_WT tiles), and loss_packed directly to DRAM.
#include "api/dataflow/dataflow_api.h"

namespace {

FORCE_INLINE void zero_cols_1_to_31(uint32_t l1_addr) {
    uint32_t* f0 = reinterpret_cast<uint32_t*>(l1_addr);
    uint32_t* f1 = f0 + 256u;
    uint32_t* f2 = f0 + 512u;
    uint32_t* f3 = f0 + 768u;
    for (uint32_t r = 0; r < 16u; ++r) {
        const uint32_t off = r << 4;
        for (uint32_t c = 1u; c < 16u; ++c) {
            f0[off + c] = 0u;
            f2[off + c] = 0u;
        }
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        f1[i] = 0u;
        f3[i] = 0u;
    }
}

}  // namespace

void kernel_main() {
    const uint32_t dca_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t dll_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t dseq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t loss_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t first_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_trs = get_arg_val<uint32_t>(1);

    constexpr uint32_t DO_SEQ = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);  // N / 32 per batch
    constexpr uint32_t SEQ_WT = get_compile_time_arg_val(2);
    constexpr uint32_t N_LOSS_COLS = 2 + DO_SEQ;
    if (num_trs == 0) {
        return;
    }

    constexpr uint32_t cb_dca = tt::CBIndex::c_16;
    constexpr uint32_t cb_dll = tt::CBIndex::c_17;
    constexpr uint32_t cb_dseq = tt::CBIndex::c_18;
    constexpr uint32_t cb_lca = tt::CBIndex::c_19;
    constexpr uint32_t cb_lll = tt::CBIndex::c_20;
    constexpr uint32_t cb_lseq = tt::CBIndex::c_21;

    constexpr auto dca_args = TensorAccessorArgs<3>();
    constexpr auto dll_args = TensorAccessorArgs<dca_args.next_compile_time_args_offset()>();
    constexpr auto dseq_args = TensorAccessorArgs<dll_args.next_compile_time_args_offset()>();
    constexpr auto loss_args = TensorAccessorArgs<dseq_args.next_compile_time_args_offset()>();

    const auto sdca = TensorAccessor(dca_args, dca_addr);
    const auto sdll = TensorAccessor(dll_args, dll_addr);
    const auto sdseq = TensorAccessor(dseq_args, dseq_addr);
    const auto sloss = TensorAccessor(loss_args, loss_addr);

    for (uint32_t k = 0; k < num_trs; ++k) {
        const uint32_t page = first_tr + k;
        const uint32_t b = page / Nt;
        const uint32_t tr = page - b * Nt;
        const uint32_t loss_base = b * (N_LOSS_COLS * Nt) + tr;

        cb_wait_front(cb_dca, 1);
        cb_wait_front(cb_lca, 1);
        const uint32_t lca_ptr = get_read_ptr(cb_lca);
        zero_cols_1_to_31(lca_ptr);
        asm volatile("" ::: "memory");
        noc_async_write_page(page, sdca, get_read_ptr(cb_dca));
        noc_async_write_page(loss_base, sloss, lca_ptr);

        cb_wait_front(cb_dll, 1);
        cb_wait_front(cb_lll, 1);
        const uint32_t lll_ptr = get_read_ptr(cb_lll);
        zero_cols_1_to_31(lll_ptr);
        asm volatile("" ::: "memory");
        noc_async_write_page(page, sdll, get_read_ptr(cb_dll));
        noc_async_write_page(loss_base + Nt, sloss, lll_ptr);

        if constexpr (DO_SEQ != 0) {
            cb_wait_front(cb_lseq, 1);
            const uint32_t lseq_ptr = get_read_ptr(cb_lseq);
            zero_cols_1_to_31(lseq_ptr);
            asm volatile("" ::: "memory");
            noc_async_write_page(loss_base + 2 * Nt, sloss, lseq_ptr);

            cb_wait_front(cb_dseq, SEQ_WT);
            const uint32_t dseq_l1 = get_read_ptr(cb_dseq);
            const uint32_t seq_base = page * SEQ_WT;
            for (uint32_t t = 0; t < SEQ_WT; ++t) {
                noc_async_write_page(seq_base + t, sdseq, dseq_l1 + t * 4096u);
            }
        }

        noc_async_writes_flushed();
        cb_pop_front(cb_dca, 1);
        cb_pop_front(cb_dll, 1);
        cb_pop_front(cb_lca, 1);
        cb_pop_front(cb_lll, 1);
        if constexpr (DO_SEQ != 0) {
            cb_pop_front(cb_dseq, SEQ_WT);
            cb_pop_front(cb_lseq, 1);
        }
    }
    noc_async_write_barrier();
}
