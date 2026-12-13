// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dual-RISC fused RFD4 PairBuilder index-to-TILE_LAYOUT bf16 embedding packer (BRISC half, NOC0)
// (tt_bio/rfd4/nontrunk_fused.py):
//   - BRISC (NOC0) and NCRISC (NOC1) split each core's tile-rows 50/50 (240 RISCs active!).
//   - Batched 16-page index prefetch per DRAM read barrier.
//   - Hardware local L1-to-L1 NOC DMA zeroing of double-buffered output slots overlapped with decode.
//   - Non-volatile writes + __builtin_ctz bit-scan for scalar binary bits + bank-staggered DRAM writes.
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MAX_OH = 8;
constexpr uint32_t MAX_BIN = 16;
constexpr uint32_t IDX_BATCH = 16;

constexpr uint16_t BF16_POS1 = 0x3F80;  // +1.0 in bfloat16
constexpr uint16_t BF16_NEG1 = 0xBF80;  // -1.0 in bfloat16

FORCE_INLINE uint32_t tile_elem_idx(uint32_t r, uint32_t c) {
    return ((r & 16u) << 5) | ((c & 16u) << 4) | ((r & 15u) << 4) | (c & 15u);
}

FORCE_INLINE void set_bf16(uint16_t* out_tiles, uint32_t r, uint32_t col, uint16_t val) {
    const uint32_t tile_col = col >> 5;
    const uint32_t elem = tile_elem_idx(r, col & 31u);
    out_tiles[(tile_col << 10) + elem] = val;
}

}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_trs = get_arg_val<uint32_t>(1);
    const uint32_t bank_shift = get_arg_val<uint32_t>(2);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t W_FIELDS = get_compile_time_arg_val(1);
    constexpr uint32_t N_OH = get_compile_time_arg_val(2);
    constexpr uint32_t HAS_SCALAR = get_compile_time_arg_val(3);
    constexpr uint32_t MISC_OFF = get_compile_time_arg_val(4);
    constexpr uint32_t N_BIN = get_compile_time_arg_val(5);
    constexpr uint32_t TERN_SLOT = get_compile_time_arg_val(6);
    constexpr uint32_t PACK_BYTES = get_compile_time_arg_val(7);

    constexpr uint32_t OH_BASE = 8;
    constexpr uint32_t BIN_BASE = OH_BASE + 2 * MAX_OH;
    constexpr uint32_t TA_OFF = BIN_BASE + MAX_BIN;

    if (num_trs == 0) {
        return;
    }

    uint32_t oh_off[MAX_OH];
    uint32_t oh_dim[MAX_OH];
    oh_off[0] = get_compile_time_arg_val(OH_BASE + 0);  oh_dim[0] = get_compile_time_arg_val(OH_BASE + 1);
    oh_off[1] = get_compile_time_arg_val(OH_BASE + 2);  oh_dim[1] = get_compile_time_arg_val(OH_BASE + 3);
    oh_off[2] = get_compile_time_arg_val(OH_BASE + 4);  oh_dim[2] = get_compile_time_arg_val(OH_BASE + 5);
    oh_off[3] = get_compile_time_arg_val(OH_BASE + 6);  oh_dim[3] = get_compile_time_arg_val(OH_BASE + 7);
    oh_off[4] = get_compile_time_arg_val(OH_BASE + 8);  oh_dim[4] = get_compile_time_arg_val(OH_BASE + 9);
    oh_off[5] = get_compile_time_arg_val(OH_BASE + 10); oh_dim[5] = get_compile_time_arg_val(OH_BASE + 11);
    oh_off[6] = get_compile_time_arg_val(OH_BASE + 12); oh_dim[6] = get_compile_time_arg_val(OH_BASE + 13);
    oh_off[7] = get_compile_time_arg_val(OH_BASE + 14); oh_dim[7] = get_compile_time_arg_val(OH_BASE + 15);

    uint32_t bin_slot[MAX_BIN];
    bin_slot[0]  = get_compile_time_arg_val(BIN_BASE + 0);
    bin_slot[1]  = get_compile_time_arg_val(BIN_BASE + 1);
    bin_slot[2]  = get_compile_time_arg_val(BIN_BASE + 2);
    bin_slot[3]  = get_compile_time_arg_val(BIN_BASE + 3);
    bin_slot[4]  = get_compile_time_arg_val(BIN_BASE + 4);
    bin_slot[5]  = get_compile_time_arg_val(BIN_BASE + 5);
    bin_slot[6]  = get_compile_time_arg_val(BIN_BASE + 6);
    bin_slot[7]  = get_compile_time_arg_val(BIN_BASE + 7);
    bin_slot[8]  = get_compile_time_arg_val(BIN_BASE + 8);
    bin_slot[9]  = get_compile_time_arg_val(BIN_BASE + 9);
    bin_slot[10] = get_compile_time_arg_val(BIN_BASE + 10);
    bin_slot[11] = get_compile_time_arg_val(BIN_BASE + 11);
    bin_slot[12] = get_compile_time_arg_val(BIN_BASE + 12);
    bin_slot[13] = get_compile_time_arg_val(BIN_BASE + 13);
    bin_slot[14] = get_compile_time_arg_val(BIN_BASE + 14);
    bin_slot[15] = get_compile_time_arg_val(BIN_BASE + 15);

    constexpr uint32_t cb_idx = tt::CBIndex::c_0;
    constexpr uint32_t cb_zero = tt::CBIndex::c_2;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    constexpr auto idx_args = TensorAccessorArgs<TA_OFF>();
    constexpr auto out_args = TensorAccessorArgs<idx_args.next_compile_time_args_offset()>();
    constexpr uint32_t IDX_PAGE_BYTES = (PACK_BYTES == 3u) ? (32u * 4u) : (32u * W_FIELDS * PACK_BYTES);
    const auto sidx = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const auto sout = TensorAccessor(out_args, out_addr);

    constexpr uint32_t TILE_BYTES = 2048u;
    constexpr uint32_t OUT_BYTES = Wt * TILE_BYTES;
    constexpr uint32_t BIN_MASK = (N_BIN >= 32u) ? 0xFFFFFFFFu : ((1u << N_BIN) - 1u);

    // Static L1 zero template (zeroed once per kernel launch).
    cb_reserve_back(cb_zero, Wt);
    const uint32_t zero_l1 = get_write_ptr(cb_zero);
    {
        uint32_t* z32 = reinterpret_cast<uint32_t*>(zero_l1);
        const uint32_t n_words = Wt * 512u;
        for (uint32_t w = 0; w < n_words; ++w) {
            z32[w] = 0;
        }
        asm volatile("" ::: "memory");
    }
    const uint64_t zero_noc = get_noc_addr(zero_l1);

    // Fixed double-buffered output L1 slots + batched index L1 buffer.
    cb_reserve_back(cb_out, 2 * Wt);
    const uint32_t out_slots[2] = {get_write_ptr(cb_out), get_write_ptr(cb_out) + OUT_BYTES};

    cb_reserve_back(cb_idx, IDX_BATCH);
    const uint32_t idx_base_l1 = get_write_ptr(cb_idx);

    // Kick off first slot zeroing + first batch of index reads under one barrier.
    noc_async_read(zero_noc, out_slots[0], OUT_BYTES);
    const uint32_t first_cnt = (num_trs < IDX_BATCH) ? num_trs : IDX_BATCH;
    for (uint32_t bi = 0; bi < first_cnt; ++bi) {
        noc_async_read_page(first_tr + bi, sidx, idx_base_l1 + bi * IDX_PAGE_BYTES);
    }

    uint32_t cur = 0;
    for (uint32_t tr = 0; tr < num_trs; ++tr) {
        const uint32_t b_off = tr & (IDX_BATCH - 1u);
        if (tr > 0 && b_off == 0) {
            const uint32_t rem = num_trs - tr;
            const uint32_t cnt = (rem < IDX_BATCH) ? rem : IDX_BATCH;
            for (uint32_t bi = 0; bi < cnt; ++bi) {
                noc_async_read_page(first_tr + tr + bi, sidx, idx_base_l1 + bi * IDX_PAGE_BYTES);
            }
        }
        noc_async_read_barrier();

        const uint32_t next = cur ^ 1u;
        if (tr + 1u < num_trs) {
            if (tr >= 1u) {
                noc_async_writes_flushed();
            }
            noc_async_read(zero_noc, out_slots[next], OUT_BYTES);
        }

        const uint32_t idx_l1 = idx_base_l1 + b_off * IDX_PAGE_BYTES;
        uint16_t* out16 = reinterpret_cast<uint16_t*>(out_slots[cur]);

        if constexpr (PACK_BYTES == 3u) {
            const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(idx_l1);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t w = row_u32[r];
                const uint32_t v0 = w & 0xFFu;
                if (v0 < oh_dim[0]) {
                    set_bf16(out16, r, oh_off[0] + v0, BF16_POS1);
                }
                const uint32_t v1 = (w >> 8) & 0xFFu;
                if (v1 < oh_dim[1]) {
                    set_bf16(out16, r, oh_off[1] + v1, BF16_POS1);
                }
                const uint32_t v2 = (w >> 16) & 0xFu;
                if (v2 < oh_dim[2]) {
                    set_bf16(out16, r, oh_off[2] + v2, BF16_POS1);
                }
                if constexpr (HAS_SCALAR != 0) {
                    const uint32_t st = w >> 20;
                    if (st != 0) {
                        uint32_t bits = st & BIN_MASK;
                        while (bits != 0) {
                            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bits));
                            bits &= bits - 1u;
                            set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                        }
                        if constexpr (TERN_SLOT != 0xFFFFu) {
                            const uint32_t tv = st >> N_BIN;
                            if (tv == 1u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_POS1);
                            } else if (tv == 2u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_NEG1);
                            }
                        }
                    }
                }
            }
        } else if constexpr (PACK_BYTES == 1u) {
            const uint8_t* row_u8 = reinterpret_cast<const uint8_t*>(idx_l1);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t base = r * W_FIELDS;
                for (uint32_t k = 0; k < N_OH; ++k) {
                    const uint32_t v = static_cast<uint32_t>(row_u8[base + k]);
                    if (v < oh_dim[k]) {
                        set_bf16(out16, r, oh_off[k] + v, BF16_POS1);
                    }
                }
                if constexpr (HAS_SCALAR != 0) {
                    const uint32_t st = static_cast<uint32_t>(row_u8[base + N_OH]);
                    if (st != 0) {
                        uint32_t bits = st & BIN_MASK;
                        while (bits != 0) {
                            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bits));
                            bits &= bits - 1u;
                            set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                        }
                        if constexpr (TERN_SLOT != 0xFFFFu) {
                            const uint32_t tv = st >> N_BIN;
                            if (tv == 1u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_POS1);
                            } else if (tv == 2u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_NEG1);
                            }
                        }
                    }
                }
            }
        } else {
            const uint16_t* row_u16 = reinterpret_cast<const uint16_t*>(idx_l1);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t base = r * W_FIELDS;
                for (uint32_t k = 0; k < N_OH; ++k) {
                    const uint32_t v = static_cast<uint32_t>(row_u16[base + k]);
                    if (v < oh_dim[k]) {
                        set_bf16(out16, r, oh_off[k] + v, BF16_POS1);
                    }
                }
                if constexpr (HAS_SCALAR != 0) {
                    const uint32_t st = static_cast<uint32_t>(row_u16[base + N_OH]);
                    if (st != 0) {
                        uint32_t bits = st & BIN_MASK;
                        while (bits != 0) {
                            const uint32_t bi = static_cast<uint32_t>(__builtin_ctz(bits));
                            bits &= bits - 1u;
                            set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                        }
                        if constexpr (TERN_SLOT != 0xFFFFu) {
                            const uint32_t tv = st >> N_BIN;
                            if (tv == 1u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_POS1);
                            } else if (tv == 2u) {
                                set_bf16(out16, r, MISC_OFF + TERN_SLOT, BF16_NEG1);
                            }
                        }
                    }
                }
            }
        }
        asm volatile("" ::: "memory");

        const uint32_t page = (first_tr + tr) * Wt;
        uint32_t j = bank_shift;
        for (uint32_t k = 0; k < Wt; ++k) {
            noc_async_write_page(page + j, sout, out_slots[cur] + j * TILE_BYTES);
            if (++j == Wt) {
                j = 0;
            }
        }
        cur = next;
    }
    noc_async_write_barrier();
}
