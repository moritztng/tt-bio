// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Single-pass fused RFD4 PairBuilder index-to-TILE_LAYOUT bf16 embedding packer reader
// (tt_bio/rfd4/nontrunk_fused.py):
//   Reads compact uint8-packed (PACK_BYTES=1, 4 fields/u32), uint16-packed (PACK_BYTES=2,
//   2 fields/u32), or bit-packed 1-word (PACK_BYTES=3: [oh0:8][oh1:8][oh2:4][scalar:12])
//   indices (1 DRAM page per 32-row tile-row!), decodes all one-hot (step + large_oh + small_oh)
//   and scalar (binary + ternary) features directly into swizzled 32x32 bf16 TILE_LAYOUT tiles
//   in cb_out, eliminating ~20 eager ops and cutting PCIe H2D by up to 7x.
#include "api/dataflow/dataflow_api.h"

namespace {

constexpr uint32_t MAX_OH = 8;
constexpr uint32_t MAX_BIN = 16;

constexpr uint16_t BF16_POS1 = 0x3F80;  // +1.0 in bfloat16
constexpr uint16_t BF16_NEG1 = 0xBF80;  // -1.0 in bfloat16

// Swizzled uint16 element index within a 32x32 bf16 tile for (row r, col c) in [0..31]^2.
FORCE_INLINE uint32_t tile_elem_idx(uint32_t r, uint32_t c) {
    return ((r & 16u) << 5) | ((c & 16u) << 4) | ((r & 15u) << 4) | (c & 15u);
}

FORCE_INLINE void set_bf16(volatile tt_l1_ptr uint16_t* out_tiles, uint32_t r, uint32_t col, uint16_t val) {
    const uint32_t tile_col = col >> 5;
    const uint32_t elem = tile_elem_idx(r, col & 31u);
    out_tiles[(tile_col << 10) + elem] = val;
}

}  // namespace

void kernel_main() {
    const uint32_t idx_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t first_tr = get_arg_val<uint32_t>(0);
    const uint32_t num_trs = get_arg_val<uint32_t>(1);

    // Compile-time descriptor layout:
    //   [0] Wt = k_pack / 32
    //   [1] W_FIELDS = number of packed fields per element (multiple of 4/PACK_BYTES)
    //   [2] N_OH = number of one-hot fields (step + large_oh + small_oh), <= MAX_OH
    //   [3] HAS_SCALAR (0 or 1)
    //   [4] MISC_OFF (column offset of misc block)
    //   [5] N_BIN (number of binary scalar bits, <= MAX_BIN)
    //   [6] TERN_SLOT (0xFFFF if none, else slot offset inside misc block)
    //   [7] PACK_BYTES (1 for uint8-in-u32, 2 for uint16-in-u32)
    //   [8..8+2*MAX_OH-1]: pairs (oh_off[k], oh_dim[k]) for k = 0..MAX_OH-1
    //   [8+2*MAX_OH .. 8+2*MAX_OH+MAX_BIN-1]: bin_slot[b] for b = 0..MAX_BIN-1
    //   [8+2*MAX_OH+MAX_BIN]: TensorAccessorArgs for idx tensor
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
    constexpr uint32_t cb_out = tt::CBIndex::c_16;
    constexpr auto idx_args = TensorAccessorArgs<TA_OFF>();
    constexpr uint32_t IDX_PAGE_BYTES = (PACK_BYTES == 3u) ? (32u * 4u) : (32u * W_FIELDS * PACK_BYTES);
    const auto sidx = TensorAccessor(idx_args, idx_addr, IDX_PAGE_BYTES);
    const uint32_t out_u32_words = Wt * 512;  // 2048 B / 4 B = 512 uint32 per bf16 tile

    for (uint32_t tr = 0; tr < num_trs; ++tr) {
        cb_reserve_back(cb_idx, 1);
        const uint32_t idx_l1 = get_write_ptr(cb_idx);
        noc_async_read_page(first_tr + tr, sidx, idx_l1);
        noc_async_read_barrier();

        cb_reserve_back(cb_out, Wt);
        const uint32_t out_l1 = get_write_ptr(cb_out);

        volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
        for (uint32_t w = 0; w < out_u32_words; ++w) {
            out32[w] = 0;
        }

        volatile tt_l1_ptr uint16_t* out16 =
            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);

        if constexpr (PACK_BYTES == 3u) {
            const volatile tt_l1_ptr uint32_t* row_u32 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(idx_l1);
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
                        for (uint32_t bi = 0; bi < N_BIN; ++bi) {
                            if ((st >> bi) & 1u) {
                                set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                            }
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
        } else if constexpr (PACK_BYTES == 1) {
            const volatile tt_l1_ptr uint8_t* row_u8 =
                reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(idx_l1);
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
                        for (uint32_t bi = 0; bi < N_BIN; ++bi) {
                            if ((st >> bi) & 1u) {
                                set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                            }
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
            const volatile tt_l1_ptr uint16_t* row_u16 =
                reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(idx_l1);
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
                        for (uint32_t bi = 0; bi < N_BIN; ++bi) {
                            if ((st >> bi) & 1u) {
                                set_bf16(out16, r, MISC_OFF + bin_slot[bi], BF16_POS1);
                            }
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

        cb_push_back(cb_idx, 1);
        cb_pop_front(cb_idx, 1);
        cb_push_back(cb_out, Wt);
    }
}
