// SPDX-License-Identifier: Apache-2.0
//
// pack_atoms_tiled dual-RISC kernel (shared by reader/writer via RISCV_SPLIT):
// Direct bf16 TILE-to-TILE row gather for RFD3 _pack_atoms_device and _unpack_atoms_device.
// Zero compute, zero RM round-trip, zero pad, zero tilize: each RISC handles half of the
// rows in each assigned output row tile, reading 32B face-rows straight from DRAM into
// the output tile's exact face layout, then writing the finished CT tiles to DRAM.
//
// Compile-time args:
//   0: CT          (channel tiles, e.g. 4 for C=128)
//   1: OUT_ROW_MOD (A for pack, L for unpack)
//   2: OUT_TILES_G (a_tiles for pack, l_tiles for unpack)
//   3: OUT_PAD_G   (a_pad for pack, l_pad for unpack)
//   4: SRC_ROW_MOD (L+1 for pack, A for unpack)
//   5: SRC_VALID   (L for pack, A for unpack)
//   6: SRC_PAD_G   (l_pad for pack, a_pad for unpack)
//   7: IDX_TOTAL   (total valid entries in idx buffer)
//   8: HALF_ID     (0 = BRISC rows 0..15 / faces 0,1; 1 = NCRISC rows 16..31 / faces 2,3)
//   9..: TensorAccessorArgs for src, out, idx
//
// Common runtime args:
//   0: src_addr
//   1: out_addr
//   2: idx_addr
//
// Per-core runtime args:
//   0: first_rt
//   1: num_rt
#include "api/dataflow/dataflow_api.h"
#include <cstdint>

void kernel_main() {
    const uint32_t first_rt = get_arg_val<uint32_t>(0);
    const uint32_t num_rt = get_arg_val<uint32_t>(1);
    if (num_rt == 0) {
        return;
    }

    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t OUT_ROW_MOD = get_compile_time_arg_val(1);
    constexpr uint32_t OUT_TILES_G = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_PAD_G = get_compile_time_arg_val(3);
    constexpr uint32_t SRC_ROW_MOD = get_compile_time_arg_val(4);
    constexpr uint32_t SRC_VALID = get_compile_time_arg_val(5);
    constexpr uint32_t SRC_PAD_G = get_compile_time_arg_val(6);
    constexpr uint32_t IDX_TOTAL = get_compile_time_arg_val(7);
    constexpr uint32_t HALF_ID = get_compile_time_arg_val(8);

    constexpr auto src_args = TensorAccessorArgs<9>();
    constexpr auto out_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto idx_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    constexpr uint32_t TILE_B = 2048;
    constexpr uint32_t FACE_ROW_B = 32;  // 16 bf16
    constexpr uint32_t HALF_OFF = HALF_ID * 1024;
    constexpr uint32_t CB_OUT = HALF_ID == 0 ? 0 : 1;
    constexpr uint32_t CB_IDX = HALF_ID == 0 ? 2 : 3;
    // CB 4/5: 64B-aligned L1 staging buffer for BH-safe 64B DRAM reads (16 rows * 2 faces * CT * 64B).
    constexpr uint32_t STAGE_SLOT_B = 64;
    constexpr uint32_t CB_STAGE = HALF_ID == 0 ? 4 : 5;

    const auto s_src = TensorAccessor(src_args, get_common_arg_val<uint32_t>(0));
    const auto s_out = TensorAccessor(out_args, get_common_arg_val<uint32_t>(1));
    // idx is a contiguous 1D ROW_MAJOR uint32 buffer on DRAM (1 page = all IDX_TOTAL*4 bytes, or DRAM byte aligned).
    const uint32_t idx_base = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t IDX_BYTES = IDX_TOTAL * 4;
    const auto s_idx = TensorAccessor(idx_args, idx_base, IDX_BYTES);

    const uint32_t out_l1 = get_write_ptr(CB_OUT);   // CT * 1024 bytes (half-tile per col tile)
    const uint32_t idx_l1 = get_write_ptr(CB_IDX);   // 256 bytes
    const uint32_t stage_l1 = (get_write_ptr(CB_STAGE) + 63u) & ~63u;  // 64B-aligned
    constexpr uint32_t HALF_TILE_B = 1024;
    const uint64_t idx_page_noc = s_idx.get_noc_addr(0);

    for (uint32_t u = 0; u < num_rt; ++u) {
        const uint32_t rt = first_rt + u;
        const uint32_t g = rt / OUT_TILES_G;
        const uint32_t gt = rt % OUT_TILES_G;
        const uint32_t r0 = gt * 32 + HALF_ID * 16;

        // Fetch up to 16 uint32 indices for this half-tile in one DRAM read if valid.
        const uint32_t idx_off_start = g * OUT_ROW_MOD + r0;
        if (r0 < OUT_ROW_MOD) {
            uint32_t n_valid = OUT_ROW_MOD - r0;
            if (n_valid > 16) {
                n_valid = 16;
            }
            // DRAM read address and length aligned to 64B (safe for both WH 32B and BH 64B).
            uint32_t byte_off = idx_off_start * 4;
            uint32_t read_bytes = n_valid * 4;
            uint32_t align_off = byte_off & ~63u;
            uint32_t shift = byte_off - align_off;
            uint32_t align_len = (shift + read_bytes + 63u) & ~63u;
            if (align_off + align_len > ((IDX_BYTES + 63u) & ~63u)) {
                align_len = ((IDX_BYTES + 63u) & ~63u) - align_off;
            }
            noc_async_read(idx_page_noc + align_off, idx_l1, align_len);
            noc_async_read_barrier();
            volatile tt_l1_ptr uint32_t* idxs =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(idx_l1 + shift);

            // Track staged rows (bit k set when row k used 64B staging due to odd parity mismatch).
            uint32_t staged_mask = 0;
            uint32_t staged_sr = 0;  // bit k = (s_r & 1) for row k
            bool any_read = false;
            for (uint32_t k = 0; k < 16; ++k) {
                const uint32_t dst_l_off = k * FACE_ROW_B;
                const uint32_t dst_r_off = 512 + k * FACE_ROW_B;
                bool valid_row = false;
                uint32_t s_flat = 0;
                if (k < n_valid) {
                    const uint32_t s = idxs[k];
                    const uint32_t sg = s / SRC_ROW_MOD;
                    const uint32_t sr = s % SRC_ROW_MOD;
                    if (sr < SRC_VALID) {
                        valid_row = true;
                        s_flat = sg * SRC_PAD_G + sr;
                    }
                }
                if (valid_row) {
                    const uint32_t s_rt = s_flat >> 5;
                    const uint32_t s_r = s_flat & 31u;
                    const uint32_t s_face_base = (s_r >= 16 ? 1024 : 0) + (s_r & 15u) * FACE_ROW_B;
                    const uint32_t s_page0 = s_rt * CT;
                    // On Blackhole, 32B DRAM reads require src[5:0] == dst[5:0] or 64B-aligned read.
                    // Always issue 64B-aligned reads (matching src & ~63, dst & ~63, len=64) when parity
                    // mismatches; direct 32B read when src[5:0] == dst[5:0] avoids the L1 copy.
                    // Actually, issuing 64B-aligned reads via CB_STAGE is safe for all alignments on BH & WH.
                    if (((s_r ^ k) & 1u) == 0u) {
                        // src_l and dst_l_off agree mod 64: read 64B pair? No, direct 32B hits exact half.
                        for (uint32_t c = 0; c < CT; ++c) {
                            const uint32_t base_dst = out_l1 + c * HALF_TILE_B;
                            const uint64_t src_l = s_src.get_noc_addr(s_page0 + c, s_face_base);
                            noc_async_read(src_l, base_dst + dst_l_off, FACE_ROW_B);
                            noc_async_read(src_l + 512, base_dst + dst_r_off, FACE_ROW_B);
                        }
                    } else {
                        const uint32_t s_face_a64 = s_face_base & ~63u;
                        const uint32_t row_stage = stage_l1 + k * (CT * 2 * STAGE_SLOT_B);
                        for (uint32_t c = 0; c < CT; ++c) {
                            const uint64_t src_a64 = s_src.get_noc_addr(s_page0 + c, s_face_a64);
                            const uint32_t st_c = row_stage + c * (2 * STAGE_SLOT_B);
                            noc_async_read(src_a64, st_c, STAGE_SLOT_B);
                            noc_async_read(src_a64 + 512, st_c + STAGE_SLOT_B, STAGE_SLOT_B);
                        }
                        staged_mask |= (1u << k);
                        if (s_r & 1u) {
                            staged_sr |= (1u << k);
                        }
                    }
                    any_read = true;
                } else {
                    // Direct L1 scalar zero stores avoid polluting the NoC read queue on pad/sentinel rows.
                    for (uint32_t c = 0; c < CT; ++c) {
                        const uint32_t base_dst = out_l1 + c * HALF_TILE_B;
                        volatile tt_l1_ptr uint32_t* dl =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_dst + dst_l_off);
                        volatile tt_l1_ptr uint32_t* dr =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_dst + dst_r_off);
                        for (uint32_t w = 0; w < 8; ++w) {
                            dl[w] = 0;
                            dr[w] = 0;
                        }
                    }
                }
            }
            if (any_read) {
                noc_async_read_barrier();
            }
            // Copy selected 32B halves from 64B-aligned stage into out_l1.
            while (staged_mask) {
                const uint32_t k = static_cast<uint32_t>(__builtin_ctz(staged_mask));
                staged_mask &= staged_mask - 1u;
                const uint32_t half_b = ((staged_sr >> k) & 1u) ? FACE_ROW_B : 0u;
                const uint32_t dst_l_off = k * FACE_ROW_B;
                const uint32_t dst_r_off = 512 + k * FACE_ROW_B;
                const uint32_t row_stage = stage_l1 + k * (CT * 2 * STAGE_SLOT_B);
                for (uint32_t c = 0; c < CT; ++c) {
                    const uint32_t base_dst = out_l1 + c * HALF_TILE_B;
                    const uint32_t st_c = row_stage + c * (2 * STAGE_SLOT_B);
                    volatile tt_l1_ptr uint32_t* sl =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_c + half_b);
                    volatile tt_l1_ptr uint32_t* sr =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st_c + STAGE_SLOT_B + half_b);
                    volatile tt_l1_ptr uint32_t* dl =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_dst + dst_l_off);
                    volatile tt_l1_ptr uint32_t* dr =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base_dst + dst_r_off);
                    for (uint32_t w = 0; w < 8; ++w) {
                        dl[w] = sl[w];
                        dr[w] = sr[w];
                    }
                }
            }
        } else {
            // Entire half-tile is padding (e.g. A <= 16 and HALF_ID == 1).
            volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
            for (uint32_t w = 0; w < (CT * HALF_TILE_B) / 4; ++w) {
                op[w] = 0;
            }
        }

        // Write each column tile's 1024B half directly into DRAM tile at HALF_OFF.
        const uint32_t o_page0 = rt * CT;
        for (uint32_t c = 0; c < CT; ++c) {
            const uint64_t dst_noc = s_out.get_noc_addr(o_page0 + c, HALF_OFF);
            noc_async_write(out_l1 + c * HALF_TILE_B, dst_noc, HALF_TILE_B);
        }
        noc_async_write_barrier();
    }
}
