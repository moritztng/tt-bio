// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// rne_add compute: out = round_rne_bf16(a + b), a and b bfloat16, one pass.
//
// The whole point of this kernel is the WIDTH of the intermediate. `ttnn.add` on two bfloat16
// operands does not compute this function -- measured against a float64 reference it misses on
// 11.0 % of random pairs, 6.1 % at a 256x operand ratio and 50.1 % on real ties -- and a mixed
// add with one float32 operand misses on exactly the same elements, so the datapath follows the
// narrowest operand and `dtype=` cannot buy width (`state/perf10/bcx-CALLS.md`, leg 2). AF2 buys
// the wide answer with four ttnn calls and 30 B/element; this buys it with one and 6.
//
// Three things are load-bearing, and all three are GRADED against a float64 host reference in
// `perf/bcx_p10_rneker/grade.py` rather than argued. The measurements are on qb2 card 0, 4 cases
// x 82,944 elements, AICLK 1350 during:
//
//   * `fp32_dest_acc_en=True` in the descriptor, so DEST is 32 bits. Packing the float32 DEST
//     into a bfloat16 CB with `add_tiles` and nothing else reproduces `ttnn.add`'s answer element
//     for element (97,234 of 331,776 wrong, the same 97,234), for two reasons that cancel into
//     one number: see the next two points.
//
//   * ADD_MODE=1, the SFPU add. Read back as float32 the SFPU add is the exact sum on 82,944 of
//     82,944 elements; the FPU's `add_tiles` is exact on 76,488 of 82,944 (92.2 %) at the same
//     32-bit DEST. The FPU arm is kept because it is the cheaper instruction and it is the
//     control that shows the loss is in the adder and not in the pack.
//
//   * ROUND_MODE=1, `rne_bf16_in_place` below. The PACKER converts a float32 DEST to bfloat16 by
//     rounding ties AWAY FROM ZERO (`reblock_permute_gated`'s header records the same thing from
//     the other side), so with an exact sum in DEST it is still wrong on 50.055 % of real ties.
//     Rounding to even in the SFPU first leaves a value that is already exactly bfloat16-
//     representable, and the pack becomes a pure format change with no tie left to break.
//
// MASKED=1 is AF2's dropout folded into its residual: out = rne(a + rne(b * m)), m one tile of a
// keep-mask slab of MT tiles held in c_2 for the whole call, indexed by global page % MT. A bf16 x
// bf16 product has 16 significant bits, so the SFPU multiply into the 32-bit DEST is exact and the
// first RNE gives what torch's bfloat16 multiply gives; the add and its RNE are the unmasked path.
// Three DEST slots a tile, so the host caps GRAN at 1.
//
// DUAL=1 is the fp32 residual write (`residual_dual`): a float32 residual plus a bfloat16 update,
// written twice from one read, the exact float32 sum to c_16 and the same sum rounded to even to
// bfloat16 into c_17, which is the copy the next sublayer reads. The sum is computed into two DEST
// slots (both SFPU adds are the same exact instruction on the same operands), one is packed as it
// is and the other is rounded in place first, so the bfloat16 copy is `typecast`'s RNE of the
// float32 result, bit for bit. Three DEST slots a tile, so the host caps GRAN at 1.
//
// `widen_add` is the same program at ADD_MODE=1, ROUND_MODE=0 with a float32 output CB: the
// backward's gradient fan-in, `f32(a) + f32(b)` rounded once to float32. A bfloat16 operand widens
// exactly on the way into DEST; a float32 one is unpacked straight to DEST (`UnpackToDestFp32`,
// set by the host), because through SrcA it would lose 13 mantissa bits to the 19-bit register.
//
// WHAT DOES NOT WORK, so nobody spends the day on it again: `typecast_tile<Float32, Float16_b>`
// is the right arithmetic -- it is `bits + 0x7fff + lsb`, which IS round-half-to-even -- and it
// cannot be used from a 32-bit-DEST kernel. Its store is scheduled through SFPLOADMACRO, and the
// DEST word it leaves is a 32-bit store on one face and a 16-bit store on the others: face 0 of
// each tile reads back as the biased float32 and faces 1-3 read back as `0x0000xxxx`. Graded, it
// is wrong on 93.6-96.8 % of elements whether or not the low half is then masked off. The
// arithmetic below is that function's, open-coded, with a 32-bit store.
#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#include "../genq/genq_split.h"

#include "../common/rne_bf16.hpp"

#ifdef TRISC_MATH
namespace ckernel {
namespace sfpu {

// Fused exact fp32 add + exact RNE bf16 rounding in a single SFPU pass.
// Reads DST[0] (a) and DST[1] (b), computes exact fp32 s = a + b:
//   - WRITE_F32_COPY=true (DUAL): stores fp32 s in DST[0] and RNE-rounded bf16(s) in DST[1].
//   - WRITE_F32_COPY=false (rne_add / round_add): stores RNE-rounded bf16(s) in DST[0].
// Uses only 2 DEST slots per tile and eliminates the duplicate add_binary_tile + separate RNE pass.
template <bool WRITE_F32_COPY, int ITERATIONS = 8>
inline void add_rne_bf16_fused() {
    constexpr std::uint32_t dst_tile_size_sfpi = 32;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat a = sfpi::dst_reg[0];
        sfpi::vFloat b = sfpi::dst_reg[dst_tile_size_sfpi];
        sfpi::vFloat s = a + b;
        if constexpr (WRITE_F32_COPY) {
            sfpi::dst_reg[0] = s;
        }
        constexpr std::uint32_t out_slot = WRITE_F32_COPY ? dst_tile_size_sfpi : 0;
#ifdef ARCH_BLACKHOLE
        sfpi::vInt v = sfpi::reinterpret<sfpi::vInt>(s);
        sfpi::vInt lsb = (v >> 16) & 1;
        v = v + 0x7fff + lsb;
        sfpi::dst_reg[out_slot] = v & static_cast<int>(0xFFFF0000);
#else
        // Wormhole SFPU vFloat LREG layout is permuted relative to IEEE-754; round-trip
        // through DEST so SFPLOAD(INT32)/SFPSTORE(INT32) operate on raw IEEE-754 bits.
        sfpi::dst_reg[out_slot] = s;
        sfpi::vInt v = sfpi::dst_reg[out_slot];
        sfpi::vInt lsb = (v >> 16) & 1;
        v = v + 0x7fff + lsb;
        sfpi::dst_reg[out_slot] = v & static_cast<int>(0xFFFF0000);
#endif
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
#endif

static_assert(DST_ACCUM_MODE == 1, "rne_add needs a 32-bit DEST (fp32_dest_acc_en)");

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);    // c_0
    constexpr uint32_t cb_b = get_compile_time_arg_val(1);    // c_1
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);  // c_16
    constexpr uint32_t GRAN = get_compile_time_arg_val(3);
    constexpr uint32_t ADD_MODE = get_compile_time_arg_val(4);    // 0 = FPU add_tiles, 1 = SFPU
    constexpr uint32_t ROUND_MODE = get_compile_time_arg_val(5);  // 0 = packer, 1 = SFPU RNE

    // See the reader for what GENQ_COMPACT buys and what checks it. Only the tile COUNT is
    // needed here: this kernel never addresses a tensor, it drains what the reader pushes.
    constexpr uint32_t G = 6;
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t num_tiles;
    if constexpr (COMPACT) {
        num_tiles = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y()).num;
    } else {
        num_tiles = get_arg_val<uint32_t>(0);
    }

    constexpr uint32_t MASKED = get_compile_time_arg_val(G + 8);
    constexpr uint32_t MT = get_compile_time_arg_val(G + 9);
    constexpr uint32_t cb_m = 2;  // c_2
    constexpr uint32_t DUAL = get_compile_time_arg_val(G + 10);
    constexpr uint32_t cb_out16 = 17;  // c_17
    static_assert(!DUAL || (ADD_MODE == 1 && ROUND_MODE == 1 && !MASKED), "the dual write is the exact arm");
    // At file scope of a non-template function a discarded `if constexpr` branch is still
    // checked, so this cannot sit inside the MASKED branch: it would fail every unmasked arm.
    static_assert(!MASKED || (ADD_MODE == 1 && ROUND_MODE == 1), "the masked residual is the exact arm");
    uint32_t page = 0;
    if constexpr (MASKED) {
        if constexpr (COMPACT) {
            page = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                               get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                               get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                               get_compile_time_arg_val(G + 7)>(
                get_absolute_logical_x(), get_absolute_logical_y()).first;
        } else {
            page = get_arg_val<uint32_t>(1);
        }
    }

    // The SFPU add holds both operands in DEST, so it costs two slots a tile where the FPU add
    // costs one. Fused DUAL uses only 2 slots (DST[0]=fp32 sum, DST[1]=RNE bf16 sum).
    constexpr uint32_t SLOTS = MASKED ? 3 : (ADD_MODE == 1) ? 2 : 1;

    binary_op_init_common(cb_a, cb_b, cb_out);
    if constexpr (MASKED) {
        cb_wait_front(cb_m, MT);
    }

    bool flip = false;
    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;

        cb_wait_front(cb_a, n);
        cb_wait_front(cb_b, n);
        cb_reserve_back(cb_out, n);
        if constexpr (DUAL) {
            cb_reserve_back(cb_out16, n);
        }

        tile_regs_acquire();
        if constexpr (MASKED) {
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t s0 = SLOTS * j;
                copy_tile_to_dst_init_short_with_dt(cb_a, cb_b);
                copy_tile(cb_b, j, s0 + 1);
                copy_tile_to_dst_init_short_with_dt(cb_b, cb_m);
                copy_tile(cb_m, (page + i + j) % MT, s0 + 2);
                mul_binary_tile_init();
                mul_binary_tile(s0 + 1, s0 + 2, s0 + 1);
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                    ckernel::sfpu::rne_bf16_in_place<false>, s0 + 1,
                    static_cast<int>(VectorMode::RC))));
                copy_tile_to_dst_init_short_with_dt(cb_m, cb_a);
                copy_tile(cb_a, j, s0);
                add_binary_tile_init();
                add_binary_tile(s0, s0 + 1, s0);
            }
            if constexpr (ROUND_MODE == 1) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t j = 0; j < n; ++j) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, SLOTS * j,
                        static_cast<int>(VectorMode::RC))));
                }
            }
        } else if constexpr (ADD_MODE == 1) {
            // Batch all n tiles per CB and alternate CB order across iterations to halve
            // unpacker data-format reconfigs when cb_a and cb_b differ in dtype.
            if (!flip) {
                copy_tile_to_dst_init_short(cb_a);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_a, j, SLOTS * j);
                }
                copy_tile_to_dst_init_short_with_dt(cb_a, cb_b);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_b, j, SLOTS * j + 1);
                }
            } else {
                copy_tile_to_dst_init_short(cb_b);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_b, j, SLOTS * j + 1);
                }
                copy_tile_to_dst_init_short_with_dt(cb_b, cb_a);
                for (uint32_t j = 0; j < n; ++j) {
                    copy_tile(cb_a, j, SLOTS * j);
                }
            }
            if constexpr (DUAL) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t j = 0; j < n; ++j) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::add_rne_bf16_fused<true>, SLOTS * j,
                        static_cast<int>(VectorMode::RC))));
                }
            } else if constexpr (ROUND_MODE == 1) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t j = 0; j < n; ++j) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::add_rne_bf16_fused<false>, SLOTS * j,
                        static_cast<int>(VectorMode::RC))));
                }
            } else {
                add_binary_tile_init();
                for (uint32_t j = 0; j < n; ++j) {
                    add_binary_tile(SLOTS * j, SLOTS * j + 1, SLOTS * j);
                }
            }
        } else {
            add_tiles_init(cb_a, cb_b);
            for (uint32_t j = 0; j < n; ++j) {
                add_tiles(cb_a, cb_b, j, j, j);
            }
            if constexpr (ROUND_MODE == 1) {
                MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::bitwise_and, false>()));
                for (uint32_t j = 0; j < n; ++j) {
                    MATH((_llk_math_eltwise_unary_sfpu_params_<false>(
                        ckernel::sfpu::rne_bf16_in_place<false>, SLOTS * j,
                        static_cast<int>(VectorMode::RC))));
                }
            }
        }
        tile_regs_commit();

        tile_regs_wait();
        if constexpr (DUAL) {
            if (!flip) {
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(SLOTS * j, cb_out);
                }
                pack_reconfig_data_format(cb_out, cb_out16);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(SLOTS * j + 1, cb_out16);
                }
            } else {
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(SLOTS * j + 1, cb_out16);
                }
                pack_reconfig_data_format(cb_out16, cb_out);
                for (uint32_t j = 0; j < n; ++j) {
                    pack_tile(SLOTS * j, cb_out);
                }
            }
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                pack_tile(SLOTS * j, cb_out);
            }
        }
        tile_regs_release();

        cb_pop_front(cb_a, n);
        cb_pop_front(cb_b, n);
        cb_push_back(cb_out, n);
        if constexpr (DUAL) {
            cb_push_back(cb_out16, n);
        }
        flip = !flip;
    }
    if constexpr (MASKED) {
        cb_pop_front(cb_m, MT);
    }
}
