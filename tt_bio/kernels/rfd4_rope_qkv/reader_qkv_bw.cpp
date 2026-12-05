// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fused QKV Head-Merge (+ optional inverse NeoX RoPE + optional QK-RMSNorm backward) reader (v2).
// Optimizations:
//   - Bank-staggered DRAM reads for gamma, dQ_h/dK_h/dV_h, and Q/K (breaks 32-way bank storm)
//   - Hides 1-tile bf16 scaler fill behind initial gamma+g+x DRAM reads
//   - Zero broadcast_col0_fp32 stalls (systolic matmul_tiles fills all 32 cols in compute)
//   - In-kernel L1 reduce-scatter for dq_gamma / dk_gamma (eliminates 6.3 MB DRAM parts + 2nd dispatch)
#include "api/dataflow/dataflow_api.h"

static inline void fill_tile_bf16(uint32_t cb, uint32_t packed_pair) {
    cb_reserve_back(cb, 1);
    auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb));
    for (uint32_t i = 0; i < 512; ++i) {
        p[i] = packed_pair;
    }
    cb_push_back(cb, 1);
}

void kernel_main() {
    const uint32_t role = get_arg_val<uint32_t>(0);        // 0=Q, 1=K, 2=V
    const uint32_t first_row = get_arg_val<uint32_t>(1);
    const uint32_t num_rows = get_arg_val<uint32_t>(2);
    const uint32_t local_core = get_arg_val<uint32_t>(3);
    const uint32_t group_size = get_arg_val<uint32_t>(4);
    if (num_rows == 0) {
        return;
    }

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t LT = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t VC = get_compile_time_arg_val(3);
    constexpr uint32_t DO_RMS = get_compile_time_arg_val(4);
    constexpr uint32_t DO_ROPE = get_compile_time_arg_val(5);
    constexpr uint32_t SCALER = get_compile_time_arg_val(6);
    constexpr uint32_t DO_W = get_compile_time_arg_val(7);
    constexpr uint32_t DG_BLK = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_READY_ID = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_FREE_ID = get_compile_time_arg_val(10);
    constexpr uint32_t H = Kt / DT;
    constexpr uint32_t LTDT = LT * DT;

    constexpr uint32_t cb_x = 0, cb_g = 1, cb_gamma = 2, cb_scaler = 3,
                       cb_cos = 5, cb_sin = 6,
                       cb_acc_gn = 17, cb_dg_in = 18, cb_v = 21;

    constexpr auto dqh_args = TensorAccessorArgs<11>();
    constexpr auto dkh_args = TensorAccessorArgs<dqh_args.next_compile_time_args_offset()>();
    constexpr auto dvh_args = TensorAccessorArgs<dkh_args.next_compile_time_args_offset()>();
    constexpr auto q_args = TensorAccessorArgs<dvh_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    constexpr auto cos_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();

    const auto sdqh = TensorAccessor(dqh_args, get_common_arg_val<uint32_t>(0));
    const auto sdkh = TensorAccessor(dkh_args, get_common_arg_val<uint32_t>(1));
    const auto sdvh = TensorAccessor(dvh_args, get_common_arg_val<uint32_t>(2));

    const bool passthrough = (role == 2) || (DO_RMS == 0 && DO_ROPE == 0);
    const uint32_t vc_shift = local_core % VC;
    const uint32_t kt_shift = (local_core * 3) % Kt;

    if (passthrough) {
        const uint32_t tv = get_tile_size(cb_v);
        uint32_t b = first_row / LT;
        uint32_t lt = first_row - b * LT;
        for (uint32_t i = 0; i < num_rows; ++i) {
            const uint32_t base = (b * H * LT + lt) * DT;
            for (uint32_t c0 = 0; c0 < Kt; c0 += VC) {
                cb_reserve_back(cb_v, VC);
                const uint32_t wbase = get_write_ptr(cb_v);
                if (role == 0) {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        const uint32_t c = c0 + k;
                        const uint32_t h = c / DT;
                        noc_async_read_page(base + h * LTDT + (c - h * DT), sdqh, wbase + k * tv);
                    }
                } else if (role == 1) {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        const uint32_t c = c0 + k;
                        const uint32_t h = c / DT;
                        noc_async_read_page(base + h * LTDT + (c - h * DT), sdkh, wbase + k * tv);
                    }
                } else {
                    for (uint32_t j = 0; j < VC; ++j) {
                        uint32_t k = j + vc_shift;
                        if (k >= VC) k -= VC;
                        const uint32_t c = c0 + k;
                        const uint32_t h = c / DT;
                        noc_async_read_page(base + h * LTDT + (c - h * DT), sdvh, wbase + k * tv);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_v, VC);
            }
            if (++lt == LT) {
                lt = 0;
                ++b;
            }
        }
        return;
    }

    // Record shared base L1 address of cb_acc_gn before any pushes/pops.
    const uint32_t acc_base = (DO_RMS && DO_W) ? get_read_ptr(cb_acc_gn) : 0;

    // Issue gamma DRAM reads first; overlap first row's g+x DRAM reads + scaler fill behind them.
    if constexpr (DO_RMS) {
        const uint32_t tg = get_tile_size(cb_gamma);
        cb_reserve_back(cb_gamma, Kt);
        const uint32_t wg_base = get_write_ptr(cb_gamma);
        if (role == 0) {
            const auto sgq = TensorAccessor(gq_args, get_common_arg_val<uint32_t>(5));
            for (uint32_t j = 0; j < Kt; ++j) {
                uint32_t c = j + kt_shift;
                if (c >= Kt) c -= Kt;
                noc_async_read_page(c, sgq, wg_base + c * tg);
            }
        } else {
            const auto sgk = TensorAccessor(gk_args, get_common_arg_val<uint32_t>(6));
            for (uint32_t j = 0; j < Kt; ++j) {
                uint32_t c = j + kt_shift;
                if (c >= Kt) c -= Kt;
                noc_async_read_page(c, sgk, wg_base + c * tg);
            }
        }
    }

    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(3));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(4));
    const auto scos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(7));
    const auto ssin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(8));
    const uint32_t tg_in = get_tile_size(cb_g);
    const uint32_t tx = DO_RMS ? get_tile_size(cb_x) : 0;
    const uint32_t h_shift = local_core % H;

    uint32_t b = first_row / LT;
    uint32_t lt = first_row - b * LT;
    for (uint32_t i = 0; i < num_rows; ++i) {
        const uint32_t r = first_row + i;
        const uint32_t base = (b * H * LT + lt) * DT;

        cb_reserve_back(cb_g, Kt);
        const uint32_t wg_base = get_write_ptr(cb_g);
        if (role == 0) {
            for (uint32_t hj = 0; hj < H; ++hj) {
                uint32_t h = hj + h_shift;
                if (h >= H) h -= H;
                const uint32_t hp = base + h * LTDT;
                uint32_t wg = wg_base + h * DT * tg_in;
                for (uint32_t s = 0; s < DT; ++s, wg += tg_in) {
                    noc_async_read_page(hp + s, sdqh, wg);
                }
            }
        } else {
            for (uint32_t hj = 0; hj < H; ++hj) {
                uint32_t h = hj + h_shift;
                if (h >= H) h -= H;
                const uint32_t hp = base + h * LTDT;
                uint32_t wg = wg_base + h * DT * tg_in;
                for (uint32_t s = 0; s < DT; ++s, wg += tg_in) {
                    noc_async_read_page(hp + s, sdkh, wg);
                }
            }
        }
        if constexpr (DO_ROPE) {
            cb_reserve_back(cb_cos, 1);
            cb_reserve_back(cb_sin, 1);
            noc_async_read_page(lt * 2, scos, get_write_ptr(cb_cos));
            noc_async_read_page(lt * 2, ssin, get_write_ptr(cb_sin));
        }
        if constexpr (DO_RMS) {
            cb_reserve_back(cb_x, Kt);
            const uint32_t wx_base = get_write_ptr(cb_x);
            const uint32_t rb = r * Kt;
            if (role == 0) {
                for (uint32_t j = 0; j < Kt; ++j) {
                    uint32_t c = j + kt_shift;
                    if (c >= Kt) c -= Kt;
                    noc_async_read_page(rb + c, sq, wx_base + c * tx);
                }
            } else {
                for (uint32_t j = 0; j < Kt; ++j) {
                    uint32_t c = j + kt_shift;
                    if (c >= Kt) c -= Kt;
                    noc_async_read_page(rb + c, sk, wx_base + c * tx);
                }
            }
            if (i == 0) {
                fill_tile_bf16(cb_scaler, SCALER);
            }
        }
        noc_async_read_barrier();
        if constexpr (DO_RMS) {
            if (i == 0) {
                cb_push_back(cb_gamma, Kt);
            }
        }
        cb_push_back(cb_g, Kt);
        if constexpr (DO_ROPE) {
            cb_push_back(cb_cos, 1);
            cb_push_back(cb_sin, 1);
        }
        if constexpr (DO_RMS) {
            cb_push_back(cb_x, Kt);
        }
        if (++lt == LT) {
            lt = 0;
            ++b;
        }
    }

    // In-kernel L1 reduce-scatter for dq_gamma / dk_gamma:
    // Reducer cores (local_core < Kt) pull tile c from every peer's cb_acc_gn over L1 NOC.
    if constexpr (DO_RMS && DO_W) {
        if (local_core < Kt) {
            volatile tt_l1_ptr uint32_t* sem_ready_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_READY_ID));
            const uint32_t sem_free_addr = get_semaphore(SEM_FREE_ID);
            noc_semaphore_wait(sem_ready_ptr, group_size);

            constexpr uint32_t FP32_TILE_BYTES = 4096;
            const uint32_t p_shift = local_core % group_size;
            for (uint32_t c = local_core; c < Kt; c += group_size) {
                for (uint32_t p0 = 0; p0 < group_size; p0 += DG_BLK) {
                    const uint32_t n = (group_size - p0 < DG_BLK) ? (group_size - p0) : DG_BLK;
                    cb_reserve_back(cb_dg_in, n);
                    uint32_t dst_addr = get_write_ptr(cb_dg_in);
                    for (uint32_t j = 0; j < n; ++j, dst_addr += FP32_TILE_BYTES) {
                        uint32_t p = p0 + j + p_shift;
                        if (p >= group_size) p -= group_size;
                        const uint32_t pw = get_arg_val<uint32_t>(5 + p);
                        const uint32_t px = pw >> 17;
                        const uint32_t py = (pw >> 1) & 0xFFFF;
                        const uint32_t half = pw & 1;
                        const uint32_t src_off = (half * Kt + c) * FP32_TILE_BYTES;
                        noc_async_read(get_noc_addr(px, py, acc_base + src_off), dst_addr, FP32_TILE_BYTES);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_dg_in, n);
                }
            }

            // Signal all peers in our group that we are done reading their cb_acc_gn.
            for (uint32_t p = 0; p < group_size; ++p) {
                const uint32_t pw = get_arg_val<uint32_t>(5 + p);
                const uint32_t px = pw >> 17;
                const uint32_t py = (pw >> 1) & 0xFFFF;
                noc_semaphore_inc(get_noc_addr(px, py, sem_free_addr), 1);
            }
            noc_async_atomic_barrier();
        }
    }
}
