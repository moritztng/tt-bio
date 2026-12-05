// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Exact IEEE fp32 sum-of-squares writer (sq_norm_fused).
// Reduces each partial fp32 tile (1024 non-negative elements) via 2-level fp32->fp64 summation.
// - When peers == 1: writes each group's scalar directly to DRAM output page (first_out_page + g).
// - When peers > 1: helper cores write their 4-byte fp32 partial into leader core's L1 scratch
//   buffer and increment leader's semaphore; leader gathers all `peers` partials in fp64, resets
//   its semaphore to 0 (safe for MeshTrace replays), and writes the final [1, 1, 1] tile to DRAM.
#include "api/dataflow/dataflow_api.h"

namespace {
inline float bits_to_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } c;
    c.u = u;
    return c.f;
}

inline uint32_t f32_to_bits(float f) {
    union {
        uint32_t u;
        float f;
    } c;
    c.f = f;
    return c.u;
}

inline double sum_tile_exact(uint32_t l1_addr) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr);
    double total = 0.0;
    // Compute folded each 16x16 face's 4 row-bands into its first 64 floats (1024 -> 256).
    for (uint32_t f = 0; f < 4; ++f) {
        float acc = 0.0f;
        const uint32_t base = f * 256;
        for (uint32_t k = 0; k < 64; ++k) {
            acc += bits_to_f32(p[base + k]);
        }
        total += static_cast<double>(acc);
    }
    return total;
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t cb_scratch = 17;  // 1 tile (4096 B), identical L1 base across all cores
    constexpr uint32_t cb_tile = 18;     // 1 tile (4096 B) for formatted [1, 1, 1] DRAM write

    constexpr uint32_t SEM_ID = get_compile_time_arg_val(0);
    constexpr auto d_args = TensorAccessorArgs<1>();
    const auto sd = TensorAccessor(d_args, get_common_arg_val<uint32_t>(0));

    // Per-core args:
    //   0: n_groups
    //   1: first_out_page
    //   2: peers          (1 = direct write, >1 = gather onto leader)
    //   3: peer_idx       (0 = leader, 1..peers-1 = helper)
    //   4: leader_noc_x
    //   5: leader_noc_y
    const uint32_t n_groups = get_arg_val<uint32_t>(0);
    const uint32_t first_out_page = get_arg_val<uint32_t>(1);
    const uint32_t peers = get_arg_val<uint32_t>(2);
    const uint32_t peer_idx = get_arg_val<uint32_t>(3);
    const uint32_t leader_noc_x = get_arg_val<uint32_t>(4);
    const uint32_t leader_noc_y = get_arg_val<uint32_t>(5);

    const uint32_t tile_bytes = get_tile_size(cb_out);
    const uint32_t scratch_base = get_write_ptr(cb_scratch);
    const uint32_t out_tile_addr = get_write_ptr(cb_tile);
    const uint32_t sem_addr = get_semaphore(SEM_ID);

    if (peers == 1 || peer_idx == 0) {
        volatile tt_l1_ptr uint32_t* dst =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_tile_addr);
        for (uint32_t i = 0; i < 1024; ++i) {
            dst[i] = 0;
        }
    }

    for (uint32_t g = 0; g < n_groups; ++g) {
        cb_wait_front(cb_out, 1);
        invalidate_l1_cache();
        const double my_sum = sum_tile_exact(get_read_ptr(cb_out));
        cb_pop_front(cb_out, 1);

        if (peers == 1) {
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_tile_addr);
            dst[0] = f32_to_bits(static_cast<float>(my_sum));
            noc_async_write(out_tile_addr, sd.get_noc_addr(first_out_page + g), tile_bytes);
            noc_async_write_barrier();
        } else if (peer_idx != 0) {
            // Helper core: write 16-byte aligned slot (word 0 = fp32 partial) into leader's L1.
            volatile tt_l1_ptr uint32_t* sc =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base);
            sc[0] = f32_to_bits(static_cast<float>(my_sum));
            const uint64_t dst_noc = get_noc_addr(leader_noc_x, leader_noc_y, scratch_base + peer_idx * 16);
            noc_async_write(scratch_base, dst_noc, 16);
            noc_async_write_barrier();
            const uint64_t sem_noc = get_noc_addr(leader_noc_x, leader_noc_y, sem_addr);
            noc_semaphore_inc(sem_noc, 1);
            noc_async_atomic_barrier();
        } else {
            // Leader core: wait for all (peers - 1) helpers, accumulate in fp64, reset semaphore.
            volatile tt_l1_ptr uint32_t* sem_ptr =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
            noc_semaphore_wait(sem_ptr, peers - 1);
            noc_semaphore_set(sem_ptr, 0);
            invalidate_l1_cache();

            volatile tt_l1_ptr uint32_t* sc =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_base);
            double total = my_sum;
            for (uint32_t p = 1; p < peers; ++p) {
                total += static_cast<double>(bits_to_f32(sc[p * 4]));
            }
            volatile tt_l1_ptr uint32_t* dst =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_tile_addr);
            dst[0] = f32_to_bits(static_cast<float>(total));
            noc_async_write(out_tile_addr, sd.get_noc_addr(first_out_page + g), tile_bytes);
            noc_async_write_barrier();
        }
    }
}
