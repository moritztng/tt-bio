// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Architecture 3 fused bmm_res -> L1 scatter -> in-place retile -> t2pk writer (NCRISC / NoC 1).
//
// Per batch b in [0, B):
//   1. Phase 1 scatter: drains CB_P1_OUT (ST tiles per row tile r of channel c) and scatters each
//      spatial tile x[b, c, r, j] directly over NoC into its owner core's CB_XBUF[slot, c].
//      After all local channels finish, increments coordinator's sem_gather[b & 1]. Coordinator
//      waits for NCORES and multicasts/unicasts sem_p1_done[b & 1] to all cores.
//   2. Phase 2 writer: drains CB_OUT (Mb * Nt_z tiles per assigned block) and writes back to z in
//      DRAM in place.
//
// Compile-time args:
//   0: B, 1: ST, 2: KT_C, 3: NT_Z, 4: MB, 5: NCORES, 6: GX, 7: GY,
//   8: sem_p1_even_id, 9: sem_p1_odd_id, 10: sem_gather_even_id, 11: sem_gather_odd_id
//
// Common runtime args: out_z_addr, x_buf_l1_base, noc_x0, noc_y0, noc_x1, noc_y1
// Per-core runtime args:
//   0: core_id, 1: first_ch, 2: count_ch, 3: num_owned_slots, 4: num_p2_blocks,
//   5..: num_p2_blocks tuples of (spatial_i, spatial_j, row0, slot)
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

void kernel_main() {
    using namespace bres_t2;

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t x_buf_base = get_common_arg_val<uint32_t>(1);
    const uint32_t coord_noc_x = get_common_arg_val<uint32_t>(2);
    const uint32_t coord_noc_y = get_common_arg_val<uint32_t>(3);
    const uint32_t mcast_x1 = get_common_arg_val<uint32_t>(4);
    const uint32_t mcast_y1 = get_common_arg_val<uint32_t>(5);

    const uint32_t core_id = get_arg_val<uint32_t>(0);
    const uint32_t first_ch = get_arg_val<uint32_t>(1);
    const uint32_t count_ch = get_arg_val<uint32_t>(2);
    const uint32_t num_p2_blocks = get_arg_val<uint32_t>(4);

    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t ST = get_compile_time_arg_val(1);
    constexpr uint32_t KT_C = get_compile_time_arg_val(2);
    constexpr uint32_t NT_Z = get_compile_time_arg_val(3);
    constexpr uint32_t MB = get_compile_time_arg_val(4);
    constexpr uint32_t NCORES = get_compile_time_arg_val(5);
    constexpr uint32_t sem_p1_even = get_compile_time_arg_val(8);
    constexpr uint32_t sem_p1_odd = get_compile_time_arg_val(9);
    constexpr uint32_t sem_g_even = get_compile_time_arg_val(10);
    constexpr uint32_t sem_g_odd = get_compile_time_arg_val(11);

    constexpr auto o_args = TensorAccessorArgs<12>();
    const auto so = TensorAccessor(o_args, out_addr);

    constexpr uint32_t CH_COUNT = KT_C * TILE;
    constexpr uint32_t SLOT_BYTES = CH_COUNT * BFP8_TILE_BYTES;
    constexpr uint32_t BLK = MB * NT_Z;
    constexpr uint32_t S = ST * TILE;

    const uint32_t to = get_tile_size(CB_OUT);
    const uint32_t tx = get_tile_size(CB_P1_OUT);

    const uint32_t p1_sem_addrs[2] = {get_semaphore(sem_p1_even), get_semaphore(sem_p1_odd)};
    volatile tt_l1_ptr uint32_t* g_sems[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_g_even)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_g_odd)),
    };
    const uint32_t g_sem_addrs[2] = {get_semaphore(sem_g_even), get_semaphore(sem_g_odd)};

    for (uint32_t b = 0; b < B; ++b) {
        // Phase 1: scatter x[b, c, r, j] straight to owner L1 CB_XBUF[slot, c].
        for (uint32_t ci = 0; ci < count_ch; ++ci) {
            const uint32_t c = first_ch + ci;
            for (uint32_t r = 0; r < ST; ++r) {
                cb_wait_front(CB_P1_OUT, ST);
                uint32_t rd = get_read_ptr(CB_P1_OUT);
                for (uint32_t j = 0; j < ST; ++j, rd += tx) {
                    uint32_t owner_core = 0, slot = 0;
                    x_owner(r, j, ST, NCORES, owner_core, slot);
                    const uint32_t owner_x = get_arg_val<uint32_t>(5 + num_p2_blocks * 4 + owner_core * 2 + 0);
                    const uint32_t owner_y = get_arg_val<uint32_t>(5 + num_p2_blocks * 4 + owner_core * 2 + 1);
                    const uint32_t dst = x_buf_base + slot * SLOT_BYTES + c * BFP8_TILE_BYTES;
                    noc_async_write(rd, get_noc_addr(owner_x, owner_y, dst), BFP8_TILE_BYTES);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_P1_OUT, ST);
            }
        }
        noc_async_write_barrier();

        // Two-stage barrier: gather on core 0, then multicast release to all NCORES.
        const uint32_t phase = b & 1;
        const uint64_t coord_sem = get_noc_addr(coord_noc_x, coord_noc_y, g_sem_addrs[phase]);
        noc_semaphore_inc(coord_sem, 1);
        if (core_id == 0) {
            noc_semaphore_wait(g_sems[phase], NCORES);
            noc_semaphore_set(g_sems[phase], 0);
            volatile tt_l1_ptr uint32_t* local_p1 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p1_sem_addrs[phase]);
            noc_semaphore_set(local_p1, NCORES);
            const uint64_t mcast_addr =
                get_noc_multicast_addr(coord_noc_x, coord_noc_y, mcast_x1, mcast_y1, p1_sem_addrs[phase]);
            noc_semaphore_set_multicast(p1_sem_addrs[phase], mcast_addr, NCORES);
            noc_async_write_barrier();
        }

        // Phase 2: write updated z blocks back to DRAM in place.
        for (uint32_t bi = 0; bi < num_p2_blocks; ++bi) {
            const uint32_t si = get_arg_val<uint32_t>(5 + bi * 4 + 0);
            const uint32_t sj = get_arg_val<uint32_t>(5 + bi * 4 + 1);
            const uint32_t row0 = get_arg_val<uint32_t>(5 + bi * 4 + 2);

            cb_wait_front(CB_OUT, BLK);
            uint32_t rd = get_read_ptr(CB_OUT);
            for (uint32_t m = 0; m < MB; ++m) {
                const uint32_t row = b * S + si * TILE + row0 + m;
                const uint32_t base_pg = (row * ST + sj) * NT_Z;
                for (uint32_t n = 0; n < NT_Z; ++n, rd += to) {
                    noc_async_write_page(base_pg + n, so, rd);
                }
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_OUT, BLK);
        }
        noc_async_write_barrier();
    }
}
