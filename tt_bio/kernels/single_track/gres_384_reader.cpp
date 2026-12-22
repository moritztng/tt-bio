// SPDX-License-Identifier: Apache-2.0
// RISCV_1 (NOC_1): Zero-RTA 8x12 (96-core) distributed o * sigmoid(g) + 1-hop ring all-gather + resid reader.
// Shape: o, g [1, 512, 512] (Mt=16, Kt=16), resid [1, 512, 384] (Mt=16, Nt=12).
// Each band has 2 rows x 16 K-tiles = 32 tiles across 12 cores:
//   c = 0..7 own 2 K-tiles (4 tiles: r0+r1); wait: simpler & uniform!
//   c = 0..7 own 2 K-tiles (k = 2*c, 2*c+1) of BOTH rows (4 tiles/core).
//   All 12 cores participate in the 1-hop ring all-gather into cb_a (32 tiles: r0[0..15], r1[16..31]).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);     // 16
    constexpr uint32_t NT = get_compile_time_arg_val(1);     // 12
    constexpr uint32_t W_BAND = get_compile_time_arg_val(2); // 11 or 12
    constexpr uint32_t phys_x[12] = {
        get_compile_time_arg_val(3+0),  get_compile_time_arg_val(3+1),  get_compile_time_arg_val(3+2),
        get_compile_time_arg_val(3+3),  get_compile_time_arg_val(3+4),  get_compile_time_arg_val(3+5),
        get_compile_time_arg_val(3+6),  get_compile_time_arg_val(3+7),  get_compile_time_arg_val(3+8),
        get_compile_time_arg_val(3+9),  get_compile_time_arg_val(3+10), get_compile_time_arg_val(3+11),
    };
    constexpr uint32_t phys_y[9] = {
        get_compile_time_arg_val(15+0), get_compile_time_arg_val(15+1), get_compile_time_arg_val(15+2),
        get_compile_time_arg_val(15+3), get_compile_time_arg_val(15+4), get_compile_time_arg_val(15+5),
        get_compile_time_arg_val(15+6), get_compile_time_arg_val(15+7), get_compile_time_arg_val(15+8),
    };
    constexpr auto o_args = TensorAccessorArgs<24>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
#ifdef HAS_RESID
    constexpr auto r_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
#endif

    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
#ifdef HAS_RESID
    const uint32_t r_addr = get_common_arg_val<uint32_t>(2);
#endif

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 9; ++i)      { if (phys_y[i] == my) { ly = i; break; } }

    const uint32_t r_idx = (ly < 8) ? ly : lx;
    const uint32_t c_idx = (ly < 8) ? lx : 11;
    const uint32_t row0 = r_idx * 2, row1 = row0 + 1;
    const uint32_t ry = phys_y[r_idx];
    const bool has_k = (c_idx < 8);

    // Left neighbor on 12-core horizontal ring (1 hop -x on NOC_1)
    const uint32_t left_c = (c_idx == 0) ? 11u : (c_idx - 1u);
    const uint32_t left_x = (left_c < W_BAND) ? phys_x[left_c] : phys_x[r_idx];
    const uint32_t left_y = (left_c < W_BAND) ? ry : phys_y[8];
    const uint64_t left_noc = get_noc_addr(left_x, left_y, 0);
    const uint64_t self_noc = get_noc_addr(mx, my, 0);

    constexpr uint32_t cb_a     = tt::CBIndex::c_0; // 32 tiles: r0[0..15], r1[16..31]
    constexpr uint32_t cb_o_in  = tt::CBIndex::c_2; // 4 tiles
    constexpr uint32_t cb_g_in  = tt::CBIndex::c_3; // 4 tiles
    constexpr uint32_t cb_a_loc = tt::CBIndex::c_4; // 4 tiles (r0k0, r0k1, r1k0, r1k1)
    constexpr uint32_t cb_resid = tt::CBIndex::c_5; // 2 tiles
    constexpr uint32_t cb_flags = tt::CBIndex::c_7; // 1 tile (8 flags at 16B stride)

    const uint32_t tb_a = get_tile_size(cb_a);
    const uint32_t pair_bytes = 2 * tb_a;
    const uint32_t flags_base = get_write_ptr(cb_flags);
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_base);
    volatile tt_l1_ptr uint32_t* const_one = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    const uint32_t const_one_addr = get_semaphore(4);
    *const_one = 1;

    // Reserve cb_a and zero 8 ring flags
    cb_reserve_back(cb_a, 2 * KT);
    const uint32_t a_base = get_write_ptr(cb_a);
    for (uint32_t i = 0; i < 8; ++i) flags[i * 4] = 0;

    // Issue o, g reads (c < 8) and resid read (all cores)
    if (has_k) {
        const auto o_acc = TensorAccessor(o_args, o_addr);
        const auto g_acc = TensorAccessor(g_args, g_addr);
        const uint32_t k0 = c_idx * 2;
        cb_reserve_back(cb_o_in, 4);
        cb_reserve_back(cb_g_in, 4);
        uint32_t po = get_write_ptr(cb_o_in);
        uint32_t pg = get_write_ptr(cb_g_in);
        const uint32_t tb_o = get_tile_size(cb_o_in);
        const uint32_t tb_g = get_tile_size(cb_g_in);
        noc_async_read_page(row0 * KT + k0,     o_acc, po);
        noc_async_read_page(row0 * KT + k0 + 1, o_acc, po + tb_o);
        noc_async_read_page(row1 * KT + k0,     o_acc, po + 2 * tb_o);
        noc_async_read_page(row1 * KT + k0 + 1, o_acc, po + 3 * tb_o);
        noc_async_read_page(row0 * KT + k0,     g_acc, pg);
        noc_async_read_page(row0 * KT + k0 + 1, g_acc, pg + tb_g);
        noc_async_read_page(row1 * KT + k0,     g_acc, pg + 2 * tb_g);
        noc_async_read_page(row1 * KT + k0 + 1, g_acc, pg + 3 * tb_g);
    }
#ifdef HAS_RESID
    const auto r_acc = TensorAccessor(r_args, r_addr);
    cb_reserve_back(cb_resid, 2);
    uint32_t pr = get_write_ptr(cb_resid);
    const uint32_t tb_r = get_tile_size(cb_resid);
    noc_async_read_page(row0 * NT + c_idx, r_acc, pr);
    noc_async_read_page(row1 * NT + c_idx, r_acc, pr + tb_r);
#endif
    noc_async_read_barrier();
    if (has_k) {
        cb_push_back(cb_o_in, 4);
        cb_push_back(cb_g_in, 4);
    }
#ifdef HAS_RESID
    cb_push_back(cb_resid, 2);
#endif

    // Sync barrier via semaphore 0/1? Not needed! Ring flags are zeroed by each core before it forwards,
    // wait: neighbor could write flags[slot] BEFORE we zeroed it! Use a 1-time local ring fence:
    // Actually each core sends its own slot only after receiving slot=c_idx; wait: c=0..7 could send
    // immediately before left_c zeroes flags! Use 1-round init barrier on r_idx row sender (c=0).
    volatile tt_l1_ptr uint32_t* b_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* b_go    = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    const uint32_t b_go_addr = get_semaphore(1);
    if (c_idx == 0) {
        noc_semaphore_wait(b_ready, 11);
        noc_semaphore_set(b_ready, 0);
        const uint64_t mc_go = get_noc_multicast_addr(phys_x[W_BAND - 1], ry, phys_x[1], ry, 0);
        noc_semaphore_set_multicast(const_one_addr, mc_go | b_go_addr, W_BAND - 1, false);
        if constexpr (W_BAND == 11) {
            const uint64_t ex_noc = get_noc_addr(phys_x[r_idx], phys_y[8], 0);
            noc_semaphore_set_remote(const_one_addr, ex_noc | b_go_addr);
        }
    } else {
        const uint64_t c0_rdy = get_noc_addr(phys_x[0], ry, get_semaphore(0));
        noc_semaphore_set(b_go, 0);
        noc_semaphore_inc(c0_rdy, 1);
        noc_semaphore_wait(b_go, 1);
    }

    // Now safe to inject & forward on the 12-core ring!
    // Each slot s in 0..7 writes r0 pair to a_base + s*2*tb_a and r1 pair to a_base + (16 + s*2)*tb_a.
    auto fwd_slot = [&](uint32_t s, uint32_t src_r0, uint32_t src_r1) {
        const uint32_t off0 = s * pair_bytes;
        const uint32_t off1 = (KT + s * 2) * tb_a;
        noc_async_write(src_r0, left_noc | (a_base + off0), pair_bytes);
        noc_async_write(src_r1, left_noc | (a_base + off1), pair_bytes);
        noc_semaphore_set_remote(const_one_addr, left_noc | (flags_base + s * 16));
    };

    if (has_k) {
        cb_wait_front(cb_a_loc, 4);
        const uint32_t loc = get_read_ptr(cb_a_loc);
        const uint32_t off0 = c_idx * pair_bytes;
        const uint32_t off1 = (KT + c_idx * 2) * tb_a;
        noc_async_read(self_noc | loc, a_base + off0, pair_bytes);
        noc_async_read(self_noc | (loc + pair_bytes), a_base + off1, pair_bytes);
        fwd_slot(c_idx, loc, loc + pair_bytes);
        noc_async_read_barrier();
        flags[c_idx * 4] = 1;
        cb_pop_front(cb_a_loc, 4);
    }

    // Forward all other 7 (or 8) slots around the 12-core ring
    uint32_t seen = has_k ? 1u : 0u;
    uint32_t slot = c_idx;
    for (uint32_t step = 1; step <= 11 && seen < 8; ++step) {
        slot = (slot == 11) ? 0 : (slot + 1);
        if (slot < 8) {
            while (flags[slot * 4] == 0) {}
            ++seen;
            // Only forward if the left neighbor still needs this slot (distance from owner < 11)
            const uint32_t dist = (slot >= left_c) ? (slot - left_c) : (slot + 12 - left_c);
            if (dist != 0) {
                const uint32_t off0 = slot * pair_bytes;
                const uint32_t off1 = (KT + slot * 2) * tb_a;
                fwd_slot(slot, a_base + off0, a_base + off1);
            }
        }
    }
    noc_async_write_barrier();
    cb_push_back(cb_a, 2 * KT);
}
