// 2-sender K-split writer: r_idx==0 -> k=0..11 (cb_w0), r_idx==7 -> k=12..23 (cb_w1)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KB_IN0 = get_compile_time_arg_val(1);
    constexpr uint32_t NB_IN0 = get_compile_time_arg_val(2);
    constexpr uint32_t NT_Q = get_compile_time_arg_val(3);
    constexpr uint32_t NT_G = get_compile_time_arg_val(4);
    constexpr uint32_t N_STRIDE = get_compile_time_arg_val(5);
    constexpr uint32_t W_BAND = get_compile_time_arg_val(6);
    constexpr uint32_t C_GRID = get_compile_time_arg_val(7);
    constexpr uint32_t NT_TOT = get_compile_time_arg_val(8);
    constexpr uint32_t OVLP_OUT = get_compile_time_arg_val(9);

    constexpr uint32_t phys_x[13] = {
        get_compile_time_arg_val(10+0),  get_compile_time_arg_val(10+1),  get_compile_time_arg_val(10+2),
        get_compile_time_arg_val(10+3),  get_compile_time_arg_val(10+4),  get_compile_time_arg_val(10+5),
        get_compile_time_arg_val(10+6),  get_compile_time_arg_val(10+7),  get_compile_time_arg_val(10+8),
        get_compile_time_arg_val(10+9),  get_compile_time_arg_val(10+10), get_compile_time_arg_val(10+11),
        get_compile_time_arg_val(10+12),
    };
    constexpr uint32_t phys_y[10] = {
        get_compile_time_arg_val(23+0), get_compile_time_arg_val(23+1), get_compile_time_arg_val(23+2),
        get_compile_time_arg_val(23+3), get_compile_time_arg_val(23+4), get_compile_time_arg_val(23+5),
        get_compile_time_arg_val(23+6), get_compile_time_arg_val(23+7), get_compile_time_arg_val(23+8),
        get_compile_time_arg_val(23+9),
    };

    constexpr auto wq_args = TensorAccessorArgs<33>();
    constexpr auto wg_args = TensorAccessorArgs<wq_args.next_compile_time_args_offset()>();
    constexpr auto oq_args = TensorAccessorArgs<wg_args.next_compile_time_args_offset()>();
    constexpr auto og_args = TensorAccessorArgs<oq_args.next_compile_time_args_offset()>();

    const uint32_t wq_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wg_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t oq_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t og_addr = get_common_arg_val<uint32_t>(3);

    const uint32_t mx = my_x[0], my = my_y[0];
    uint32_t lx = 0, ly = 0;
    for (uint32_t i = 0; i < W_BAND; ++i) { if (phys_x[i] == mx) { lx = i; break; } }
    for (uint32_t i = 0; i < 10; ++i)     { if (phys_y[i] == my) { ly = i; break; } }

    uint32_t r_idx, c_idx;
    if (ly < 8) { r_idx = ly; c_idx = lx; }
    else if (lx < 8) { r_idx = lx; c_idx = W_BAND + (ly - 8); }
    else { r_idx = (ly == 8) ? (lx - 8) : (5 + (lx - 8)); c_idx = 15; }

#ifndef QKVG_M_CHUNKS
#define QKVG_M_CHUNKS 1
#endif
#ifndef QKVG_M_BLK
#define QKVG_M_BLK QKVG_M_CHUNKS
#endif
#define QKVG_M_PANELS (QKVG_M_CHUNKS / QKVG_M_BLK)
    const uint32_t row0_base = r_idx * 2;
    const uint32_t n_start = c_idx * N_STRIDE;
    const uint32_t n_end = (n_start + N_STRIDE < NT_TOT) ? (n_start + N_STRIDE) : NT_TOT;
    const uint32_t n_sub = (n_end - n_start) / 2;

    const auto wq_acc = TensorAccessor(wq_args, wq_addr);
    const auto wg_acc = TensorAccessor(wg_args, wg_addr);
    const auto oq_acc = TensorAccessor(oq_args, oq_addr);
    const auto og_acc = TensorAccessor(og_args, og_addr);

    constexpr uint32_t cb_w0 = tt::CBIndex::c_1;
    constexpr uint32_t cb_w1 = tt::CBIndex::c_3;
    constexpr uint32_t cb_out = tt::CBIndex::c_4;
    const uint32_t tb_w = get_tile_size(cb_w0);
    const uint32_t tb_o = get_tile_size(cb_out);

    const bool is_s0 = (r_idx == 0);
    const bool is_s1 = (r_idx == 7);
    const bool split_mcast = (c_idx == 15);

    volatile tt_l1_ptr uint32_t* w0_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    volatile tt_l1_ptr uint32_t* w0_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    volatile tt_l1_ptr uint32_t* w1_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
    volatile tt_l1_ptr uint32_t* w1_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    const uint32_t w0_valid_addr = get_semaphore(3);
    const uint32_t w1_valid_addr = get_semaphore(6);

    uint64_t mc0a = 0, mc0b = 0, sr0 = 0;
    uint32_t n0a = 7, n0b = 0;
    uint64_t mc1a = 0, mc1b = 0, sr1 = 0;
    uint32_t n1a = 7, n1b = 0;

    if (is_s0) {
        *w0_valid = 1;
        if (c_idx < W_BAND) {
            mc0a = get_noc_multicast_addr(phys_x[c_idx], phys_y[1], phys_x[c_idx], phys_y[7], 0);
        } else if (c_idx < W_BAND + 2) {
            const uint32_t fy = phys_y[8 + (c_idx - W_BAND)];
            mc0a = get_noc_multicast_addr(phys_x[1], fy, phys_x[7], fy, 0);
        } else {
            mc0a = get_noc_multicast_addr(phys_x[9], phys_y[8], phys_x[12], phys_y[8], 0); n0a = 4;
            mc0b = get_noc_multicast_addr(phys_x[8], phys_y[9], phys_x[10], phys_y[9], 0); n0b = 3;
        }
    } else {
        if (c_idx < W_BAND) sr0 = get_noc_addr(phys_x[c_idx], phys_y[0], get_semaphore(2));
        else if (c_idx < W_BAND + 2) sr0 = get_noc_addr(phys_x[0], phys_y[8 + (c_idx - W_BAND)], get_semaphore(2));
        else sr0 = get_noc_addr(phys_x[8], phys_y[8], get_semaphore(2));
    }

    if (is_s1) {
        *w1_valid = 1;
        if (c_idx < W_BAND) {
            mc1a = get_noc_multicast_addr(phys_x[c_idx], phys_y[0], phys_x[c_idx], phys_y[6], 0);
        } else if (c_idx < W_BAND + 2) {
            const uint32_t fy = phys_y[8 + (c_idx - W_BAND)];
            mc1a = get_noc_multicast_addr(phys_x[0], fy, phys_x[6], fy, 0);
        } else {
            mc1a = get_noc_multicast_addr(phys_x[8], phys_y[8], phys_x[12], phys_y[8], 0); n1a = 5;
            mc1b = get_noc_multicast_addr(phys_x[8], phys_y[9], phys_x[9],  phys_y[9], 0); n1b = 2;
        }
    } else {
        if (c_idx < W_BAND) sr1 = get_noc_addr(phys_x[c_idx], phys_y[7], get_semaphore(5));
        else if (c_idx < W_BAND + 2) sr1 = get_noc_addr(phys_x[7], phys_y[8 + (c_idx - W_BAND)], get_semaphore(5));
        else sr1 = get_noc_addr(phys_x[10], phys_y[9], get_semaphore(5));
    }

    auto read_half = [&](uint32_t ptr, uint32_t k0, bool is_g, uint32_t w_stride, uint32_t w_col) {
        uint32_t p = ptr;
        uint32_t tile_id = k0 * w_stride + w_col;
        for (uint32_t k = 0; k < 12; ++k) {
            if (is_g) {
                noc_async_read_page(tile_id,     wg_acc, p);
                noc_async_read_page(tile_id + 1, wg_acc, p + tb_w);
            } else {
                noc_async_read_page(tile_id,     wq_acc, p);
                noc_async_read_page(tile_id + 1, wq_acc, p + tb_w);
            }
            p += 2 * tb_w;
            tile_id += w_stride;
        }
    };

    const uint32_t half_bytes = 24 * tb_w;
    for (uint32_t mp = 0; mp < QKVG_M_PANELS; ++mp) {
        const uint32_t mc_base = mp * QKVG_M_BLK;
        uint32_t out_ns = 0, out_ml = 0;
        auto drain_one = [&]() {
            const uint32_t ont0 = n_start + out_ns * 2;
            const bool ois_g = (ont0 >= NT_Q);
            const uint32_t os = ois_g ? NT_G : NT_Q;
            const uint32_t oc = ois_g ? (ont0 - NT_Q) : ont0;
            const uint32_t row0 = (mc_base + out_ml) * 16 + row0_base, row1 = row0 + 1;
            const uint32_t ro = get_read_ptr(cb_out);
            if (ois_g) {
                noc_async_write_page(row0 * os + oc,     og_acc, ro);
                noc_async_write_page(row0 * os + oc + 1, og_acc, ro + tb_o);
                noc_async_write_page(row1 * os + oc,     og_acc, ro + 2 * tb_o);
                noc_async_write_page(row1 * os + oc + 1, og_acc, ro + 3 * tb_o);
            } else {
                noc_async_write_page(row0 * os + oc,     oq_acc, ro);
                noc_async_write_page(row0 * os + oc + 1, oq_acc, ro + tb_o);
                noc_async_write_page(row1 * os + oc,     oq_acc, ro + 2 * tb_o);
                noc_async_write_page(row1 * os + oc + 1, oq_acc, ro + 3 * tb_o);
            }
            cb_pop_front(cb_out, 4);
            if (++out_ml == QKVG_M_BLK) {
                out_ml = 0;
                ++out_ns;
            }
        };

        for (uint32_t ns = 0; ns < n_sub; ++ns) {
            const uint32_t nt0 = n_start + ns * 2;
            const bool is_g = (nt0 >= NT_Q);
            const uint32_t w_stride = is_g ? NT_G : NT_Q;
            const uint32_t w_col = is_g ? (nt0 - NT_Q) : nt0;

            cb_reserve_back(cb_w0, 24);
            cb_reserve_back(cb_w1, 24);

            // Issue both DRAM reads (on s0 and s1) and receiver ready signals FIRST before waiting
            if (is_s0) {
                read_half(get_write_ptr(cb_w0), 0, is_g, w_stride, w_col);
            } else {
                noc_semaphore_set(w0_valid, 0);
                noc_semaphore_inc(sr0, 1);
            }
            if (is_s1) {
                read_half(get_write_ptr(cb_w1), 12, is_g, w_stride, w_col);
            } else {
                noc_semaphore_set(w1_valid, 0);
                noc_semaphore_inc(sr1, 1);
            }

            if (is_s0) {
                noc_async_read_barrier();
                const uint32_t ptr = get_write_ptr(cb_w0);
                noc_semaphore_wait(w0_ready, 7);
                noc_semaphore_set(w0_ready, 0);
                if (!split_mcast) {
                    noc_async_write_multicast(ptr, mc0a | ptr, half_bytes, 7, true);
                    noc_semaphore_set_multicast(w0_valid_addr, mc0a | w0_valid_addr, 7, false);
                } else {
                    noc_async_write_multicast(ptr, mc0a | ptr, half_bytes, n0a, true);
                    noc_semaphore_set_multicast(w0_valid_addr, mc0a | w0_valid_addr, n0a, false);
                    noc_async_write_multicast(ptr, mc0b | ptr, half_bytes, n0b, true);
                    noc_semaphore_set_multicast(w0_valid_addr, mc0b | w0_valid_addr, n0b, false);
                }
                cb_push_back(cb_w0, 24);
                noc_semaphore_wait(w1_valid, 1);
                cb_push_back(cb_w1, 24);
            } else if (is_s1) {
                noc_async_read_barrier();
                const uint32_t ptr = get_write_ptr(cb_w1);
                noc_semaphore_wait(w1_ready, 7);
                noc_semaphore_set(w1_ready, 0);
                if (!split_mcast) {
                    noc_async_write_multicast(ptr, mc1a | ptr, half_bytes, 7, true);
                    noc_semaphore_set_multicast(w1_valid_addr, mc1a | w1_valid_addr, 7, false);
                } else {
                    noc_async_write_multicast(ptr, mc1a | ptr, half_bytes, n1a, true);
                    noc_semaphore_set_multicast(w1_valid_addr, mc1a | w1_valid_addr, n1a, false);
                    noc_async_write_multicast(ptr, mc1b | ptr, half_bytes, n1b, true);
                    noc_semaphore_set_multicast(w1_valid_addr, mc1b | w1_valid_addr, n1b, false);
                }
                // Wait w0 first so cb_w0/cb_w1 push in compute order (w0 may already be valid)
                noc_semaphore_wait(w0_valid, 1);
                cb_push_back(cb_w0, 24);
                cb_push_back(cb_w1, 24);
            } else {
                noc_semaphore_wait(w0_valid, 1);
                cb_push_back(cb_w0, 24);
                noc_semaphore_wait(w1_valid, 1);
                cb_push_back(cb_w1, 24);
            }

            if constexpr (OVLP_OUT) {
                while (cb_pages_available_at_front(cb_out, 4)) drain_one();
            }
#if QKVG_M_BLK > 1
            if (ns > 0) {
                while (out_ns < ns) {
                    cb_wait_front(cb_out, 4);
                    drain_one();
                }
            }
#endif
        }

        while (out_ns < n_sub) {
            cb_wait_front(cb_out, 4);
            drain_one();
        }
    }
    noc_async_write_barrier();
    (void)KT; (void)KB_IN0; (void)NB_IN0; (void)C_GRID;
}
