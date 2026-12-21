// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// bmm_res a-resident writer (tt_bio/bmm_res.py, res_a=True): on NCRISC/NOC 1, loads a[c] once per channel from L1
// into cb_a (or cb_a_raw when TA), then drains RH x 1 output subblocks from cb_out to L1/DRAM.
// Column order matches reader_ra (core_idx % nb_eff); k/r rotation spreads 120 cores across all 120 L1 banks.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t a_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t tail_c = get_arg_val<uint32_t>(2);
    const uint32_t tail_n0 = get_arg_val<uint32_t>(3);
    const uint32_t tail_nb = get_arg_val<uint32_t>(4);
    const uint32_t tail_r0 = get_arg_val<uint32_t>(5);
    const uint32_t tail_rc = get_arg_val<uint32_t>(6);
    const uint32_t core_idx = get_arg_val<uint32_t>(7);
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t KT = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr bool TA = get_compile_time_arg_val(3);
    constexpr uint32_t RH = get_compile_time_arg_val(4);
    constexpr uint32_t A_CHUNK_ROWS = get_compile_time_arg_val(5);
    constexpr uint32_t AG_RAW = get_compile_time_arg_val(6);
    constexpr uint32_t A_PACE = get_compile_time_arg_val(7);
    constexpr uint32_t cb_a = TA ? 2 : 0, cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<8>();
    constexpr auto a_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const auto so = TensorAccessor(o_args, out_addr);
    const auto sa = TensorAccessor(a_args, a_addr);
    const uint32_t to = get_tile_size(cb_out);
#if defined(BRES_W_TRID) && !defined(BRES_NO_WRITE)
    const uint32_t cb_rd_ring0 = get_read_ptr(cb_out);
#endif
    const uint32_t ta = get_tile_size(cb_a);
    constexpr uint32_t CH = MT * NT;

    auto run_unit = [&](uint32_t c, uint32_t n0, uint32_t nb_eff, uint32_t r0, uint32_t rc) {
#ifdef BRES_L1_ROT
        const uint32_t r_rot = (core_idx & 7) % rc;
        const uint32_t k_rot = (!TA) ? ((core_idx & 7) % KT) : 0;
#else
        const uint32_t r_rot = 0, k_rot = 0;
#endif
        auto row_at = [&](uint32_t ri) -> uint32_t {
            const uint32_t off = ri + r_rot < rc ? ri + r_rot : ri + r_rot - rc;
            return r0 + off;
        };
        const uint32_t a_ch = c * MT * KT;
        if constexpr (!TA) {
            const uint32_t chunk_r = (A_CHUNK_ROWS == 0 || A_CHUNK_ROWS > rc) ? rc : A_CHUNK_ROWS;
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += chunk_r) {
                const uint32_t cr = (rc - ri0 < chunk_r) ? (rc - ri0) : chunk_r;
                cb_reserve_back(cb_a, cr * KT);
                const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
                uint32_t issued = 0;
                for (uint32_t dr = 0; dr < cr; ++dr) {
                    const uint32_t r = row_at(ri0 + dr);
                    for (uint32_t ki = 0; ki < KT; ++ki) {
                        const uint32_t k = ki + k_rot < KT ? ki + k_rot : ki + k_rot - KT;
                        noc_async_read_page(a_ch + r * KT + k, sa, w0 + (dr * KT + k) * ta);
                        if constexpr (A_PACE > 0) {
                            if (++issued == A_PACE) {
                                noc_async_read_barrier();
                                issued = 0;
                            }
                        }
                    }
                }
                if constexpr (A_PACE == 0) {
                    noc_async_read_barrier();
                } else if (issued > 0) {
                    noc_async_read_barrier();
                }
#else
                noc_async_read_barrier();
#endif
                cb_push_back(cb_a, cr * KT);
            }
        } else {
            for (uint32_t ri = 0; ri < rc; ++ri) {
                const uint32_t r = row_at(ri);
                for (uint32_t k0 = 0; k0 < KT; k0 += AG_RAW) {
                    cb_reserve_back(cb_a, AG_RAW);
                    const uint32_t w0 = get_write_ptr(cb_a);
#ifndef BRES_NO_A
                    uint32_t issued = 0;
                    for (uint32_t dk = 0; dk < AG_RAW; ++dk) {
                        noc_async_read_page(a_ch + (k0 + dk) * MT + r, sa, w0 + dk * ta);
                        if constexpr (A_PACE > 0 && A_PACE < AG_RAW) {
                            if (++issued == A_PACE) {
                                noc_async_read_barrier();
                                issued = 0;
                            }
                        }
                    }
                    if constexpr (A_PACE == 0 || A_PACE >= AG_RAW) {
                        noc_async_read_barrier();
                    } else if (issued > 0) {
                        noc_async_read_barrier();
                    }
#else
                    noc_async_read_barrier();
#endif
                    cb_push_back(cb_a, AG_RAW);
                }
            }
        }

        const uint32_t n_rot = core_idx % nb_eff;
        const uint32_t row0 = c * MT;
#ifdef BRES_ROT
        const uint32_t rot = c % CH;
#endif
#if defined(BRES_W_TRID) && !defined(BRES_NO_WRITE)
        bool prev_pending = false;
        uint32_t prev_tr = 0;
        uint32_t cur_tr = 1;
        uint32_t cur_rd = get_read_ptr(cb_out);
        const uint32_t cb_ring_end = cb_rd_ring0 + BRES_W_TRID_OD * RH * to;
#endif
        for (uint32_t ni = 0; ni < nb_eff; ++ni) {
            const uint32_t lo = ni + n_rot < nb_eff ? ni + n_rot : ni + n_rot - nb_eff;
            const uint32_t n = n0 + lo;
            for (uint32_t ri0 = 0; ri0 < rc; ri0 += RH) {
#if defined(BRES_W_TRID) && !defined(BRES_NO_WRITE)
                cb_wait_front(cb_out, prev_pending ? 2 * RH : RH);
                const uint32_t rd0 = cur_rd;
                cur_rd += RH * to;
                if (cur_rd >= cb_ring_end) cur_rd = cb_rd_ring0;
                if (prev_pending) {
                    noc_async_write_flushed_with_trid(prev_tr);
                    cb_pop_front(cb_out, RH);
                }
                noc_async_write_set_trid(cur_tr);
                for (uint32_t dr = 0; dr < RH; ++dr) {
                    const uint32_t r = row_at(ri0 + dr);
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd0 + dr * to);
#else
                    noc_async_write_page((row0 + r) * NT + n, so, rd0 + dr * to);
#endif
                }
                prev_tr = cur_tr;
                cur_tr = (cur_tr == 1) ? 2 : 1;
                prev_pending = true;
#else
                cb_wait_front(cb_out, RH);
                const uint32_t rd0 = get_read_ptr(cb_out);
#ifndef BRES_NO_WRITE
                for (uint32_t dr = 0; dr < RH; ++dr) {
                    const uint32_t r = row_at(ri0 + dr);
#ifdef BRES_ROT
                    const uint32_t q = r * NT + n + rot;
                    noc_async_write_page(row0 * NT + (q < CH ? q : q - CH), so, rd0 + dr * to);
#else
                    noc_async_write_page((row0 + r) * NT + n, so, rd0 + dr * to);
#endif
                }
                noc_async_writes_flushed();
#endif
                cb_pop_front(cb_out, RH);
#endif
            }
        }
#if defined(BRES_W_TRID) && !defined(BRES_NO_WRITE)
        if (prev_pending) {
            noc_async_write_flushed_with_trid(prev_tr);
            cb_pop_front(cb_out, RH);
        }
        noc_async_write_set_trid(0);
#endif
    };

#ifdef BRES_A_BAND
    constexpr uint32_t MB = BRES_A_BAND;
    for (uint32_t c = first; c < first + count; ++c) {
        for (uint32_t r_off = 0; r_off < MT; r_off += MB) {
            const uint32_t mb_eff = (MT - r_off < MB) ? (MT - r_off) : MB;
            run_unit(c, 0, NT, r_off, mb_eff);
        }
    }
    if (tail_rc > 0) {
        for (uint32_t r_off = 0; r_off < tail_rc; r_off += MB) {
            const uint32_t mb_eff = (tail_rc - r_off < MB) ? (tail_rc - r_off) : MB;
            run_unit(tail_c, tail_n0, tail_nb, tail_r0 + r_off, mb_eff);
        }
    }
#else
    for (uint32_t c = first; c < first + count; ++c) {
        run_unit(c, 0, NT, 0, MT);
    }
    if (tail_rc > 0) {
        run_unit(tail_c, tail_n0, tail_nb, tail_r0, tail_rc);
    }
#endif
    noc_async_write_barrier();
}
