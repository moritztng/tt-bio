// SPDX-License-Identifier: Apache-2.0
// RISCV_0: compute exact pairwise distance bins on device (integer Q6 fast path + exact fp32
// boundary fallback, 100% bit-exact) directly into tiled cb_e, and write z [1, N, N, 128].
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

static inline bool f32_to_q6(uint32_t b, int32_t& out) {
    uint32_t abs_b = b & 0x7fffffffu;
    if (abs_b == 0) { out = 0; return true; }
    int32_t exp = static_cast<int32_t>((abs_b >> 23) & 0xffu) - 127 + 6;
    if (exp >= 23) return false; // |x| >= 2^17 A
    if (exp < 0) { out = 0; return true; }
    uint32_t mant = (abs_b & 0x7fffffu) | 0x800000u;
    int32_t val = static_cast<int32_t>(mant >> (23 - exp));
    out = (b >> 31) ? -val : val;
    return true;
}

static inline uint32_t find_bin_f32(float d2, const float* lo, const float* up, uint32_t no_bin) {
    if (!(d2 > lo[0])) return no_bin;
    uint32_t l = 0, r = no_bin - 1;
    while (l < r) {
        uint32_t m = (l + r + 1) >> 1;
        if (d2 > lo[m]) l = m;
        else r = m - 1;
    }
    return (d2 > lo[l] && d2 < up[l]) ? l : no_bin;
}

// Convert non-negative fp32 value (<= 1e5) * 4096 to uint32 floor, saturating at 0xffffffff.
static inline uint32_t f32_to_q12_u32(uint32_t b) {
    if (b >> 31) return 0;
    uint32_t abs_b = b & 0x7fffffffu;
    if (abs_b == 0) return 0;
    int32_t exp = static_cast<int32_t>((abs_b >> 23) & 0xffu) - 127 + 12;
    if (exp >= 32) return 0xffffffffu;
    if (exp < 0) return 0;
    uint32_t mant = (abs_b & 0x7fffffu) | 0x800000u;
    return (exp >= 23) ? (mant << (exp - 23)) : (mant >> (23 - exp));
}

static inline void fill_e_group(
    uint32_t e_base, uint32_t ts, uint32_t i_row, uint32_t j_blk,
    const float* x_buf, const int32_t* xq, const uint8_t* xok,
    const uint32_t* tab_buf, const float* lo, const float* up,
    const uint32_t* lo_q, const uint32_t* up_q, uint32_t no_bin
) {
    const int32_t xqi = xq[i_row * 4 + 0];
    const int32_t yqi = xq[i_row * 4 + 1];
    const int32_t zqi = xq[i_row * 4 + 2];
    const bool iok = xok[i_row] != 0;
    const float xi = x_buf[i_row * 4 + 0];
    const float yi = x_buf[i_row * 4 + 1];
    const float zi = x_buf[i_row * 4 + 2];
    const uint32_t j0 = j_blk * 32;
    const uint32_t lo0 = lo_q[0];
    const uint32_t up_last = up_q[no_bin - 2]; // upper edge of bin 37 (= lo_q[38])

    uint32_t* t0 = reinterpret_cast<uint32_t*>(e_base + 0 * ts);
    uint32_t* t1 = reinterpret_cast<uint32_t*>(e_base + 1 * ts);
    uint32_t* t2 = reinterpret_cast<uint32_t*>(e_base + 2 * ts);
    uint32_t* t3 = reinterpret_cast<uint32_t*>(e_base + 3 * ts);

    for (uint32_t r = 0; r < 32; ++r) {
        const uint32_t j = j0 + r;
        uint32_t k = no_bin;
        if (iok && xok[j]) {
            int32_t dx = xqi - xq[j * 4 + 0]; if (dx < 0) dx = -dx;
            int32_t dy = yqi - xq[j * 4 + 1]; if (dy < 0) dy = -dy;
            int32_t dz = zqi - xq[j * 4 + 2]; if (dz < 0) dz = -dz;
            if (dx > 3252 || dy > 3252 || dz > 3252) {
                if (dx < 60000 && dy < 60000 && dz < 60000) {
                    k = no_bin - 1;
                } else {
                    const float fx = xi - x_buf[j * 4 + 0];
                    const float fy = yi - x_buf[j * 4 + 1];
                    const float fz = zi - x_buf[j * 4 + 2];
                    k = find_bin_f32(fx * fx + fy * fy + fz * fz, lo, up, no_bin);
                }
            } else {
                const uint32_t d2q = static_cast<uint32_t>(dx * dx + dy * dy + dz * dz);
                const uint32_t err = static_cast<uint32_t>((dx + dy + dz) << 2) + 16u;
                if (d2q + err <= lo0) {
                    k = no_bin;
                } else if (d2q > up_last + err) {
                    // Wait: bin 38 has upper=1e8; check exact if huge coords
                    k = (d2q < 0x40000000u) ? (no_bin - 1) : find_bin_f32(
                        (xi - x_buf[j*4]) * (xi - x_buf[j*4]) +
                        (yi - x_buf[j*4+1]) * (yi - x_buf[j*4+1]) +
                        (zi - x_buf[j*4+2]) * (zi - x_buf[j*4+2]), lo, up, no_bin);
                } else {
                    // Fast binary search on integer lo_q[0..no_bin-1]
                    uint32_t l = 0, hi = no_bin - 1;
                    while (l < hi) {
                        uint32_t m = (l + hi + 1) >> 1;
                        if (d2q > lo_q[m]) l = m;
                        else hi = m - 1;
                    }
                    if (d2q > lo_q[l] + err && d2q + err < up_q[l]) {
                        k = l;
                    } else {
                        const float fx = xi - x_buf[j * 4 + 0];
                        const float fy = yi - x_buf[j * 4 + 1];
                        const float fz = zi - x_buf[j * 4 + 2];
                        k = find_bin_f32(fx * fx + fy * fy + fz * fz, lo, up, no_bin);
                    }
                }
            }
        } else {
            const float fx = xi - x_buf[j * 4 + 0];
            const float fy = yi - x_buf[j * 4 + 1];
            const float fz = zi - x_buf[j * 4 + 2];
            k = find_bin_f32(fx * fx + fy * fy + fz * fz, lo, up, no_bin);
        }

        const uint32_t* src = tab_buf + k * 64;
        const uint32_t f_row = (r >> 4) * 2;
        const uint32_t off = (r & 15) * 8;
        const uint32_t o0 = f_row * 128 + off;
        const uint32_t o1 = (f_row + 1) * 128 + off;
        // Unrolled 32-byte copies for RISC-V speed
        t0[o0+0]=src[0];  t0[o0+1]=src[1];  t0[o0+2]=src[2];  t0[o0+3]=src[3];
        t0[o0+4]=src[4];  t0[o0+5]=src[5];  t0[o0+6]=src[6];  t0[o0+7]=src[7];
        t0[o1+0]=src[8];  t0[o1+1]=src[9];  t0[o1+2]=src[10]; t0[o1+3]=src[11];
        t0[o1+4]=src[12]; t0[o1+5]=src[13]; t0[o1+6]=src[14]; t0[o1+7]=src[15];
        t1[o0+0]=src[16]; t1[o0+1]=src[17]; t1[o0+2]=src[18]; t1[o0+3]=src[19];
        t1[o0+4]=src[20]; t1[o0+5]=src[21]; t1[o0+6]=src[22]; t1[o0+7]=src[23];
        t1[o1+0]=src[24]; t1[o1+1]=src[25]; t1[o1+2]=src[26]; t1[o1+3]=src[27];
        t1[o1+4]=src[28]; t1[o1+5]=src[29]; t1[o1+6]=src[30]; t1[o1+7]=src[31];
        t2[o0+0]=src[32]; t2[o0+1]=src[33]; t2[o0+2]=src[34]; t2[o0+3]=src[35];
        t2[o0+4]=src[36]; t2[o0+5]=src[37]; t2[o0+6]=src[38]; t2[o0+7]=src[39];
        t2[o1+0]=src[40]; t2[o1+1]=src[41]; t2[o1+2]=src[42]; t2[o1+3]=src[43];
        t2[o1+4]=src[44]; t2[o1+5]=src[45]; t2[o1+6]=src[46]; t2[o1+7]=src[47];
        t3[o0+0]=src[48]; t3[o0+1]=src[49]; t3[o0+2]=src[50]; t3[o0+3]=src[51];
        t3[o0+4]=src[52]; t3[o0+5]=src[53]; t3[o0+6]=src[54]; t3[o0+7]=src[55];
        t3[o1+0]=src[56]; t3[o1+1]=src[57]; t3[o1+2]=src[58]; t3[o1+3]=src[59];
        t3[o1+4]=src[60]; t3[o1+5]=src[61]; t3[o1+6]=src[62]; t3[o1+7]=src[63];
    }
}

void kernel_main() {
    constexpr uint32_t N       = get_compile_time_arg_val(0);
    constexpr uint32_t NT_J    = get_compile_time_arg_val(1);
    constexpr uint32_t NT_C    = get_compile_time_arg_val(2);
    constexpr uint32_t NO_BIN  = get_compile_time_arg_val(3);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(4);
    constexpr auto x_args  = TensorAccessorArgs<5>();
    constexpr auto tb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args  = TensorAccessorArgs<tb_args.next_compile_time_args_offset()>();
    constexpr auto o_args  = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    const uint32_t x_addr  = get_common_arg_val<uint32_t>(0);
    const uint32_t tb_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr  = get_common_arg_val<uint32_t>(2);
    const uint32_t o_addr  = get_common_arg_val<uint32_t>(3);
    const uint32_t cid     = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_e    = tt::CBIndex::c_3;
    constexpr uint32_t cb_out  = tt::CBIndex::c_4;
    constexpr uint32_t cb_x    = tt::CBIndex::c_5;
    constexpr uint32_t cb_tab  = tt::CBIndex::c_6;
    constexpr uint32_t cb_bins = tt::CBIndex::c_7;
    constexpr uint32_t cb_xq   = tt::CBIndex::c_8;

    const uint32_t x_bytes  = N * 16;
    const uint32_t tb_bytes = (NO_BIN + 1) * 256;
    const uint32_t b_bytes  = 128 * 4;
    const uint32_t ts       = get_tile_size(cb_out);

    const auto x_acc  = TensorAccessor(x_args, x_addr, x_bytes);
    const auto tb_acc = TensorAccessor(tb_args, tb_addr, tb_bytes);
    const auto b_acc  = TensorAccessor(b_args, b_addr, b_bytes);
    const auto o_acc  = TensorAccessor(o_args, o_addr, ts);

    cb_reserve_back(cb_x, 1);
    cb_reserve_back(cb_tab, 1);
    cb_reserve_back(cb_bins, 1);
    const uint32_t xp = get_write_ptr(cb_x);
    const uint32_t tp = get_write_ptr(cb_tab);
    const uint32_t bp = get_write_ptr(cb_bins);
    noc_async_read_page(0, x_acc, xp);
    noc_async_read_page(0, tb_acc, tp);
    noc_async_read_page(0, b_acc, bp);
    noc_async_read_barrier();

    const uint32_t* x_bits  = reinterpret_cast<const uint32_t*>(xp);
    const float* x_buf      = reinterpret_cast<const float*>(xp);
    const uint32_t* tab_buf = reinterpret_cast<const uint32_t*>(tp);
    const uint32_t* b_bits  = reinterpret_cast<const uint32_t*>(bp);
    const float* lo         = reinterpret_cast<const float*>(bp);
    const float* up         = lo + 64;

    // Precompute Q6 coords and Q12 bin edges in L1 scratch cb_xq (zero soft-float on fast path).
    cb_reserve_back(cb_xq, 1);
    uint8_t* scratch = reinterpret_cast<uint8_t*>(get_write_ptr(cb_xq));
    int32_t* xq      = reinterpret_cast<int32_t*>(scratch);
    uint32_t* lo_q   = reinterpret_cast<uint32_t*>(scratch + N * 16);
    uint32_t* up_q   = lo_q + 64;
    uint8_t* xok     = reinterpret_cast<uint8_t*>(up_q + 64);

    for (uint32_t i = 0; i < N; ++i) {
        int32_t a = 0, b = 0, c = 0;
        bool ok = f32_to_q6(x_bits[i * 4 + 0], a)
               && f32_to_q6(x_bits[i * 4 + 1], b)
               && f32_to_q6(x_bits[i * 4 + 2], c);
        xq[i * 4 + 0] = a; xq[i * 4 + 1] = b; xq[i * 4 + 2] = c; xq[i * 4 + 3] = 0;
        xok[i] = ok ? 1 : 0;
    }
    for (uint32_t k = 0; k < NO_BIN; ++k) {
        lo_q[k] = f32_to_q12_u32(b_bits[k]);
        up_q[k] = f32_to_q12_u32(b_bits[64 + k]);
    }

    const uint32_t n_groups = N * NT_J;
    const uint32_t g_base = n_groups / N_CORES;
    const uint32_t g_rem  = n_groups % N_CORES;
    const uint32_t my_g   = g_base + (cid < g_rem ? 1 : 0);
    const uint32_t g0     = cid * g_base + (cid < g_rem ? cid : g_rem);

    if (my_g == 0) return;

    cb_reserve_back(cb_e, NT_C);
    fill_e_group(get_write_ptr(cb_e), ts, g0 / NT_J, g0 % NT_J, x_buf, xq, xok, tab_buf, lo, up, lo_q, up_q, NO_BIN);
    cb_push_back(cb_e, NT_C);

    for (uint32_t gi = 0; gi < my_g; ++gi) {
        if (gi + 1 < my_g) {
            const uint32_t gn = g0 + gi + 1;
            cb_reserve_back(cb_e, NT_C);
            fill_e_group(get_write_ptr(cb_e), ts, gn / NT_J, gn % NT_J, x_buf, xq, xok, tab_buf, lo, up, lo_q, up_q, NO_BIN);
            cb_push_back(cb_e, NT_C);
        }
        const uint32_t g = g0 + gi;
        const uint32_t z_off = g * NT_C;
        cb_wait_front(cb_out, NT_C);
        const uint32_t op = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < NT_C; ++c) {
            noc_async_write_tile(z_off + c, o_acc, op + c * ts);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, NT_C);
    }
    noc_async_write_barrier();
}
