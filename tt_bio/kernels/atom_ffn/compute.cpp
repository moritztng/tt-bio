// Fused 120-core Atom SWA FFN + RMS-AdaLN + gated residual compute.
// out = x + gf * ((silu(h @ w1) * (h @ w2)) @ w_down),  h = rms_norm(x, eps) * cf + sf.
// All intermediates stay in L1 / fp32 dest; w1[4,8], w2[4,8], wd[8,4] stay resident in L1.
#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_ROW

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "llk_math_eltwise_unary_sfpu_silu.h"

void kernel_main() {
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t DT = 4, HT = 8, WT = DT * HT;
    constexpr uint32_t cb_w1 = 0, cb_w2 = 1, cb_wd = 2;
    constexpr uint32_t cb_x = 3, cb_cf = 4, cb_sf = 5, cb_gf = 6;
    constexpr uint32_t cb_scaler = 7, cb_eps = 8;
    constexpr uint32_t cb_out = 16, cb_x2 = 17, cb_sum = 18, cb_rstd = 19;
    constexpr uint32_t cb_h = 20, cb_u1 = 21, cb_g = 22, cb_y = 23;

    // One-time matmul/binary common init and wait for resident weights/constants.
    mm_init(cb_h, cb_w1, cb_u1);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);
    cb_wait_front(cb_w1, WT);
    cb_wait_front(cb_w2, WT);
    cb_wait_front(cb_wd, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        cb_wait_front(cb_x, DT);
        cb_wait_front(cb_cf, DT);
        cb_wait_front(cb_sf, DT);

        // 1. x^2 -> cb_x2 (fp32)
        reconfig_data_format(cb_x, cb_x);
        pack_reconfig_data_format(cb_x2);
        mul_tiles_init(cb_x, cb_x);
        cb_reserve_back(cb_x2, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles(cb_x, cb_x, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_x2, t);
        }
        tile_regs_release();
        cb_push_back(cb_x2, DT);

        // 2. sum_t reduce_row(x^2[t], 1/128) -> cb_sum (fp32)
        cb_wait_front(cb_x2, DT);
        reconfig_data_format(cb_x2, cb_scaler);
        pack_reconfig_data_format(cb_sum);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2, cb_scaler, cb_sum);
        cb_reserve_back(cb_sum, 1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            reduce_tile(cb_x2, cb_scaler, t, 0, t);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        add_binary_tile(0, 3, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sum, 0);
        tile_regs_release();
        cb_push_back(cb_sum, 1);
        reduce_uninit();
        cb_pop_front(cb_x2, DT);

        // 3. rstd = rsqrt(sum + eps) -> cb_rstd (fp32)
        cb_wait_front(cb_sum, 1);
        reconfig_data_format(cb_sum, cb_eps);
        pack_reconfig_data_format(cb_rstd);
        add_tiles_init(cb_sum, cb_eps);
        rsqrt_tile_init();
        cb_reserve_back(cb_rstd, 1);
        tile_regs_acquire();
        add_tiles(cb_sum, cb_eps, 0, 0, 0);
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rstd, 0);
        tile_regs_release();
        cb_push_back(cb_rstd, 1);
        cb_pop_front(cb_sum, 1);

        // 4a. xn = x * bcast_cols(rstd) -> cb_x2 (fp32)
        cb_wait_front(cb_rstd, 1);
        reconfig_data_format(cb_x, cb_rstd);
        pack_reconfig_data_format(cb_x2);
        mul_bcast_cols_init_short(cb_x, cb_rstd);
        cb_reserve_back(cb_x2, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles_bcast_cols(cb_x, cb_rstd, t, 0, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_x2, t);
        }
        tile_regs_release();
        cb_push_back(cb_x2, DT);
        cb_pop_front(cb_rstd, 1);

        // 4b. h = xn * cf + sf -> cb_h (bf16), using cb_y as temp fp32->bf16? Keep fp32 in cb_u1!
        cb_wait_front(cb_x2, DT);
        reconfig_data_format(cb_x2, cb_cf);
        pack_reconfig_data_format(cb_u1);
        mul_tiles_init(cb_x2, cb_cf);
        cb_reserve_back(cb_u1, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles(cb_x2, cb_cf, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_u1, t);
        }
        tile_regs_release();
        cb_push_back(cb_u1, DT);
        cb_pop_front(cb_x2, DT);
        cb_pop_front(cb_cf, DT);

        cb_wait_front(cb_u1, DT);
        reconfig_data_format(cb_u1, cb_sf);
        pack_reconfig_data_format(cb_h);
        add_tiles_init(cb_u1, cb_sf);
        cb_reserve_back(cb_h, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            add_tiles(cb_u1, cb_sf, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_h, t);
        }
        tile_regs_release();
        cb_push_back(cb_h, DT);
        cb_pop_front(cb_u1, DT);
        cb_pop_front(cb_sf, DT);

        // 5. SwiGLU: g[0..7] = silu(h @ w1) * (h @ w2) -> cb_g (bf16), 4 cols per pass
        cb_wait_front(cb_h, DT);
        cb_reserve_back(cb_g, HT);
        for (uint32_t nb = 0; nb < HT; nb += 4) {
            // u1 = silu(h @ w1[:, nb:nb+4]) -> cb_u1 (fp32)
            reconfig_data_format(cb_w1, cb_h);
            pack_reconfig_data_format(cb_u1);
            mm_init_short(cb_h, cb_w1, 0);
            cb_reserve_back(cb_u1, 4);
            tile_regs_acquire();
            for (uint32_t k = 0; k < DT; ++k) {
                const uint32_t kb = k * HT + nb;
                for (uint32_t n = 0; n < 4; ++n) {
                    matmul_tiles(cb_h, cb_w1, k, kb + n, n);
                }
            }
            silu_tile_init();
            for (uint32_t n = 0; n < 4; ++n) {
                silu_tile(n);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < 4; ++n) {
                pack_tile(n, cb_u1, n);
            }
            tile_regs_release();
            cb_push_back(cb_u1, 4);

            // u2 = h @ w2[:, nb:nb+4] -> cb_x2 (fp32)
            reconfig_data_format(cb_w2, cb_h);
            pack_reconfig_data_format(cb_x2);
            mm_init_short(cb_h, cb_w2, 0);
            cb_reserve_back(cb_x2, 4);
            tile_regs_acquire();
            for (uint32_t k = 0; k < DT; ++k) {
                const uint32_t kb = k * HT + nb;
                for (uint32_t n = 0; n < 4; ++n) {
                    matmul_tiles(cb_h, cb_w2, k, kb + n, n);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < 4; ++n) {
                pack_tile(n, cb_x2, n);
            }
            tile_regs_release();
            cb_push_back(cb_x2, 4);

            // g[nb:nb+4] = u1 * u2 -> cb_g (bf16)
            cb_wait_front(cb_u1, 4);
            cb_wait_front(cb_x2, 4);
            reconfig_data_format(cb_u1, cb_x2);
            pack_reconfig_data_format(cb_g);
            mul_tiles_init(cb_u1, cb_x2);
            tile_regs_acquire();
            for (uint32_t n = 0; n < 4; ++n) {
                mul_tiles(cb_u1, cb_x2, n, n, n);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t n = 0; n < 4; ++n) {
                pack_tile(n, cb_g, nb + n);
            }
            tile_regs_release();
            cb_pop_front(cb_u1, 4);
            cb_pop_front(cb_x2, 4);
        }
        cb_push_back(cb_g, HT);
        cb_pop_front(cb_h, DT);

        // 6. y[0..3] = g[0..7] @ w_down[0..7, 0..3] -> cb_y (bf16)
        cb_wait_front(cb_g, HT);
        reconfig_data_format(cb_wd, cb_g);
        pack_reconfig_data_format(cb_y);
        mm_init_short(cb_g, cb_wd, 0);
        cb_reserve_back(cb_y, DT);
        tile_regs_acquire();
        for (uint32_t k = 0; k < HT; ++k) {
            const uint32_t kb = k * DT;
            for (uint32_t n = 0; n < DT; ++n) {
                matmul_tiles(cb_g, cb_wd, k, kb + n, n);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < DT; ++n) {
            pack_tile(n, cb_y, n);
        }
        tile_regs_release();
        cb_push_back(cb_y, DT);
        cb_pop_front(cb_g, HT);

        // 7. out = x + gf * y -> cb_out (bf16)
        cb_wait_front(cb_y, DT);
        cb_wait_front(cb_gf, DT);
        reconfig_data_format(cb_gf, cb_y);
        pack_reconfig_data_format(cb_x2);
        mul_tiles_init(cb_gf, cb_y);
        cb_reserve_back(cb_x2, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles(cb_gf, cb_y, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_x2, t);
        }
        tile_regs_release();
        cb_push_back(cb_x2, DT);
        cb_pop_front(cb_gf, DT);
        cb_pop_front(cb_y, DT);

        cb_wait_front(cb_x2, DT);
        reconfig_data_format(cb_x, cb_x2);
        pack_reconfig_data_format(cb_out);
        add_tiles_init(cb_x, cb_x2);
        cb_reserve_back(cb_out, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            add_tiles(cb_x, cb_x2, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_out, t);
        }
        tile_regs_release();
        cb_push_back(cb_out, DT);
        cb_pop_front(cb_x2, DT);
        cb_pop_front(cb_x, DT);
    }
}
