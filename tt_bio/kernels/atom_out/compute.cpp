// Fused 120-core Atom SWA gated output + residual compute.
// out = x + ga * (((merge(ctx) * valid) * sigmoid(attn_in @ w_g)) @ w_o).
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "llk_math_eltwise_unary_sfpu_sigmoid.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"

void kernel_main() {
    const uint32_t r_count = get_arg_val<uint32_t>(0);
    if (r_count == 0) {
        return;
    }
    constexpr uint32_t DT = 4, WT = DT * DT;
    constexpr uint32_t cb_wg = 0, cb_wo = 1;
    constexpr uint32_t cb_x = 2, cb_ai = 3, cb_ga = 4, cb_val = 5, cb_ctx = 6;
    constexpr uint32_t cb_out = 16, cb_gate = 17, cb_cv = 18, cb_c = 19, cb_y = 20, cb_gy = 21;

    mm_init(cb_ai, cb_wg, cb_gate);
    cb_wait_front(cb_wg, WT);
    cb_wait_front(cb_wo, WT);

    for (uint32_t i = 0; i < r_count; ++i) {
        cb_wait_front(cb_ai, DT);
        // 1. gate[0..3] = sigmoid(attn_in @ w_g) -> cb_gate (bf16)
        reconfig_data_format(cb_wg, cb_ai);
        pack_reconfig_data_format(cb_gate);
        mm_init_short(cb_ai, cb_wg, 0);
        cb_reserve_back(cb_gate, DT);
        tile_regs_acquire();
        for (uint32_t k = 0; k < DT; ++k) {
            const uint32_t kb = k * DT;
            for (uint32_t n = 0; n < DT; ++n) {
                matmul_tiles(cb_ai, cb_wg, k, kb + n, n);
            }
        }
        MATH((llk_math_eltwise_unary_sfpu_sigmoid_init<false>()));
        for (uint32_t n = 0; n < DT; ++n) {
            MATH((llk_math_eltwise_unary_sfpu_sigmoid<false, true>(n)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < DT; ++n) {
            pack_tile(n, cb_gate, n);
        }
        tile_regs_release();
        cb_push_back(cb_gate, DT);
        cb_pop_front(cb_ai, DT);

        // 2. cv[0..3] = ctx[0..3] * bcast_cols(valid) -> cb_cv (bf16)
        cb_wait_front(cb_ctx, DT);
        cb_wait_front(cb_val, 1);
        reconfig_data_format(cb_ctx, cb_val);
        pack_reconfig_data_format(cb_cv);
        mul_bcast_cols_init_short(cb_ctx, cb_val);
        cb_reserve_back(cb_cv, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles_bcast_cols(cb_ctx, cb_val, t, 0, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_cv, t);
        }
        tile_regs_release();
        cb_push_back(cb_cv, DT);
        cb_pop_front(cb_ctx, DT);
        cb_pop_front(cb_val, 1);

        // 3. c[0..3] = cv * gate -> cb_c (bf16)
        cb_wait_front(cb_cv, DT);
        cb_wait_front(cb_gate, DT);
        reconfig_data_format(cb_cv, cb_gate);
        pack_reconfig_data_format(cb_c);
        mul_tiles_init(cb_cv, cb_gate);
        cb_reserve_back(cb_c, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles(cb_cv, cb_gate, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_c, t);
        }
        tile_regs_release();
        cb_push_back(cb_c, DT);
        cb_pop_front(cb_cv, DT);
        cb_pop_front(cb_gate, DT);

        // 4. y[0..3] = c @ w_o -> cb_y (bf16)
        cb_wait_front(cb_c, DT);
        reconfig_data_format(cb_wo, cb_c);
        pack_reconfig_data_format(cb_y);
        mm_init_short(cb_c, cb_wo, 0);
        cb_reserve_back(cb_y, DT);
        tile_regs_acquire();
        for (uint32_t k = 0; k < DT; ++k) {
            const uint32_t kb = k * DT;
            for (uint32_t n = 0; n < DT; ++n) {
                matmul_tiles(cb_c, cb_wo, k, kb + n, n);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < DT; ++n) {
            pack_tile(n, cb_y, n);
        }
        tile_regs_release();
        cb_push_back(cb_y, DT);
        cb_pop_front(cb_c, DT);

        // 5. gy = ga * y -> cb_gy (bf16)
        cb_wait_front(cb_y, DT);
        cb_wait_front(cb_ga, DT);
        reconfig_data_format(cb_ga, cb_y);
        pack_reconfig_data_format(cb_gy);
        mul_tiles_init(cb_ga, cb_y);
        cb_reserve_back(cb_gy, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            mul_tiles(cb_ga, cb_y, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_gy, t);
        }
        tile_regs_release();
        cb_push_back(cb_gy, DT);
        cb_pop_front(cb_y, DT);
        cb_pop_front(cb_ga, DT);

        // 6. out = x + gy -> cb_out (bf16)
        cb_wait_front(cb_x, DT);
        cb_wait_front(cb_gy, DT);
        reconfig_data_format(cb_x, cb_gy);
        pack_reconfig_data_format(cb_out);
        add_tiles_init(cb_x, cb_gy);
        cb_reserve_back(cb_out, DT);
        tile_regs_acquire();
        for (uint32_t t = 0; t < DT; ++t) {
            add_tiles(cb_x, cb_gy, t, t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < DT; ++t) {
            pack_tile(t, cb_out, t);
        }
        tile_regs_release();
        cb_push_back(cb_out, DT);
        cb_pop_front(cb_gy, DT);
        cb_pop_front(cb_x, DT);
    }
}
