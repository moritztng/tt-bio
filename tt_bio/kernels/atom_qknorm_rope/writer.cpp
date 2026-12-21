// Fused Atom SWA QK-RMSNorm + 3D RoPE + head-split writer v2 (1 write barrier per row block).
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t LT = get_compile_time_arg_val(1);
    constexpr uint32_t LEAD = get_compile_time_arg_val(2);
    constexpr uint32_t LT_KV = LT + 2 * LEAD;
    constexpr uint32_t QK = 2 * H;
    constexpr uint32_t cb_v = 4, cb_z = 7, cb_out = 16;
    constexpr auto q_args = TensorAccessorArgs<3>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    const auto sq = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0));
    const auto sk = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1));
    const auto sv = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2));
    if (r_count == 0) {
        return;
    }
    const uint32_t ts = get_tile_size(cb_v);
    uint32_t z_addr = 0;
    if constexpr (LEAD > 0) {
        cb_reserve_back(cb_z, 1);
        z_addr = get_write_ptr(cb_z);
        volatile tt_l1_ptr uint32_t* zp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(z_addr);
        for (uint32_t i = 0; i < ts / 4; ++i) {
            zp[i] = 0;
        }
        cb_push_back(cb_z, 1);
    }

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t r = r_first + i;
        const uint32_t b = r / LT;
        const uint32_t lt = r % LT;
        const uint32_t q_base = b * H * LT + lt;
        const uint32_t kv_base = b * H * LT_KV + LEAD + lt;

        // V straight from reader (overlapped with compute)
        cb_wait_front(cb_v, H);
        uint32_t rv = get_read_ptr(cb_v);
        for (uint32_t h = 0; h < H; ++h, rv += ts) {
            const uint32_t p = kv_base + h * LT_KV;
            noc_async_write_page(p, sv, rv);
            if constexpr (LEAD > 0) {
                if (lt == 0) {
                    for (uint32_t l = 0; l < LEAD; ++l) noc_async_write_page(p - LEAD + l, sv, z_addr);
                }
                if (lt == LT - 1) {
                    for (uint32_t l = 0; l < LEAD; ++l) noc_async_write_page(p + 1 + l, sv, z_addr);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_v, H);

        // Q and K all in flight -> single barrier
        cb_wait_front(cb_out, QK);
        uint32_t ro = get_read_ptr(cb_out);
        for (uint32_t h = 0; h < H; ++h, ro += ts) {
            noc_async_write_page(q_base + h * LT, sq, ro);
        }
        for (uint32_t h = 0; h < H; ++h, ro += ts) {
            const uint32_t p = kv_base + h * LT_KV;
            noc_async_write_page(p, sk, ro);
            if constexpr (LEAD > 0) {
                if (lt == 0) {
                    for (uint32_t l = 0; l < LEAD; ++l) noc_async_write_page(p - LEAD + l, sk, z_addr);
                }
                if (lt == LT - 1) {
                    for (uint32_t l = 0; l < LEAD; ++l) noc_async_write_page(p + 1 + l, sk, z_addr);
                }
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, QK);
    }
    noc_async_write_barrier();
}
