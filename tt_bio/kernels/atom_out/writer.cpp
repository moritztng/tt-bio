// Fused 120-core Atom SWA gated output + residual writer.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t r_first = get_arg_val<uint32_t>(0);
    const uint32_t r_count = get_arg_val<uint32_t>(1);
    if (r_count == 0) {
        return;
    }
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto sout = TensorAccessor(out_args, get_common_arg_val<uint32_t>(0));
    constexpr uint32_t DT = 4, cb_out = 16;
    const uint32_t ts = get_tile_size(cb_out);

    for (uint32_t i = 0; i < r_count; ++i) {
        const uint32_t base = (r_first + i) * DT;
        cb_wait_front(cb_out, DT);
        uint32_t rp = get_read_ptr(cb_out);
        for (uint32_t t = 0; t < DT; ++t, rp += ts) {
            noc_async_write_page(base + t, sout, rp);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, DT);
    }
}
