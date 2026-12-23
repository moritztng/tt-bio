// SPDX-License-Identifier: Apache-2.0
//
// pair_swiglu_chain writer: per row tile, drains Z3 (CT tiles from c_16) to out_z3,
// then drains Z4 (CT tiles from c_16) to out_z4.
//
// Compile-time args:
//   0: CT
//   1..: TensorAccessorArgs for out_z3, (rowlist if WS_ROWLIST)
//
// Common runtime args:
//   0: z3_addr
//   1: z4_addr
//   2..4: rowlist_addr, n_rows, ncores (under WS_ROWLIST)
#include "api/dataflow/dataflow_api.h"
#ifdef WS_ROWLIST
#include "../common/row_list.hpp"
#endif

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    if (count == 0) {
        return;
    }

    constexpr uint32_t CT = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = 16;
    constexpr auto o_args = TensorAccessorArgs<1>();
    const auto sz3 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0));
    const auto sz4 = TensorAccessor(o_args, get_common_arg_val<uint32_t>(1));
    const uint32_t to = get_tile_size(cb_out);

#ifdef WS_ROWLIST
    const auto rows = row_list_read<WS_ROWLIST, WS_LIST_BYTES>(first, get_common_arg_val<uint32_t>(2),
                                                               get_write_ptr(27));
    const uint32_t nrows = row_list_count(first, get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4));
    for (uint32_t i = 0; i < nrows; ++i) {
        const uint32_t r = rows[i];
#else
    for (uint32_t qi = 0; qi < count; ++qi) {
        const uint32_t r = first + qi;
#endif
        cb_wait_front(cb_out, CT);
        uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < CT; ++c, rd += to) {
            noc_async_write_page(r * CT + c, sz3, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, CT);

        cb_wait_front(cb_out, CT);
        rd = get_read_ptr(cb_out);
        for (uint32_t c = 0; c < CT; ++c, rd += to) {
            noc_async_write_page(r * CT + c, sz4, rd);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, CT);
    }
    noc_async_write_barrier();
}
