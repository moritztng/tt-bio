// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../genq/genq_split.h"

namespace rfd4_swiglu {

// Template-guarded compact work-slice loader so C++17 `if constexpr` discards the
// inactive branch BEFORE instantiating `get_compile_time_arg_val(G + 1..7)`.
template <uint32_t G, uint32_t COMPACT>
inline genq::Slice load_work_slice(uint32_t rt_first_idx, uint32_t rt_num_idx) {
    if constexpr (COMPACT != 0) {
        return genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                           get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                           get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                           get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
    } else {
        return {get_arg_val<uint32_t>(rt_first_idx), get_arg_val<uint32_t>(rt_num_idx)};
    }
}

template <uint32_t G, uint32_t COMPACT>
inline uint32_t load_work_num(uint32_t rt_num_idx) {
    if constexpr (COMPACT != 0) {
        return genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                           get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                           get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                           get_compile_time_arg_val(G + 7)>(
                   get_absolute_logical_x(), get_absolute_logical_y())
            .num;
    } else {
        return get_arg_val<uint32_t>(rt_num_idx);
    }
}

}  // namespace rfd4_swiglu
