// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Pure-dataflow bit-exact tile gather/scatter between 1 packed DRAM-interleaved fp32 TILE
// buffer and K individual DRAM-interleaved fp32 TILE buffers (NO compute kernel).
//
// Modes:
//   IS_SCATTER == 0 (gather_pack_tiles_f32):
//     Reader reads each segment i from tensor_addrs[i] (or zero-fills tile in L1 if addr == 0)
//     at page (local_off) into cb_0.
//     Writer writes from cb_0 to packed_addr at page (packed_off[i] + local_off).
//   IS_SCATTER == 1 (scatter_unpack_tiles_f32):
//     Reader reads from packed_addr at page (packed_off[i] + local_off) into cb_0.
//     Writer writes from cb_0 to tensor_addrs[i] at page (local_off) (skips write if addr == 0).
//
// Compile-time args:
//   [0] IS_WRITER (0=reader, 1=writer)
//   [1] IS_SCATTER (0=gather, 1=scatter)
//   [2] GRAN (burst tiles per barrier, e.g. 4)
//   [3] NUM_SEGS (K <= 32)
//   [4..] TensorAccessorArgs for DRAM-interleaved fp32 TILE layout (shared by packed and all segs)
//   [G..G+7] genq compact plan (8 uint32s)
//   [T..T+2*K-1] per-segment (packed_tile_off_i, num_tiles_i) pairs (or runtime table if needed)
//
// Common runtime args:
//   [0] packed_addr
//   [1..K] tensor_addrs[0..K-1] (0 = zero-fill on gather / skip on scatter)
#include "api/dataflow/dataflow_api.h"

#include "../genq/genq_split.h"

void kernel_main() {
    constexpr uint32_t cb = 0;

    constexpr uint32_t IS_WRITER = get_compile_time_arg_val(0);
    constexpr uint32_t IS_SCATTER = get_compile_time_arg_val(1);
    constexpr uint32_t GRAN = get_compile_time_arg_val(2);
    constexpr uint32_t NUM_SEGS = get_compile_time_arg_val(3);
    constexpr uint32_t COMPACT_META = get_compile_time_arg_val(4);
    constexpr uint32_t HAS_TENSOR_OFF = get_compile_time_arg_val(5);
    constexpr auto acc_args = TensorAccessorArgs<6>();

    constexpr uint32_t G = acc_args.next_compile_time_args_offset();
    constexpr uint32_t COMPACT = get_compile_time_arg_val(G);
    uint32_t first_tile, num_tiles;
    if constexpr (COMPACT) {
        const auto sl = genq::slice<get_compile_time_arg_val(G + 1), get_compile_time_arg_val(G + 2),
                                    get_compile_time_arg_val(G + 3), get_compile_time_arg_val(G + 4),
                                    get_compile_time_arg_val(G + 5), get_compile_time_arg_val(G + 6),
                                    get_compile_time_arg_val(G + 7)>(
            get_absolute_logical_x(), get_absolute_logical_y());
        first_tile = sl.first;
        num_tiles = sl.num;
    } else {
        first_tile = get_arg_val<uint32_t>(0);
        num_tiles = get_arg_val<uint32_t>(1);
    }

    if (num_tiles == 0) {
        return;
    }

    // Read segment descriptors from common_runtime_args:
    //   [0]       packed_addr
    //   [1..K]    tensor_addrs[0..K-1]
    //   If COMPACT_META == 1: [1+K .. 1+2K-1] packed ((packed_off_i << 14) | n_tiles_i)
    //     + if HAS_TENSOR_OFF == 1: [1+2K .. 1+3K-1] tensor_tile_off_i
    //   If COMPACT_META == 0:
    //     if HAS_TENSOR_OFF == 0: [1+K .. 1+3K-1] unpacked (packed_off_i, n_tiles_i) pairs
    //     if HAS_TENSOR_OFF == 1: [1+K .. 1+4K-1] unpacked (packed_off_i, n_tiles_i, tensor_tile_off_i) triples
    const uint32_t packed_addr = get_common_arg_val<uint32_t>(0);
    const auto s_packed = TensorAccessor(acc_args, packed_addr);

    auto load_seg_meta = [](uint32_t idx, uint32_t& out_off, uint32_t& out_len, uint32_t& out_toff) {
        if constexpr (COMPACT_META) {
            const uint32_t packed_meta = get_common_arg_val<uint32_t>(1 + NUM_SEGS + idx);
            out_off = packed_meta >> 14;
            out_len = packed_meta & 0x3FFFu;
            if constexpr (HAS_TENSOR_OFF) {
                out_toff = get_common_arg_val<uint32_t>(1 + 2 * NUM_SEGS + idx);
            } else {
                out_toff = 0;
            }
        } else if constexpr (HAS_TENSOR_OFF) {
            out_off = get_common_arg_val<uint32_t>(1 + NUM_SEGS + 3 * idx);
            out_len = get_common_arg_val<uint32_t>(1 + NUM_SEGS + 3 * idx + 1);
            out_toff = get_common_arg_val<uint32_t>(1 + NUM_SEGS + 3 * idx + 2);
        } else {
            out_off = get_common_arg_val<uint32_t>(1 + NUM_SEGS + 2 * idx);
            out_len = get_common_arg_val<uint32_t>(1 + NUM_SEGS + 2 * idx + 1);
            out_toff = 0;
        }
    };

    uint32_t seg_idx = 0;
    uint32_t local_off = first_tile;
    uint32_t seg_packed_off = 0, seg_len = 0, seg_tensor_off = 0;
    load_seg_meta(0, seg_packed_off, seg_len, seg_tensor_off);
    while (seg_idx + 1 < NUM_SEGS && local_off >= seg_len) {
        local_off -= seg_len;
        ++seg_idx;
        load_seg_meta(seg_idx, seg_packed_off, seg_len, seg_tensor_off);
    }
    uint32_t seg_addr = get_common_arg_val<uint32_t>(1 + seg_idx);

    const uint32_t tile_bytes = get_tile_size(cb);
    const uint32_t tile_words = tile_bytes >> 2;

    for (uint32_t i = 0; i < num_tiles; i += GRAN) {
        const uint32_t n = (num_tiles - i < GRAN) ? (num_tiles - i) : GRAN;
        if constexpr (IS_WRITER == 0) {
            cb_reserve_back(cb, n);
            uint32_t wp = get_write_ptr(cb);
            bool did_read = false;
            uint32_t rem = n;
            while (rem > 0) {
                const uint32_t seg_avail = seg_len - local_off;
                const uint32_t chunk = (rem < seg_avail) ? rem : seg_avail;
                if constexpr (IS_SCATTER == 1) {
                    for (uint32_t j = 0; j < chunk; ++j) {
                        noc_async_read_page(seg_packed_off + local_off + j, s_packed, wp);
                        wp += tile_bytes;
                    }
                    did_read = true;
                } else {
                    if (seg_addr != 0) {
                        const auto s_seg = TensorAccessor(acc_args, seg_addr);
                        const uint32_t t_base = HAS_TENSOR_OFF ? (seg_tensor_off + local_off) : local_off;
                        for (uint32_t j = 0; j < chunk; ++j) {
                            noc_async_read_page(t_base + j, s_seg, wp);
                            wp += tile_bytes;
                        }
                        did_read = true;
                    } else {
                        for (uint32_t j = 0; j < chunk; ++j) {
                            volatile tt_l1_ptr uint32_t* p32 =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wp);
                            for (uint32_t w = 0; w < tile_words; ++w) {
                                p32[w] = 0u;
                            }
                            wp += tile_bytes;
                        }
                    }
                }
                local_off += chunk;
                rem -= chunk;
                if (local_off == seg_len && seg_idx + 1 < NUM_SEGS) {
                    local_off = 0;
                    ++seg_idx;
                    load_seg_meta(seg_idx, seg_packed_off, seg_len, seg_tensor_off);
                    seg_addr = get_common_arg_val<uint32_t>(1 + seg_idx);
                }
            }
            if (did_read) {
                noc_async_read_barrier();
            }
            cb_push_back(cb, n);
        } else {
            cb_wait_front(cb, n);
            uint32_t rp = get_read_ptr(cb);
            bool did_write = false;
            uint32_t rem = n;
            while (rem > 0) {
                const uint32_t seg_avail = seg_len - local_off;
                const uint32_t chunk = (rem < seg_avail) ? rem : seg_avail;
                if constexpr (IS_SCATTER == 0) {
                    for (uint32_t j = 0; j < chunk; ++j) {
                        noc_async_write(rp, s_packed.get_noc_addr(seg_packed_off + local_off + j), tile_bytes);
                        rp += tile_bytes;
                    }
                    did_write = true;
                } else {
                    if (seg_addr != 0) {
                        const auto s_seg = TensorAccessor(acc_args, seg_addr);
                        const uint32_t t_base = HAS_TENSOR_OFF ? (seg_tensor_off + local_off) : local_off;
                        for (uint32_t j = 0; j < chunk; ++j) {
                            noc_async_write(rp, s_seg.get_noc_addr(t_base + j), tile_bytes);
                            rp += tile_bytes;
                        }
                        did_write = true;
                    } else {
                        rp += chunk * tile_bytes;
                    }
                }
                local_off += chunk;
                rem -= chunk;
                if (local_off == seg_len && seg_idx + 1 < NUM_SEGS) {
                    local_off = 0;
                    ++seg_idx;
                    load_seg_meta(seg_idx, seg_packed_off, seg_len, seg_tensor_off);
                    seg_addr = get_common_arg_val<uint32_t>(1 + seg_idx);
                }
            }
            if (did_write) {
                noc_async_writes_flushed();
            }
            cb_pop_front(cb, n);
        }
    }
    if constexpr (IS_WRITER == 1) {
        noc_async_write_barrier();
    }
}
