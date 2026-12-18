#!/usr/bin/env python3
"""Per-zone cycle profiler inside sdpa_generic at B=1 512 aa (q128 and q256).
Stamps RISCV_DEBUG_REG_WALL_CLOCK_L on TRISC2 (PACK) around every stage of sdpa_inner_loop
and writes the 16 uint32 timestamps into rows 0-1 of tile 0 of each active core's cb_out."""
import hashlib, os, shutil, sys, time, statistics as st
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, sdpa_generic as SG

def make_probe_dir():
    base = SG.qkv_fused_kernel_dir()
    dst = Path("/tmp/sdpa_zprobe_v1")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(base, dst)
    shutil.copytree(SG._kdir() / "compute", dst / "compute", dirs_exist_ok=True)
    cc_path = dst / "compute/compute_common.hpp"
    src = cc_path.read_text()

    # Add clock helper at top after includes
    anchor = "ALWI void sdpa_reduce_copy_tile_to_dst_init_short"
    helper = """
#ifdef TRISC_PACK
static uint32_t g_zts[24];
static uint32_t g_zn = 0;
ALWI void _zstamp() {
    TTI_STALLWAIT(p_stall::STALL_SYNC, p_stall::PACK);
    volatile uint32_t* clk = reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    if (g_zn < 24) g_zts[g_zn++] = clk[0];
}
#define ZSTAMP() PACK(_zstamp())
#else
#define ZSTAMP()
#endif

"""
    assert anchor in src
    src = src.replace(anchor, helper + anchor, 1)

    # Stamp start of k_chunk loop
    k_loop = "for (uint32_t k_chunk = iter_k_chunk_start; k_chunk < k_chunk_end; ++k_chunk) {"
    assert src.count(k_loop) == 1
    src = src.replace(k_loop, "PACK(g_zn = 0); ZSTAMP();\n        " + k_loop, 1)

    # Stamp after QK matmul_blocks
    qk_end = "true /*transpose*/);"
    assert src.count(qk_end) == 1
    src = src.replace(qk_end, qk_end + "\n            ZSTAMP();", 1)

    # Stamp after add_block_inplace (mask)
    m_end = "add_block_inplace(cb_qk_im, cb_mask_in, qk_chunk_tiles);"
    assert src.count(m_end) == 1
    src = src.replace(m_end, m_end + "\n                    ZSTAMP();", 1)

    # Stamp after reduce_c
    r_end = "alias_cur_max, alias_prev_max, processed_k_chunks > 0);"
    assert src.count(r_end) == 1
    src = src.replace(r_end, r_end + "\n            ZSTAMP();", 1)

    # Stamp after sub_exp_block_bcast_cols_inplace
    se_end = "alias_cur_max, alias_cur_sum, Sk_chunk_t);"
    assert src.count(se_end) == 1
    src = src.replace(se_end, se_end + "\n            ZSTAMP();", 1)

    # Stamp after PV matmul_blocks
    pv_end = "false /*transpose*/);"
    assert src.count(pv_end) == 1
    src = src.replace(pv_end, pv_end + "\n            ZSTAMP();", 1)

    # Stamp after online rescale (end of if processed_k_chunks > 0)
    rs_end = "alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);\n            }"
    assert src.count(rs_end) == 1
    src = src.replace(rs_end, "alias_mm2_prev_out, cb_exp_max_diff, alias_mm2_cur_out);\n                ZSTAMP();\n            }", 1)

    # Stamp after matmul_reduce
    mr_end = "matmul_reduce<Sq_chunk_t>(cb_col_identity, alias_prev_sum);"
    assert src.count(mr_end) == 1
    src = src.replace(mr_end, mr_end + "\n        ZSTAMP();", 1)

    # Stamp after recip_block_inplace
    rc_end = "recip_block_inplace(alias_prev_sum, Sq_chunk_t);"
    assert src.count(rc_end) == 2  # RING and else
    # Replace the SECOND occurrence (non-RING)
    parts = src.rsplit(rc_end, 1)
    src = parts[0] + rc_end + "\n            ZSTAMP();" + parts[1]

    # Stamp inside mul_block_bcast_cols right before cb_push_back(out_cb, num_tiles) when out_cb == cb_out (c_16)
    pb_end = "        } else {\n            cb_push_back(out_cb, num_tiles);\n        }"
    assert src.count(pb_end) == 1
    dump_code = """        } else {
            if (out_cb == tt::CBIndex::c_16) {
                ZSTAMP();
                PACK({
                    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(get_local_cb_interface(out_cb).fifo_wr_ptr << 4);
                    for (uint32_t z = 0; z < g_zn && z < 24; ++z) p[z] = g_zts[z];
                });
            }
            cb_push_back(out_cb, num_tiles);
        }"""
    src = src.replace(pb_end, dump_code, 1)

    cc_path.write_text(src)
    return dst

def run():
    pdir = make_probe_dir()
    dev = ttnn.open_device(device_id=0, trace_region_size=64<<20)
    try:
        g = torch.Generator().manual_seed(0)
        qkv = torch.zeros(1, 512, 3, 16, 64)
        qkv[..., :48] = torch.randn(1, 512, 3, 16, 48, generator=g)
        tq = ttnn.from_torch(qkv.reshape(1, 512, 3072), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        tz = ttnn.from_torch(torch.randn(1, 16, 512, 512, generator=g)*2, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        tqu = ttnn.unsqueeze(tq, 1)

        labels = [
            "k0:qk_mm", "k0:mask_add", "k0:reduce_max", "k0:sub_exp", "k0:pv_mm",
            "k1:qk_mm", "k1:mask_add", "k1:reduce_max", "k1:sub_exp", "k1:pv_mm",
            "k1:rescale", "fin:mm_red", "fin:recip", "fin:out_mul",
        ]
        for qc in (256, 128):
            out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 512, 1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
            for _ in range(5):
                SG.sdpa(dev, tqu, tqu, tqu, tz, out, qc, 256, (11, 10), T._SDPA32_CKC, 48**-0.5, qkv_fused=16, kernel_dir=pdir)
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(out).view(torch.int16).reshape(512, 16, 64)
            # Each active core wrote to tile 0 of its (head, q_chunk) output: rows 0..2, cols 0..15 of that tile -> 24 uint32s
            # Wait: row 0 cols 0..15 = 16 bf16 = 8 uint32; row 1 cols 0..15 = 8 uint32; row 2 cols 0..15 = 8 uint32
            all_deltas = []
            for h in range(16):
                for q0 in range(0, 512, qc):
                    blk = raw[q0:q0+3, h, :16].contiguous().view(torch.int32).reshape(-1).tolist()
                    ts = [x & 0xffffffff for x in blk[:len(labels)+1]]
                    deltas = [(ts[i+1] - ts[i]) & 0xffffffff for i in range(len(labels))]
                    all_deltas.append((h, q0, deltas, (ts[-1] - ts[0]) & 0xffffffff))
            print(f"\n=== qc={qc} ({len(all_deltas)} cores) cycles @ 1350 MHz (1 us = 1350 cyc) ===")
            totals = [x[3] for x in all_deltas]
            print(f"  total core cycles: min={min(totals)} med={int(st.median(totals))} max={max(totals)} ({st.median(totals)/1350:.2f} us med, {max(totals)/1350:.2f} us max)")
            for idx, name in enumerate(labels):
                vals = [x[2][idx] for x in all_deltas]
                med = st.median(vals)
                mx = max(vals)
                pct = 100.0 * med / st.median(totals)
                print(f"  {name:14s}: med={int(med):6d} cyc ({med/1350:5.2f} us, {pct:5.1f}%)  min={min(vals):6d}  max={mx:6d}")
            ttnn.deallocate(out)
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    run()
